from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.generate_test_session import THROW_TIMES, generate_test_session
from throwtrim.cli import main as cli_main
from throwtrim.detector import analyze_video
from throwtrim.exporter import export_session_clips
from throwtrim.media import probe_video
from throwtrim.models import (
    AnalyzeOptions,
    ExportClipSpec,
    ExportOptions,
    ROIBox,
    SliceOptions,
)
from throwtrim.server import create_app
from throwtrim.slicer import slice_throws


@pytest.fixture(scope="module")
def synth_video(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synth_session")
    out = d / "bullpen_test_60fps.mp4"
    return generate_test_session(out, fps=60.0, duration=24.0)


@pytest.fixture(scope="module")
def analyzed_session(synth_video: Path):
    info = probe_video(str(synth_video))
    signals = analyze_video(
        info,
        AnalyzeOptions(
            tracking_mode="roi",
            detection_backend="hybrid",
            roi=ROIBox(x=0.28, y=0.14, w=0.34, h=0.78),
            use_audio=True,
            analysis_fps=15.0,
        ),
    )
    return info, signals


def test_probe_synthetic_60fps_video(synth_video: Path):
    info = probe_video(str(synth_video))
    assert info.is_high_fps is True
    assert abs(info.fps - 60.0) < 1.0
    assert abs(info.duration - 24.0) < 0.3
    assert info.display_width == 1280
    assert info.display_height == 720
    assert info.has_audio is True


def test_detect_four_throws_and_reject_distractors(analyzed_session):
    info, signals = analyzed_session
    clips = slice_throws(signals, info.duration, SliceOptions(sensitivity=0.55, min_throw_gap=2.0))
    assert len(clips) == 4, f"Expected 4 throws, got {[(c.index, c.peak_time, c.confidence) for c in clips]}"
    for clip, expected_t in zip(clips, THROW_TIMES):
        assert abs(clip.peak_time - expected_t) < 0.75, (
            f"Throw #{clip.index} peak {clip.peak_time}s too far from expected {expected_t}s"
        )


def test_auto_mode_isolates_primary_thrower(synth_video: Path):
    info = probe_video(str(synth_video))
    signals = analyze_video(
        info,
        AnalyzeOptions(tracking_mode="auto", detection_backend="hybrid", use_audio=True),
    )
    clips = slice_throws(signals, info.duration, SliceOptions(sensitivity=0.55, min_throw_gap=2.0))
    assert len(clips) == 4
    assert signals.effective_roi is not None


def test_post_throw_gesture_filters_and_tail_exclusion(analyzed_session):
    info, signals = analyzed_session

    # 1. Cross overhead after Throw #2 (~9.8s)
    clips_x = slice_throws(
        signals,
        info.duration,
        SliceOptions(
            gesture_filter_mode="include_only",
            enabled_gestures=["cross_overhead"],
            gesture_threshold=0.45,
            post_pad=1.6,
            exclude_gesture_from_clip=True,
        ),
    )
    kept_x = [c for c in clips_x if c.kept]
    assert len(kept_x) == 1
    assert kept_x[0].index == 2
    assert any(g.gesture == "cross_overhead" for g in kept_x[0].gestures)
    assert kept_x[0].gesture_trimmed is True
    assert kept_x[0].end_time < kept_x[0].raw_end_time

    # 2. Clap / audio_clap after Throw #4 (~21.1s)
    clips_clap = slice_throws(
        signals,
        info.duration,
        SliceOptions(
            gesture_filter_mode="include_only",
            enabled_gestures=["clap", "audio_clap"],
            gesture_threshold=0.45,
        ),
    )
    kept_clap = [c for c in clips_clap if c.kept]
    assert len(kept_clap) == 1
    assert kept_clap[0].index == 4

    # 3. Exclude marked drops Throw #2 & #4 when cross_overhead + audio_clap enabled
    clips_exc = slice_throws(
        signals,
        info.duration,
        SliceOptions(
            gesture_filter_mode="exclude_marked",
            enabled_gestures=["cross_overhead", "clap", "audio_clap"],
            gesture_threshold=0.45,
        ),
    )
    assert [c.index for c in clips_exc if c.kept] == [1, 3]


def test_export_modes_and_slowmo_accuracy(analyzed_session, tmp_path: Path):
    info, signals = analyzed_session
    clips = slice_throws(signals, info.duration, SliceOptions())[:2]
    specs = [
        ExportClipSpec(
            id=c.id,
            index=c.index,
            start_time=c.start_time,
            end_time=c.end_time,
            kept=True,
            is_highlight=(c.index == 2),
        )
        for c in clips
    ]

    # 1. Both individual + reel with GPU/CPU fallback + burn-in numbers
    out_both = tmp_path / "out_both"
    _, enc, files_both = export_session_clips(
        info,
        ExportOptions(
            output_mode="both",
            clip_scope="kept",
            encode_mode="accurate_gpu",
            playback_speed=1.0,
            burn_clip_numbers=True,
            output_dir=str(out_both),
            filename_prefix="bullpen",
            clips=specs,
        ),
    )
    assert len(files_both) == 3  # 2 clips + 1 reel
    assert sum(1 for f in files_both if f.kind == "clip") == 2
    assert sum(1 for f in files_both if f.kind == "reel") == 1
    for f in files_both:
        p = Path(f.path)
        assert p.exists() and p.stat().st_size > 1000

    # 2. Stream copy mode (individual only)
    out_copy = tmp_path / "out_copy"
    _, enc_copy, files_copy = export_session_clips(
        info,
        ExportOptions(
            output_mode="individual",
            clip_scope="kept",
            encode_mode="stream_copy",
            output_dir=str(out_copy),
            clips=specs[:1],
        ),
    )
    assert enc_copy == "stream_copy"
    assert len(files_copy) == 1

    # 3. 0.5x slow-mo reel -> verify exported duration is ~2x source clip duration!
    out_slow = tmp_path / "out_slow"
    one_clip = ExportClipSpec(id="c1", index=1, start_time=2.0, end_time=3.5, kept=True, is_highlight=True)
    _, _, files_slow = export_session_clips(
        info,
        ExportOptions(
            output_mode="reel",
            clip_scope="highlights_only",
            encode_mode="accurate_cpu",
            playback_speed=0.5,
            output_dir=str(out_slow),
            clips=[one_clip],
        ),
    )
    assert len(files_slow) == 1
    slow_info = probe_video(files_slow[0].path)
    # 1.5s clip at 0.5x must be ~3.0s (not truncated to 1.5s!)
    assert 2.75 <= slow_info.duration <= 3.25, f"Expected ~3.0s slow-mo clip, got {slow_info.duration}s"


def test_fastapi_server_endpoints_and_range_streaming(synth_video: Path, tmp_path: Path):
    app = create_app()
    client = TestClient(app)

    # System capabilities
    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    assert "nvenc_available" in r_sys.json()

    # Open local path without copying
    r_open = client.post(
        "/api/sessions/open-path",
        json={"path": str(synth_video), "generate_proxy": False},
    )
    assert r_open.status_code == 200
    sid = r_open.json()["session_id"]

    # HTTP 206 Partial Content Range streaming
    r_range = client.get(f"/api/sessions/{sid}/video", headers={"Range": "bytes=0-1023"})
    assert r_range.status_code == 206
    assert r_range.headers["content-range"].startswith("bytes 0-1023/")
    assert len(r_range.content) == 1024

    # Analyze sync
    r_an = client.post(
        f"/api/sessions/{sid}/analyze-sync",
        json={
            "analyze_options": {
                "tracking_mode": "roi",
                "detection_backend": "hybrid",
                "roi": {"x": 0.28, "y": 0.14, "w": 0.34, "h": 0.78},
            },
            "slice_options": {"sensitivity": 0.55},
        },
    )
    assert r_an.status_code == 200
    data = r_an.json()
    assert len(data["clips"]) == 4

    # Instant re-slice < 50ms
    r_slice = client.post(
        f"/api/sessions/{sid}/slice",
        json={
            "gesture_filter_mode": "include_only",
            "enabled_gestures": ["cross_overhead"],
            "gesture_threshold": 0.45,
        },
    )
    assert r_slice.status_code == 200
    sl_data = r_slice.json()
    assert sl_data["elapsed_ms"] < 50.0
    assert sum(1 for c in sl_data["clips"] if c["kept"]) == 1

    # Async export + download
    exp_dir = tmp_path / "api_export"
    r_exp = client.post(
        f"/api/sessions/{sid}/export",
        json={
            "output_mode": "individual",
            "clip_scope": "kept",
            "encode_mode": "accurate_cpu",
            "output_dir": str(exp_dir),
            "clips": [
                {
                    "id": c["id"],
                    "index": c["index"],
                    "start_time": c["start_time"],
                    "end_time": c["end_time"],
                    "kept": c["kept"],
                    "is_highlight": c["is_highlight"],
                }
                for c in sl_data["clips"]
            ],
        },
    )
    assert r_exp.status_code == 200
    job_id = r_exp.json()["job_id"]

    for _ in range(60):
        st = client.get(f"/api/export-jobs/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.15)
    assert st["status"] == "completed", st
    assert len(st["files"]) == 1

    fname = st["files"][0]["filename"]
    r_dl = client.get(f"/api/export-jobs/{job_id}/files/{fname}")
    assert r_dl.status_code == 200
    assert len(r_dl.content) > 1000


def test_cli_analyze_and_batch(synth_video: Path, tmp_path: Path):
    report_path = tmp_path / "report.json"
    rc = cli_main(
        [
            "analyze",
            str(synth_video),
            "--tracking-mode",
            "roi",
            "--roi",
            "0.28,0.14,0.34,0.78",
            "--json-out",
            str(report_path),
        ]
    )
    assert rc == 0
    assert report_path.exists()

    batch_out = tmp_path / "batch_out"
    rc_b = cli_main(
        [
            "batch",
            str(synth_video.parent),
            "--tracking-mode",
            "roi",
            "--roi",
            "0.28,0.14,0.34,0.78",
            "--gesture-filter",
            "include_only",
            "--gestures",
            "cross_overhead",
            "--gesture-threshold",
            "0.45",
            "--output-mode",
            "reel",
            "--encode-mode",
            "accurate_cpu",
            "--output-dir",
            str(batch_out),
        ]
    )
    assert rc_b == 0
    reels = list(batch_out.rglob("*_reel.mp4"))
    assert len(reels) == 1
