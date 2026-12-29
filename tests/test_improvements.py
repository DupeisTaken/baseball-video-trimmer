from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from throwtrim.cli import _collect_batch_videos, main as cli_main
from throwtrim.exporter import (
    _select_clips,
    _stitch_reel_filtergraph,
    _validate_exported_mp4,
    export_session_clips_detailed,
)
from throwtrim.media import get_ffmpeg_exe, probe_video
from throwtrim.models import (
    AnalyzeOptions,
    ExportClipSpec,
    ExportOptions,
    ROIBox,
    SliceOptions,
    TimelineSignals,
    VideoInfo,
)
from throwtrim.recognition.audio import AudioSignals
from throwtrim.recognition.features import (
    FEATURE_DIM,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2_ISOTROPIC,
    extract_frame_features,
)
from throwtrim.recognition.frames import VideoDecodeError
from throwtrim.recognition.gestures import fuse_audio_clap
from throwtrim.recognition.model import TCNConfig, ThrowTCN, load_default_model
from throwtrim.recognition.pipeline import analyze_video
from throwtrim.recognition.pose import PersonTrack, PoseFrame, select_primary_track
from throwtrim.server import create_app
from throwtrim.slicer import slice_throws


def _make_video(path: Path, duration: float = 4.0, codec: str = "libx264", fps: int = 30) -> Path:
    ff = get_ffmpeg_exe()
    cmd = [
        ff,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=320x180:rate={fps}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}:sample_rate=48000",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    return path


def _make_pose(cx: float, cy: float, r_wr_x: float, r_wr_y: float, track_id: int = 1) -> PoseFrame:
    torso_h = 0.20
    sh_y = cy - 0.5 * torso_h
    hp_y = cy + 0.5 * torso_h
    return PoseFrame(
        cx=cx,
        cy=cy,
        torso_h=torso_h,
        shoulder_w=0.10,
        hip_w=0.08,
        mid_sh_x=cx,
        mid_sh_y=sh_y,
        mid_hp_x=cx,
        mid_hp_y=hp_y,
        nose_y=sh_y - 0.35 * torso_h,
        l_sh=(cx - 0.05, sh_y),
        r_sh=(cx + 0.05, sh_y),
        l_el=(cx - 0.07, sh_y + 0.06),
        r_el=(cx + 0.08, sh_y + 0.04),
        l_wr=(cx - 0.06, sh_y + 0.12),
        r_wr=(r_wr_x, r_wr_y),
        l_hp=(cx - 0.04, hp_y),
        r_hp=(cx + 0.04, hp_y),
        l_kn=(cx - 0.05, hp_y + 0.16),
        r_kn=(cx + 0.05, hp_y + 0.16),
        l_an=(cx - 0.06, hp_y + 0.32),
        r_an=(cx + 0.06, hp_y + 0.32),
        lower_body_vis=0.9,
        min_x=max(0.0, cx - 0.15),
        min_y=max(0.0, sh_y - 0.12),
        max_x=min(1.0, cx + 0.15),
        max_y=min(1.0, hp_y + 0.35),
        confidence=0.9,
        interpolated=False,
        track_id=track_id,
    )


def test_highlights_only_never_resurrects_skipped_highlights():
    opts = ExportOptions(
        clip_scope="highlights_only",
        clips=[
            ExportClipSpec(id="c1", index=1, start_time=1.0, end_time=3.0, kept=False, is_highlight=True),
            ExportClipSpec(id="c2", index=2, start_time=5.0, end_time=7.0, kept=True, is_highlight=False),
        ],
    )
    assert _select_clips(opts, max_duration=10.0) == []


def test_unknown_duration_preserves_clip_start_time():
    opts = ExportOptions(
        clip_scope="kept",
        clips=[ExportClipSpec(id="c1", index=1, start_time=20.0, end_time=22.0, kept=True)],
    )
    selected = _select_clips(opts, max_duration=0.0)
    assert len(selected) == 1
    assert selected[0].start_time == 20.0
    assert selected[0].end_time == 22.0


def test_cli_analyze_refuses_to_overwrite_input_video(tmp_path: Path):
    vid = _make_video(tmp_path / "sample.mp4", duration=1.0)
    orig_bytes = vid.read_bytes()
    rc = cli_main(["analyze", str(vid), "--json-out", str(vid)])
    assert rc == 2
    assert vid.read_bytes() == orig_bytes


def test_packaged_web_ui_served_at_root():
    app = create_app()
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "ThrowTrim" in resp.text
    assert "/static/app.js" in resp.text


def test_output_ownership_cross_source_isolation_and_stale_download_409(tmp_path: Path):
    v1 = _make_video(tmp_path / "日本語_1.mp4", duration=2.5)
    v2 = _make_video(tmp_path / "日本語_2.mp4", duration=2.5)
    out_dir = tmp_path / "shared_exports"

    info1 = probe_video(str(v1))
    info2 = probe_video(str(v2))
    clip = [ExportClipSpec(id="c1", index=1, start_time=0.2, end_time=1.2, kept=True)]

    # Export from source 1 with explicit shared prefix
    _, _, files1, _ = export_session_clips_detailed(
        info1,
        ExportOptions(
            output_mode="individual",
            encode_mode="accurate_cpu",
            output_dir=str(out_dir),
            filename_prefix="session",
            clips=clip,
        ),
    )
    assert len(files1) == 1
    p1 = Path(files1[0].path)
    assert p1.name == "session_throw_01.mp4"

    # Second export from DIFFERENT source with same prefix must NOT overwrite p1
    _, _, files2, _ = export_session_clips_detailed(
        info2,
        ExportOptions(
            output_mode="individual",
            encode_mode="accurate_cpu",
            output_dir=str(out_dir),
            filename_prefix="session",
            clips=clip,
        ),
    )
    p2 = Path(files2[0].path)
    assert p2 != p1
    assert p1.exists() and p2.exists()

    # Same-source re-export deterministically replaces p1 atomically
    _, _, files1_again, _ = export_session_clips_detailed(
        info1,
        ExportOptions(
            output_mode="individual",
            encode_mode="accurate_cpu",
            output_dir=str(out_dir),
            filename_prefix="session",
            clips=clip,
        ),
    )
    assert Path(files1_again[0].path) == p1

    # Server download endpoint handles Unicode filenames (RFC 5987) & rejects stale files (409 Conflict)
    app = create_app()
    client = TestClient(app)
    sid = client.post("/api/sessions/open-path", json={"path": str(v1), "generate_proxy": False}).json()["session_id"]
    job = client.post(
        f"/api/sessions/{sid}/export",
        json={
            "output_mode": "individual",
            "encode_mode": "accurate_cpu",
            "output_dir": str(out_dir),
            "filename_prefix": "日本語テスト",
            "clips": [{"id": "c1", "index": 1, "start_time": 0.2, "end_time": 1.2, "kept": True, "is_highlight": False}],
        },
    ).json()
    for _ in range(60):
        st = client.get(f"/api/export-jobs/{job['job_id']}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert st["status"] == "completed"
    fname = st["files"][0]["filename"]
    assert "日本語テスト" in fname
    r_dl = client.get(f"/api/export-jobs/{job['job_id']}/files/{fname}")
    assert r_dl.status_code == 200
    assert "filename*=UTF-8''" in r_dl.headers.get("content-disposition", "")

    # Replace exported file on disk -> old job download must return 409 Conflict
    Path(st["files"][0]["path"]).write_bytes(b"replaced-content")
    assert client.get(f"/api/export-jobs/{job['job_id']}/files/{fname}").status_code == 409


def test_heterogeneous_codec_reel_filtergraph_preserves_all_frames(tmp_path: Path):
    seg1 = _make_video(tmp_path / "seg_h264.mp4", duration=1.0, codec="libx264", fps=10)
    seg2 = _make_video(tmp_path / "seg_hevc.mp4", duration=1.0, codec="libx265", fps=10)
    m1 = _validate_exported_mp4(seg1, expect_audio=True)
    m2 = _validate_exported_mp4(seg2, expect_audio=True)
    assert m1 is not None and m2 is not None

    reel_out = tmp_path / "mixed_reel.mp4"
    ok, err, reel_meta = _stitch_reel_filtergraph(
        ffmpeg=get_ffmpeg_exe(),
        segment_paths=[seg1, seg2],
        segment_metas=[m1, m2],
        out_tmp_path=reel_out,
        encode_mode="accurate_cpu",
        use_nvenc=False,
        timeout_s=60.0,
    )
    assert ok, err
    assert reel_meta is not None
    with av.open(str(reel_out)) as container:
        decoded_frames = sum(1 for _ in container.decode(video=0))
    assert decoded_frames == 20, f"Expected all 20 frames from mixed codecs, got {decoded_frames}"


def test_decode_failure_raises_instead_of_empty_zero_throws(tmp_path: Path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real mp4 file at all")
    fake_info = VideoInfo(
        session_id="bad1",
        path=str(bad),
        filename="corrupt.mp4",
        duration=5.0,
        fps=30.0,
        width=640,
        height=360,
        display_width=640,
        display_height=360,
    )
    with pytest.raises(VideoDecodeError):
        analyze_video(fake_info, AnalyzeOptions(detection_backend="motion_audio", use_audio=False))


def test_slicer_30min_180_throws_under_50ms_and_edge_cases():
    fps = 15.0
    duration = 1800.0
    times = np.arange(0.0, duration, 1.0 / fps, dtype=np.float64)
    n = times.size
    scores = np.full(n, 0.02, dtype=np.float32)
    g_cross = np.zeros(n, dtype=np.float32)
    for k in range(180):
        p = 5.0 + k * 9.8
        lo = max(0, int((p - 0.8) * fps))
        hi = min(n, int((p + 0.8) * fps))
        scores[lo:hi] = np.maximum(scores[lo:hi], 0.92 * np.exp(-0.5 * ((times[lo:hi] - p) / 0.18) ** 2))
        if k % 3 == 0:
            glo = min(n, int((p + 1.0) * fps))
            ghi = min(n, int((p + 1.6) * fps))
            g_cross[glo:ghi] = 0.85

    sig = TimelineSignals(
        times=times.tolist(),
        throw_score=scores.tolist(),
        pose_score=scores.tolist(),
        motion_score=scores.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={
            "cross_overhead": g_cross.tolist(),
            "clap": np.zeros(n, dtype=np.float32).tolist(),
            "hands_up": np.zeros(n, dtype=np.float32).tolist(),
            "one_hand_high": np.zeros(n, dtype=np.float32).tolist(),
            "audio_clap": np.zeros(n, dtype=np.float32).tolist(),
        },
        pose_detected_ratio=0.95,
        effective_backend="hybrid",
        analysis_fps=fps,
    )
    # Warm up and benchmark
    opts = SliceOptions(sensitivity=0.55, min_throw_gap=2.0)
    t0 = time.perf_counter()
    clips = slice_throws(sig, duration, opts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(clips) == 180
    assert elapsed_ms < 50.0, f"30-min 180-throw reslice took {elapsed_ms:.1f}ms (expected < 50ms)"


def test_slicer_heuristic_split_clamp_endpoint_peaks_and_earliest_gesture():
    fps = 15.0
    times = np.arange(0.0, 10.0, 1.0 / fps, dtype=np.float64)
    n = times.size

    # 1. Endpoint peak at t=0 and interior peak at t=5.0 -> both detected
    sc_end = np.full(n, 0.02, dtype=np.float32)
    sc_end += 0.95 * np.exp(-0.5 * ((times - 0.0) / 0.18) ** 2)
    sc_end += 0.92 * np.exp(-0.5 * ((times - 5.0) / 0.18) ** 2)
    sig_end = TimelineSignals(
        times=times.tolist(),
        throw_score=np.clip(sc_end, 0.0, 1.0).tolist(),
        pose_score=sc_end.tolist(),
        motion_score=sc_end.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={},
        analysis_fps=fps,
    )
    clips_end = slice_throws(sig_end, 10.0, SliceOptions(min_throw_gap=2.0))
    assert len(clips_end) == 2
    assert clips_end[0].peak_time < 0.25

    # 2. Heuristic split clamping preserves Throw 1 marker when Throw 2 has sustained activity (N2)
    sc_n2 = np.full(n, 0.22, dtype=np.float32)  # stays above back_thresh around 2.0..4.4
    sc_n2 += 0.72 * np.exp(-0.5 * ((times - 2.0) / 0.15) ** 2)
    sc_n2 += 0.72 * np.exp(-0.5 * ((times - 4.4) / 0.15) ** 2)
    sc_n2[(times >= 2.8) & (times <= 3.1)] = 0.05  # valley around 2.95s
    g_mark = np.zeros(n, dtype=np.float32)
    g_mark[(times >= 2.55) & (times <= 2.85)] = 0.85
    sig_n2 = TimelineSignals(
        times=times.tolist(),
        throw_score=np.clip(sc_n2, 0.0, 1.0).tolist(),
        pose_score=sc_n2.tolist(),
        motion_score=sc_n2.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={"cross_overhead": g_mark.tolist()},
        analysis_fps=fps,
    )
    clips_n2 = slice_throws(sig_n2, 10.0, SliceOptions(enabled_gestures=["cross_overhead"]))
    assert len(clips_n2) == 2
    assert clips_n2[0].is_highlight is True

    # 3. Earliest valid marker run wins start_time even when a stronger repetition follows (F22)
    sc_rep = np.full(n, 0.02, dtype=np.float32)
    sc_rep += 0.95 * np.exp(-0.5 * ((times - 2.0) / 0.16) ** 2)
    g_rep = np.zeros(n, dtype=np.float32)
    g_rep[(times >= 3.6) & (times <= 3.9)] = 0.65  # valid first marker
    g_rep[(times >= 4.6) & (times <= 4.9)] = 0.95  # stronger second marker
    sig_rep = TimelineSignals(
        times=times.tolist(),
        throw_score=np.clip(sc_rep, 0.0, 1.0).tolist(),
        pose_score=sc_rep.tolist(),
        motion_score=sc_rep.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={"cross_overhead": g_rep.tolist()},
        analysis_fps=fps,
    )
    clips_rep = slice_throws(
        sig_rep,
        10.0,
        SliceOptions(
            post_pad=3.5,
            enabled_gestures=["cross_overhead"],
            exclude_gesture_from_clip=True,
            gesture_cut_buffer=0.15,
        ),
    )
    assert len(clips_rep) == 1
    assert clips_rep[0].end_time <= 3.6 - 0.10

    # 4. min_clip_duration reallocates slack rightwards when clip starts near t=0 (F23)
    sc_near0 = np.full(n, 0.02, dtype=np.float32)
    sc_near0 += 0.95 * np.exp(-0.5 * ((times - 0.2) / 0.16) ** 2)
    sig_near0 = TimelineSignals(
        times=times.tolist(),
        throw_score=np.clip(sc_near0, 0.0, 1.0).tolist(),
        pose_score=sc_near0.tolist(),
        motion_score=sc_near0.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={},
        analysis_fps=fps,
    )
    clips_min = slice_throws(
        sig_near0,
        10.0,
        SliceOptions(min_clip_duration=3.0, pre_pad=0.0, post_pad=0.0, exclude_gesture_from_clip=False),
    )
    assert clips_min[0].end_time - clips_min[0].start_time >= 2.95


def test_audio_clap_never_leaks_into_visual_clap():
    n = 30
    pose_g = {"clap": np.zeros(n, dtype=np.float32)}
    audio_clap = np.zeros(n, dtype=np.float32)
    audio_clap[10:15] = 0.95
    fuse_audio_clap(pose_g, audio_clap, dt=1.0 / 15.0, pose_detected_ratio=0.05)
    assert float(np.max(pose_g["clap"])) == 0.0


def test_full_frame_track_rejects_bystander_and_resets_derivatives():
    tr_thrower = PersonTrack(track_id=1, last_frame=10, last_cx=0.45, last_cy=0.55, last_torso=0.20)
    for i in (0, 1, 2, 3, 8, 9, 10):
        tr_thrower.frames[i] = _make_pose(0.45, 0.55, 0.52, 0.45, track_id=1)
        tr_thrower.total_scale += 0.20
    tr_thrower.total_whip = 50.0

    # Distant bystander active only during frames 4..7 on far edge
    tr_bystander = PersonTrack(track_id=2, last_frame=7, last_cx=0.92, last_cy=0.55, last_torso=0.20)
    for i in (4, 5, 6, 7):
        tr_bystander.frames[i] = _make_pose(0.92, 0.55, 0.96, 0.45, track_id=2)
        tr_bystander.total_scale += 0.20

    selected = select_primary_track(
        [tr_thrower, tr_bystander],
        n_frames=11,
        options=AnalyzeOptions(tracking_mode="full_frame"),
        explicit_roi=None,
    )
    assert selected is not None
    # Frames 4..7 must NOT be filled by the distant bystander
    assert 5 not in selected.frames

    # Distinct track_id transition must reset velocity derivatives
    times = np.arange(4, dtype=np.float64) / 15.0
    frames = {
        0: _make_pose(0.40, 0.55, 0.45, 0.45, track_id=1),
        1: _make_pose(0.41, 0.55, 0.46, 0.45, track_id=1),
        2: _make_pose(0.42, 0.55, 0.85, 0.20, track_id=2),  # different track_id!
    }
    zeros = np.zeros(4, dtype=np.float32)
    feats, _ = extract_frame_features(times, frames, zeros, zeros, AudioSignals(zeros, zeros, zeros, zeros, zeros))
    assert feats[2, 12] == 0.0  # dom_wr_speed reset at identity transition


def test_tcn_schema_gating_cadence_resampling_and_isotropic_features(tmp_path: Path):
    cfg = TCNConfig(
        in_dim=FEATURE_DIM,
        channels=8,
        kernel_size=3,
        dilations=(1, 2, 4),
        version="tcn_v2",
        training_fps=15.0,
        feature_schema_version=FEATURE_SCHEMA_V2_ISOTROPIC,
    )
    model = ThrowTCN(config=cfg, seed=5)
    p = tmp_path / "v2.npz"
    model.save_npz(p)

    # Matching schema loads; mismatched or unknown future schema rejected
    assert load_default_model(str(p), expected_schema_version=FEATURE_SCHEMA_V2_ISOTROPIC) is not None
    assert load_default_model(str(p), expected_schema_version=FEATURE_SCHEMA_V1) is None

    bad_cfg = TCNConfig(
        in_dim=FEATURE_DIM,
        channels=8,
        kernel_size=3,
        dilations=(1, 2, 4),
        version="tcn_v99",
        feature_schema_version="v99_future",
    )
    bad_p = tmp_path / "v99.npz"
    ThrowTCN(config=bad_cfg, seed=6).save_npz(bad_p)
    assert load_default_model(str(bad_p)) is None

    # Resampling at 30fps returns same shape & stays close to 15fps prediction
    t15 = np.arange(0.0, 3.0, 1.0 / 15.0, dtype=np.float64)
    t30 = np.arange(0.0, 3.0, 1.0 / 30.0, dtype=np.float64)
    x15 = np.zeros((t15.size, FEATURE_DIM), dtype=np.float32)
    x15[:, 12] = np.exp(-0.5 * ((t15 - 1.5) / 0.2) ** 2)
    x30 = np.zeros((t30.size, FEATURE_DIM), dtype=np.float32)
    x30[:, 12] = np.exp(-0.5 * ((t30 - 1.5) / 0.2) ** 2)
    rel15, _ = model.predict(x15, times=t15)
    rel30, _ = model.predict(x30, times=t30)
    assert rel30.shape == (t30.size,)
    assert np.allclose(rel30[::2][: rel15.size], rel15, atol=0.08)

    # Isotropic features match across 16:9 landscape and 9:16 portrait for identical physical motion
    n = 20
    times = np.arange(n, dtype=np.float64) / 15.0
    zeros = np.zeros(n, dtype=np.float32)
    aud = AudioSignals(zeros, zeros, zeros, zeros, zeros)
    ar_land = 16.0 / 9.0
    ar_port = 9.0 / 16.0
    f_land: dict[int, PoseFrame] = {}
    f_port: dict[int, PoseFrame] = {}
    for i in range(n):
        dx_phys = 0.02 * i  # physical horizontal displacement in height units
        wr_dx_phys = 0.08 + 0.12 * np.sin(i * 0.4)
        f_land[i] = _make_pose(0.3 + dx_phys / ar_land, 0.55, 0.3 + (dx_phys + wr_dx_phys) / ar_land, 0.42)
        f_port[i] = _make_pose(0.3 + dx_phys / ar_port, 0.55, 0.3 + (dx_phys + wr_dx_phys) / ar_port, 0.42)

    feats_land, _ = extract_frame_features(
        times, f_land, zeros, zeros, aud, aspect_ratio=ar_land, schema_version=FEATURE_SCHEMA_V2_ISOTROPIC
    )
    feats_port, _ = extract_frame_features(
        times, f_port, zeros, zeros, aud, aspect_ratio=ar_port, schema_version=FEATURE_SCHEMA_V2_ISOTROPIC
    )
    # Torso speed (col 8), horizontal displacements (cols 9..11), and dominant wrist speed (col 12) match physically
    assert np.allclose(feats_land[:, 8], feats_port[:, 8], atol=1e-3)
    assert np.allclose(feats_land[:, 9:12], feats_port[:, 9:12], atol=1e-3)
    assert np.allclose(feats_land[:, 12], feats_port[:, 12], atol=1e-2)


def test_cli_batch_excludes_trimmed_and_reports_partial_failure(tmp_path: Path):
    # Even if an ancestor directory ends with `_trimmed`, videos inside the input root are kept
    ancestor = tmp_path / "session_trimmed"
    src_dir = ancestor / "archive"
    src_dir.mkdir(parents=True)
    good = _make_video(src_dir / "pitch.mp4", duration=1.0)
    trimmed_dir = src_dir / "pitch_trimmed"
    trimmed_dir.mkdir()
    _make_video(trimmed_dir / "pitch_throw_01.mp4", duration=1.0)

    collected = _collect_batch_videos([str(src_dir)], recursive=True, exts={".mp4"})
    assert collected == [good.resolve()]

    # Corrupt file causes batch failure exit code != 0
    bad = src_dir / "broken.mp4"
    bad.write_bytes(b"corrupt")
    rc = cli_main(["batch", str(bad), "--output-dir", str(tmp_path / "out")])
    assert rc != 0


def test_server_session_delete_and_upload_content_length_guard(tmp_path: Path):
    app = create_app()
    client = TestClient(app)
    vid = _make_video(tmp_path / "tiny.mp4", duration=1.0)
    sid = client.post("/api/sessions/open-path", json={"path": str(vid), "generate_proxy": False}).json()["session_id"]
    assert client.get(f"/api/sessions/{sid}").status_code == 200
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404

    # Oversized Content-Length header rejected with 413 before multipart parsing
    r_big = client.post(
        "/api/sessions/upload",
        headers={"Content-Length": str(10 * 1024 * 1024 * 1024)},
        content=b"",
    )
    assert r_big.status_code == 413


def test_train_script_rejects_zero_folds():
    from scripts.train_throw_model import main as train_main
    import sys

    old_argv = sys.argv
    try:
        sys.argv = ["train_throw_model", "--labels-dir", "a", "--features-dir", "b", "--folds", "0"]
        with pytest.raises(SystemExit):
            train_main()
    finally:
        sys.argv = old_argv
