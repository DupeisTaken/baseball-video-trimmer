from __future__ import annotations

import time
import numpy as np

from throwtrim.models import SliceOptions, TimelineSignals
from throwtrim.slicer import slice_throws


def _make_synthetic_signals(duration: float = 24.0, fps: float = 15.0) -> TimelineSignals:
    times = np.arange(0.0, duration, 1.0 / fps, dtype=np.float64)
    n = times.size
    throw_score = np.full(n, 0.04, dtype=np.float32)

    peaks = [3.0, 8.5, 14.0, 19.5]
    for p in peaks:
        throw_score += 0.92 * np.exp(-0.5 * ((times - p) / 0.22) ** 2)
    throw_score = np.clip(throw_score, 0.0, 1.0)

    def make_pulse(start: float, end: float, val: float = 0.88) -> list[float]:
        arr = np.zeros(n, dtype=np.float32)
        arr[(times >= start) & (times <= end)] = val
        return arr.tolist()

    return TimelineSignals(
        times=times.tolist(),
        throw_score=throw_score.tolist(),
        pose_score=throw_score.tolist(),
        motion_score=(throw_score * 0.8).tolist(),
        audio_score=(throw_score * 0.5).tolist(),
        gesture_scores={
            "cross_overhead": make_pulse(9.6, 10.6, 0.90),  # after throw #2 (8.5s)
            "clap": make_pulse(20.6, 21.0, 0.86),  # after throw #4 (19.5s)
            "hands_up": make_pulse(15.2, 16.0, 0.82),  # after throw #3 (14.0s)
            "one_hand_high": make_pulse(4.2, 5.0, 0.80),  # after throw #1 (3.0s)
            "audio_clap": make_pulse(20.7, 20.9, 0.92),  # after throw #4 (19.5s)
        },
        pose_detected_ratio=0.95,
        effective_backend="hybrid",
        analysis_fps=fps,
    )


def test_instant_reslice_speed_and_peak_detection():
    sig = _make_synthetic_signals()
    t0 = time.perf_counter()
    clips = slice_throws(sig, 24.0, SliceOptions())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Re-slice took {elapsed_ms:.2f}ms (expected < 50ms)"
    assert len(clips) == 4
    for clip, expected in zip(clips, [3.0, 8.5, 14.0, 19.5]):
        assert abs(clip.peak_time - expected) < 0.20


def test_tightness_presets_order():
    sig = _make_synthetic_signals()
    opts_base = dict(exclude_gesture_from_clip=False, pre_pad=0.0, post_pad=0.0)
    tight = slice_throws(sig, 24.0, SliceOptions(tightness="tight_mechanics", **opts_base))
    full = slice_throws(sig, 24.0, SliceOptions(tightness="full_motion", **opts_base))
    flight = slice_throws(sig, 24.0, SliceOptions(tightness="include_flight", **opts_base))

    d_tight = tight[0].end_time - tight[0].start_time
    d_full = full[0].end_time - full[0].start_time
    d_flight = flight[0].end_time - flight[0].start_time
    assert d_tight < d_full < d_flight


def test_gesture_filter_modes_and_selective_gestures():
    sig = _make_synthetic_signals()

    # Only cross_overhead enabled + include_only -> keeps only throw #2
    inc = slice_throws(
        sig,
        24.0,
        SliceOptions(
            gesture_filter_mode="include_only",
            enabled_gestures=["cross_overhead"],
        ),
    )
    kept_indices = [c.index for c in inc if c.kept]
    assert kept_indices == [2]
    assert inc[1].is_highlight is True
    assert inc[1].gestures[0].gesture == "cross_overhead"

    # Exclude marked with clap + audio_clap -> drops throw #4, keeps #1, #2, #3
    exc = slice_throws(
        sig,
        24.0,
        SliceOptions(
            gesture_filter_mode="exclude_marked",
            enabled_gestures=["clap", "audio_clap"],
        ),
    )
    assert [c.index for c in exc if c.kept] == [1, 2, 3]
    assert exc[3].kept is False

    # All 5 gesture types detected individually
    for g_name, expected_idx in [
        ("one_hand_high", 1),
        ("cross_overhead", 2),
        ("hands_up", 3),
        ("clap", 4),
        ("audio_clap", 4),
    ]:
        res = slice_throws(
            sig,
            24.0,
            SliceOptions(gesture_filter_mode="include_only", enabled_gestures=[g_name]),  # type: ignore[list-item]
        )
        assert [c.index for c in res if c.kept] == [expected_idx]


def test_exclude_gesture_from_clip_trims_tail_before_marker():
    sig = _make_synthetic_signals()
    # Give generous post_pad so raw_end extends past gesture start (9.6s for throw #2 at 8.5s)
    cut_on = slice_throws(
        sig,
        24.0,
        SliceOptions(
            post_pad=1.8,
            enabled_gestures=["cross_overhead"],
            exclude_gesture_from_clip=True,
            gesture_cut_buffer=0.20,
        ),
    )
    cut_off = slice_throws(
        sig,
        24.0,
        SliceOptions(
            post_pad=1.8,
            enabled_gestures=["cross_overhead"],
            exclude_gesture_from_clip=False,
            gesture_cut_buffer=0.20,
        ),
    )

    c_on = cut_on[1]
    c_off = cut_off[1]
    assert c_on.gesture_trimmed is True
    assert c_off.gesture_trimmed is False
    assert c_on.end_time < c_off.end_time
    assert c_on.end_time <= 9.6 - 0.15
