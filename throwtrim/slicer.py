from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .models import (
    GESTURE_LABELS,
    GestureEvent,
    GestureType,
    SliceOptions,
    ThrowClip,
    TimelineSignals,
)

# Tightness preset parameters:
# (walk_back_thresh_ratio, walk_fwd_thresh_ratio, max_walk_back_s, max_walk_fwd_s, base_pre_s, base_post_s)
TIGHTNESS_PRESETS: dict[str, tuple[float, float, float, float, float, float]] = {
    "full_motion": (0.18, 0.16, 2.2, 1.5, 0.35, 0.35),
    "tight_mechanics": (0.34, 0.30, 1.1, 0.65, 0.10, 0.12),
    "include_flight": (0.18, 0.14, 2.2, 1.8, 0.35, 1.45),
}

# Minimum sustained duration (seconds) for each gesture type to reduce single-frame jitter
GESTURE_MIN_DURATION: dict[str, float] = {
    "cross_overhead": 0.18,
    "clap": 0.08,
    "hands_up": 0.22,
    "one_hand_high": 0.24,
    "audio_clap": 0.05,
}


def _smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or arr.size < 3:
        return arr.copy()
    win = 2 * radius + 1
    kernel = np.hanning(win + 2)[1:-1]
    kernel_sum = float(np.sum(kernel))
    if kernel_sum <= 0:
        return arr.copy()
    kernel = kernel / kernel_sum
    padded = np.pad(arr, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _find_throw_peaks(
    times: np.ndarray,
    scores: np.ndarray,
    sensitivity: float,
    min_gap_s: float,
) -> list[int]:
    """Detect distinct throw release peaks from the 0..1 throw_score curve."""
    n = scores.size
    if n < 3:
        return []

    # Higher sensitivity => lower threshold.
    # sensitivity=0.55 => threshold ~0.39; sensitivity=0.95 => ~0.13; sensitivity=0.10 => ~0.72
    threshold = float(np.clip(0.78 - 0.68 * sensitivity, 0.10, 0.85))
    prominence_min = max(0.06, threshold * 0.28)

    # Light smoothing so single-frame spikes don't fragment a throw peak
    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    dt = max(dt, 1e-3)
    smooth_r = max(1, int(round(0.08 / dt)))
    smooth = _smooth_1d(scores, smooth_r)

    # Local maxima above threshold (handling flat plateaus by picking plateau midpoint)
    candidates: list[tuple[int, float]] = []
    i = 1
    while i < n - 1:
        val = float(smooth[i])
        if val < threshold:
            i += 1
            continue
        if val > smooth[i - 1]:
            j = i
            while j + 1 < n - 1 and smooth[j + 1] == val:
                j += 1
            if val > smooth[j + 1]:
                mid = (i + j) // 2
                half_w = max(2, int(round((min_gap_s * 0.45) / dt)))
                left_min = float(np.min(smooth[max(0, mid - half_w) : mid + 1]))
                right_min = float(np.min(smooth[mid : min(n, mid + half_w + 1)]))
                prom = val - max(left_min, right_min)
                if prom >= prominence_min or val >= threshold + 0.15:
                    candidates.append((mid, val))
                i = j + 1
                continue
        i += 1

    # Also catch plateau maxima or edge-case highest point if only one broad hump exists
    if not candidates and float(np.max(smooth)) >= threshold:
        idx = int(np.argmax(smooth))
        candidates.append((idx, float(smooth[idx])))

    # Greedy non-maximum suppression by descending peak score using min_gap_s
    candidates.sort(key=lambda pair: pair[1], reverse=True)
    selected: list[int] = []
    for idx, _ in candidates:
        t = float(times[idx])
        if all(abs(t - float(times[s])) >= min_gap_s for s in selected):
            selected.append(idx)

    selected.sort()
    return selected


def _walk_throw_bounds(
    times: np.ndarray,
    scores: np.ndarray,
    peak_idx: int,
    duration: float,
    options: SliceOptions,
    prev_peak_t: float | None,
    next_peak_t: float | None,
) -> tuple[float, float, float, float]:
    """Walk backward to windup start and forward to follow-through end, then apply padding."""
    n = times.size
    peak_t = float(times[peak_idx])
    peak_val = max(float(scores[peak_idx]), 0.1)

    (
        back_ratio,
        fwd_ratio,
        max_back_s,
        max_fwd_s,
        base_pre_s,
        base_post_s,
    ) = TIGHTNESS_PRESETS.get(options.tightness, TIGHTNESS_PRESETS["full_motion"])

    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    dt = max(dt, 1e-3)
    env = _smooth_1d(scores, max(1, int(round(0.12 / dt))))

    back_thresh = max(0.06, peak_val * back_ratio)
    fwd_thresh = max(0.06, peak_val * fwd_ratio)

    # Walk backward until energy stays below back_thresh for ~0.2s or max_back_s reached
    quiet_frames_needed = max(2, int(round(0.20 / dt)))
    quiet_count = 0
    start_idx = peak_idx
    for i in range(peak_idx - 1, -1, -1):
        if peak_t - float(times[i]) > max_back_s:
            break
        if env[i] < back_thresh:
            quiet_count += 1
            if quiet_count >= quiet_frames_needed:
                break
        else:
            quiet_count = 0
            start_idx = i

    # Walk forward until energy stays below fwd_thresh for ~0.2s or max_fwd_s reached
    quiet_count = 0
    end_idx = peak_idx
    for i in range(peak_idx + 1, n):
        if float(times[i]) - peak_t > max_fwd_s:
            break
        if env[i] < fwd_thresh:
            quiet_count += 1
            if quiet_count >= quiet_frames_needed:
                break
        else:
            quiet_count = 0
            end_idx = i

    motion_start = float(times[start_idx])
    motion_end = float(times[end_idx])

    raw_start = max(0.0, motion_start - base_pre_s - options.pre_pad)
    raw_end = min(duration, motion_end + base_post_s + options.post_pad)

    # Prevent overlap with neighboring throws by splitting cleanly at midpoints
    if prev_peak_t is not None:
        mid_prev = (prev_peak_t + peak_t) * 0.5
        raw_start = max(raw_start, min(mid_prev, peak_t - 0.35))
    if next_peak_t is not None:
        mid_next = (peak_t + next_peak_t) * 0.5
        raw_end = min(raw_end, max(mid_next, peak_t + 0.35))

    # Enforce min / max clip duration around peak, re-clamping midpoints so clips stay disjoint
    if raw_end - raw_start < options.min_clip_duration:
        deficit = options.min_clip_duration - (raw_end - raw_start)
        raw_start = max(0.0, raw_start - deficit * 0.5)
        raw_end = min(duration, raw_end + deficit * 0.5)
        if prev_peak_t is not None:
            raw_start = max(raw_start, (prev_peak_t + peak_t) * 0.5)
        if next_peak_t is not None:
            raw_end = min(raw_end, (peak_t + next_peak_t) * 0.5)

    if raw_end - raw_start > options.max_clip_duration:
        half_max = options.max_clip_duration * 0.5
        raw_start = max(raw_start, peak_t - half_max)
        raw_end = min(raw_end, peak_t + half_max)

    return round(raw_start, 3), round(raw_end, 3), round(motion_start, 3), round(motion_end, 3)


def _detect_post_throw_gestures(
    times: np.ndarray,
    gesture_scores: dict[str, Sequence[float]],
    peak_t: float,
    next_peak_t: float | None,
    duration: float,
    options: SliceOptions,
) -> list[GestureEvent]:
    """Scan the post-throw window after peak_t for any enabled highlight marker gestures."""
    if not options.enabled_gestures or times.size == 0:
        return []

    win_start = peak_t + options.gesture_window_start
    win_end = min(duration, peak_t + options.gesture_window_end)
    if next_peak_t is not None:
        # Stop scanning before the next throw's windup begins
        win_end = min(win_end, max(win_start, next_peak_t - 0.8))

    if win_end <= win_start:
        return []

    mask = (times >= win_start) & (times <= win_end)
    idxs = np.nonzero(mask)[0]
    if idxs.size == 0:
        return []

    dt = float(np.median(np.diff(times))) if times.size > 1 else 1.0 / 15.0
    dt = max(dt, 1e-3)
    thresh = options.gesture_threshold
    events: list[GestureEvent] = []

    for g_name in options.enabled_gestures:
        raw_series = gesture_scores.get(g_name)
        if not raw_series or len(raw_series) != times.size:
            continue

        arr = np.asarray(raw_series, dtype=np.float32)
        segment = arr[idxs]
        seg_times = times[idxs]

        # Find contiguous runs above threshold
        above = segment >= thresh
        if not np.any(above):
            continue

        min_dur = GESTURE_MIN_DURATION.get(g_name, 0.15)
        best_run: tuple[int, int, float] | None = None  # (start_i, end_i, peak_conf)
        run_start: int | None = None

        for j in range(segment.size):
            if above[j] and run_start is None:
                run_start = j
            elif not above[j] and run_start is not None:
                run_end = j - 1
                run_dur = float(seg_times[run_end] - seg_times[run_start]) + dt
                run_peak = float(np.max(segment[run_start : run_end + 1]))
                if run_dur >= min_dur or (min_dur <= 0.10 and run_peak >= min(0.95, thresh + 0.25)):
                    if best_run is None or run_peak > best_run[2]:
                        best_run = (run_start, run_end, run_peak)
                run_start = None

        if run_start is not None:
            run_end = segment.size - 1
            run_dur = float(seg_times[run_end] - seg_times[run_start]) + dt
            run_peak = float(np.max(segment[run_start : run_end + 1]))
            if run_dur >= min_dur or (min_dur <= 0.10 and run_peak >= min(0.95, thresh + 0.25)):
                if best_run is None or run_peak > best_run[2]:
                    best_run = (run_start, run_end, run_peak)

        if best_run is not None:
            s_i, e_i, conf = best_run
            local_peak_i = s_i + int(np.argmax(segment[s_i : e_i + 1]))
            # Refine gesture start slightly earlier where score began rising (> 0.5 * thresh)
            onset_i = s_i
            onset_thresh = thresh * 0.5
            while onset_i > 0 and segment[onset_i - 1] >= onset_thresh:
                onset_i -= 1

            events.append(
                GestureEvent(
                    gesture=g_name,  # type: ignore[arg-type]
                    label=GESTURE_LABELS.get(g_name, g_name),
                    start_time=round(float(seg_times[onset_i]), 3),
                    peak_time=round(float(seg_times[local_peak_i]), 3),
                    end_time=round(float(seg_times[e_i]), 3),
                    confidence=round(float(conf), 3),
                )
            )

    events.sort(key=lambda e: e.start_time)
    return events


def slice_throws(
    signals: TimelineSignals,
    duration: float,
    options: SliceOptions,
) -> list[ThrowClip]:
    """Convert cached per-frame timeline signals into filtered ThrowClip segments."""
    if not signals.times or not signals.throw_score:
        return []

    times = np.asarray(signals.times, dtype=np.float64)
    scores = np.asarray(signals.throw_score, dtype=np.float32)
    pose_arr = (
        np.asarray(signals.pose_score, dtype=np.float32)
        if len(signals.pose_score) == times.size
        else np.zeros_like(scores)
    )
    motion_arr = (
        np.asarray(signals.motion_score, dtype=np.float32)
        if len(signals.motion_score) == times.size
        else np.zeros_like(scores)
    )
    audio_arr = (
        np.asarray(signals.audio_score, dtype=np.float32)
        if len(signals.audio_score) == times.size
        else np.zeros_like(scores)
    )

    peak_indices = _find_throw_peaks(
        times=times,
        scores=scores,
        sensitivity=options.sensitivity,
        min_gap_s=options.min_throw_gap,
    )

    clips: list[ThrowClip] = []
    for k, peak_idx in enumerate(peak_indices):
        peak_t = float(times[peak_idx])
        prev_peak_t = float(times[peak_indices[k - 1]]) if k > 0 else None
        next_peak_t = (
            float(times[peak_indices[k + 1]]) if k + 1 < len(peak_indices) else None
        )

        raw_start, raw_end, _m_start, _m_end = _walk_throw_bounds(
            times=times,
            scores=scores,
            peak_idx=peak_idx,
            duration=duration,
            options=options,
            prev_peak_t=prev_peak_t,
            next_peak_t=next_peak_t,
        )

        gestures = _detect_post_throw_gestures(
            times=times,
            gesture_scores=signals.gesture_scores,
            peak_t=peak_t,
            next_peak_t=next_peak_t,
            duration=duration,
            options=options,
        )

        is_highlight = len(gestures) > 0
        final_end = raw_end
        gesture_trimmed = False

        # Exclude the marker gesture itself from the exported clip when requested
        if options.exclude_gesture_from_clip and gestures:
            earliest_gesture_start = min(g.start_time for g in gestures)
            cut_cap = max(
                peak_t + 0.35,
                earliest_gesture_start - options.gesture_cut_buffer,
            )
            if cut_cap < final_end and cut_cap > raw_start + 0.35:
                final_end = round(cut_cap, 3)
                gesture_trimmed = True

        # Determine kept status & human-readable reason based on filter mode
        if options.gesture_filter_mode == "include_only":
            if is_highlight:
                kept = True
                names = ", ".join(g.label for g in gestures[:2])
                reason = f"Highlight matched: {names}"
            else:
                kept = False
                reason = "Filtered out (no post-throw gesture)"
        elif options.gesture_filter_mode == "exclude_marked":
            if is_highlight:
                kept = False
                names = ", ".join(g.label for g in gestures[:2])
                reason = f"Excluded by gesture: {names}"
            else:
                kept = True
                reason = "Kept (unmarked)"
        else:
            kept = True
            if is_highlight:
                names = ", ".join(g.label for g in gestures[:2])
                reason = f"Tagged highlight: {names}"
            else:
                reason = "Kept"

        # Local window peaks for diagnostics
        w_lo = max(0, peak_idx - 3)
        w_hi = min(times.size, peak_idx + 4)

        safe_end = min(duration, max(raw_start + 0.10, final_end))
        clips.append(
            ThrowClip(
                id=f"throw-{k + 1:03d}",
                index=k + 1,
                start_time=round(raw_start, 3),
                peak_time=round(peak_t, 3),
                end_time=round(safe_end, 3),
                raw_start_time=round(raw_start, 3),
                raw_end_time=round(raw_end, 3),
                confidence=round(float(scores[peak_idx]), 3),
                pose_peak=round(float(np.max(pose_arr[w_lo:w_hi])), 3),
                motion_peak=round(float(np.max(motion_arr[w_lo:w_hi])), 3),
                audio_peak=round(float(np.max(audio_arr[w_lo:w_hi])), 3),
                gestures=gestures,
                is_highlight=is_highlight,
                gesture_trimmed=gesture_trimmed,
                kept=kept,
                filter_reason=reason,
                manual_override=False,
            )
        )

    return clips
