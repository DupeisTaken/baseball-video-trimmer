from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .models import (
    GESTURE_LABELS,
    GestureEvent,
    SliceOptions,
    ThrowClip,
    TimelineSignals,
)
from .recognition.frames import smooth_1d

# Heuristic tightness preset parameters (used when ML activity_score is absent):
# (walk_back_thresh_ratio, walk_fwd_thresh_ratio, max_walk_back_s, max_walk_fwd_s, base_pre_s, base_post_s)
TIGHTNESS_PRESETS: dict[str, tuple[float, float, float, float, float, float]] = {
    "full_motion": (0.18, 0.16, 3.5, 1.8, 0.35, 0.35),
    "tight_mechanics": (0.34, 0.30, 1.1, 0.65, 0.10, 0.12),
    "include_flight": (0.18, 0.14, 3.5, 2.0, 0.35, 1.45),
}

# ML activity-curve tightness presets (used when trained ThrowTCN provides activity_score):
# (act_back_thresh, act_fwd_thresh, rel_mult, max_walk_back_s, max_walk_fwd_s, quiet_back_s, quiet_fwd_s, base_pre_s, base_post_s)
ML_ACTIVITY_PRESETS: dict[
    str, tuple[float, float, float, float, float, float, float, float, float]
] = {
    "full_motion": (0.36, 0.38, 0.55, 10.0, 2.8, 0.45, 0.22, 0.08, 0.05),
    "tight_mechanics": (0.62, 0.60, 0.80, 1.6, 0.85, 0.18, 0.14, 0.04, 0.04),
    "include_flight": (0.34, 0.35, 0.52, 10.0, 3.0, 0.45, 0.24, 0.08, 1.15),
}

# Minimum sustained duration (seconds) for each gesture type to reduce single-frame jitter
GESTURE_MIN_DURATION: dict[str, float] = {
    "cross_overhead": 0.18,
    "clap": 0.08,
    "hands_up": 0.22,
    "one_hand_high": 0.24,
    "audio_clap": 0.05,
}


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
    # sensitivity=0.55 => threshold ~0.41; sensitivity=0.95 => ~0.13; sensitivity=0.10 => ~0.71
    threshold = float(np.clip(0.78 - 0.68 * sensitivity, 0.10, 0.85))
    prominence_min = max(0.06, threshold * 0.28)

    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    dt = max(dt, 1e-3)
    smooth_r = max(1, int(round(0.08 / dt)))
    smooth = smooth_1d(scores, smooth_r)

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

    if not candidates and float(np.max(smooth)) >= threshold:
        idx = int(np.argmax(smooth))
        candidates.append((idx, float(smooth[idx])))

    candidates.sort(key=lambda pair: pair[1], reverse=True)
    selected: list[int] = []
    for idx, _ in candidates:
        t = float(times[idx])
        if all(abs(t - float(times[s])) >= min_gap_s for s in selected):
            selected.append(idx)

    selected.sort()
    return selected


def _find_valley_split(
    times: np.ndarray,
    curve: np.ndarray,
    left_peak_idx: int,
    right_peak_idx: int,
) -> float:
    """Find the lowest-activity valley timestamp strictly between two consecutive throw peaks.

    Prevents arithmetic midpoints from chopping off a long drill windup when the previous
    throw's follow-through ended much closer to left_peak than right_peak.
    """
    t_l = float(times[left_peak_idx])
    t_r = float(times[right_peak_idx])
    mid = (t_l + t_r) * 0.5
    if right_peak_idx <= left_peak_idx + 2 or t_r - t_l < 0.70:
        return mid

    lo_t = min(mid, t_l + 0.35)
    hi_t = max(mid, t_r - 0.35)
    mask = (times >= lo_t) & (times <= hi_t)
    idxs = np.nonzero(mask)[0]
    if idxs.size == 0:
        return mid

    seg = curve[idxs]
    min_val = float(np.min(seg))
    near_min = idxs[seg <= min_val + 0.05]
    if near_min.size == 0:
        cand = float(times[idxs[int(np.argmin(seg))]])
    else:
        pick = int(near_min[min(near_min.size - 1, max(0, int(near_min.size * 0.35)))])
        cand = float(times[pick])
    return float(np.clip(cand, t_l + 1e-3, t_r - 1e-3))


def _walk_throw_bounds(
    times: np.ndarray,
    scores: np.ndarray,
    activity: Optional[np.ndarray],
    peak_idx: int,
    duration: float,
    options: SliceOptions,
    prev_split_t: float | None,
    next_split_t: float | None,
) -> tuple[float, float, float, float]:
    """Walk backward to windup/drill start and forward to follow-through end, then apply padding."""
    n = times.size
    peak_t = float(times[peak_idx])
    peak_val = max(float(scores[peak_idx]), 0.1)

    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    dt = max(dt, 1e-3)

    if activity is not None and activity.size == n:
        (
            act_back_th,
            act_fwd_th,
            rel_mult,
            max_back_s,
            max_fwd_s,
            quiet_back_s,
            quiet_fwd_s,
            base_pre_s,
            base_post_s,
        ) = ML_ACTIVITY_PRESETS.get(options.tightness, ML_ACTIVITY_PRESETS["full_motion"])

        env = smooth_1d(activity, max(1, int(round(0.10 / dt))))
        local_act_peak = float(np.max(env[max(0, peak_idx - 4) : min(n, peak_idx + 5)]))
        back_thresh = min(act_back_th, max(0.20, local_act_peak * rel_mult))
        fwd_thresh = min(act_fwd_th, max(0.22, local_act_peak * rel_mult))

        quiet_back_frames = max(2, int(round(quiet_back_s / dt)))
        quiet_fwd_frames = max(2, int(round(quiet_fwd_s / dt)))

        quiet_count = 0
        start_idx = peak_idx
        for i in range(peak_idx - 1, -1, -1):
            if peak_t - float(times[i]) > max_back_s:
                break
            if prev_split_t is not None and float(times[i]) < prev_split_t:
                break
            if env[i] < back_thresh:
                quiet_count += 1
                if quiet_count >= quiet_back_frames:
                    break
            else:
                quiet_count = 0
                start_idx = i

        quiet_count = 0
        end_idx = peak_idx
        for i in range(peak_idx + 1, n):
            if float(times[i]) - peak_t > max_fwd_s:
                break
            if next_split_t is not None and float(times[i]) > next_split_t:
                break
            if env[i] < fwd_thresh:
                quiet_count += 1
                if quiet_count >= quiet_fwd_frames:
                    break
            else:
                quiet_count = 0
                end_idx = i

        motion_start = float(times[start_idx])
        motion_end = float(times[end_idx])

        pre_pad_eff = options.pre_pad * 0.55
        post_pad_eff = options.post_pad * 0.45
        raw_start = max(0.0, motion_start - base_pre_s - pre_pad_eff)
        raw_end = min(duration, motion_end + base_post_s + post_pad_eff)
    else:
        (
            back_ratio,
            fwd_ratio,
            max_back_s,
            max_fwd_s,
            base_pre_s,
            base_post_s,
        ) = TIGHTNESS_PRESETS.get(options.tightness, TIGHTNESS_PRESETS["full_motion"])

        env = smooth_1d(scores, max(1, int(round(0.12 / dt))))
        back_thresh = max(0.06, peak_val * back_ratio)
        fwd_thresh = max(0.06, peak_val * fwd_ratio)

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

    # Strictly enforce disjoint clip bounds at valley splits
    if prev_split_t is not None:
        raw_start = max(raw_start, prev_split_t)
    if next_split_t is not None:
        raw_end = min(raw_end, next_split_t)

    # Enforce min_clip_duration without violating disjoint split bounds
    if raw_end - raw_start < options.min_clip_duration:
        deficit = options.min_clip_duration - (raw_end - raw_start)
        raw_start = max(0.0, raw_start - deficit * 0.5)
        raw_end = min(duration, raw_end + deficit * 0.5)
        if prev_split_t is not None:
            raw_start = max(raw_start, prev_split_t)
        if next_split_t is not None:
            raw_end = min(raw_end, next_split_t)

    # Enforce max_clip_duration by reallocating unused pre/post budget instead of over-chopping
    if raw_end - raw_start > options.max_clip_duration:
        pre_len = max(0.0, peak_t - raw_start)
        post_len = max(0.0, raw_end - peak_t)
        target_pre = options.max_clip_duration * 0.78
        target_post = options.max_clip_duration * 0.22
        if pre_len <= target_pre:
            raw_end = min(raw_end, raw_start + options.max_clip_duration)
        elif post_len <= target_post:
            raw_start = max(raw_start, raw_end - options.max_clip_duration)
        else:
            raw_start = max(raw_start, peak_t - target_pre)
            raw_end = min(raw_end, peak_t + target_post)

    raw_start = min(raw_start, max(0.0, duration - 0.10))
    raw_end = min(duration, max(raw_start + 0.10, raw_end))
    return round(raw_start, 3), round(raw_end, 3), round(motion_start, 3), round(motion_end, 3)


def _detect_post_throw_gestures(
    times: np.ndarray,
    gesture_scores: dict[str, Sequence[float]],
    peak_t: float,
    next_bound_t: float | None,
    duration: float,
    options: SliceOptions,
) -> list[GestureEvent]:
    """Scan the post-throw window after peak_t for any enabled highlight marker gestures."""
    if not options.enabled_gestures or times.size == 0:
        return []

    win_start = peak_t + options.gesture_window_start
    win_end = min(duration, peak_t + options.gesture_window_end)
    if next_bound_t is not None:
        win_end = min(win_end, max(win_start, next_bound_t))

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

        above = segment >= thresh
        if not np.any(above):
            continue

        min_dur = GESTURE_MIN_DURATION.get(g_name, 0.15)
        best_run: tuple[int, int, float] | None = None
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
    eff_duration = max(float(duration), float(times[-1])) if times.size > 0 else float(duration)
    if eff_duration <= 0.0:
        return []

    use_ml_activity = bool(
        signals.model_version
        and signals.activity_score
        and len(signals.activity_score) == times.size
    )
    activity_arr: Optional[np.ndarray] = (
        np.asarray(signals.activity_score, dtype=np.float32) if use_ml_activity else None
    )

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

    # Pre-compute valley splits between consecutive detected throw peaks
    split_curve = activity_arr if activity_arr is not None else scores
    splits: list[float] = []
    for k in range(len(peak_indices) - 1):
        splits.append(_find_valley_split(times, split_curve, peak_indices[k], peak_indices[k + 1]))

    # Pass 1: compute raw & motion bounds for every throw so Pass 2 gesture scan never bleeds
    # into the next throw's long drill windup.
    bounds: list[tuple[float, float, float, float]] = []
    for k, peak_idx in enumerate(peak_indices):
        prev_split_t = splits[k - 1] if k > 0 else None
        next_split_t = splits[k] if k < len(splits) else None
        bounds.append(
            _walk_throw_bounds(
                times=times,
                scores=scores,
                activity=activity_arr,
                peak_idx=peak_idx,
                duration=eff_duration,
                options=options,
                prev_split_t=prev_split_t,
                next_split_t=next_split_t,
            )
        )

    clips: list[ThrowClip] = []
    for k, peak_idx in enumerate(peak_indices):
        peak_t = float(times[peak_idx])
        raw_start, raw_end, _m_start, m_end = bounds[k]

        next_bound_t: float | None = None
        if k + 1 < len(peak_indices):
            next_peak_t = float(times[peak_indices[k + 1]])
            next_motion_start = bounds[k + 1][2]
            next_bound_t = min(next_peak_t - 0.8, next_motion_start)

        gestures = _detect_post_throw_gestures(
            times=times,
            gesture_scores=signals.gesture_scores,
            peak_t=peak_t,
            next_bound_t=next_bound_t,
            duration=eff_duration,
            options=options,
        )

        is_highlight = len(gestures) > 0
        final_end = raw_end
        gesture_trimmed = False

        if options.exclude_gesture_from_clip and gestures:
            earliest_gesture_start = min(g.start_time for g in gestures)
            min_tail = peak_t + 0.35
            # In ML mode when gesture_filter_mode == "all", protect active follow-through from
            # premature cuts caused by follow-through arm recoil triggering `one_hand_high`.
            if activity_arr is not None and options.gesture_filter_mode == "all":
                g_idx = int(np.searchsorted(times, earliest_gesture_start))
                g_idx = min(max(g_idx, 0), times.size - 1)
                if float(activity_arr[g_idx]) >= 0.50:
                    min_tail = max(min_tail, min(raw_end, m_end))
            cut_cap = max(
                min_tail,
                earliest_gesture_start - options.gesture_cut_buffer,
            )
            if cut_cap < final_end and cut_cap > raw_start + 0.35:
                final_end = round(cut_cap, 3)
                gesture_trimmed = True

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

        w_lo = max(0, peak_idx - 3)
        w_hi = min(times.size, peak_idx + 4)

        safe_end = min(eff_duration, max(raw_start + 0.10, final_end))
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
