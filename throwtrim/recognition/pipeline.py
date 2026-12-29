from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from ..models import AnalyzeOptions, ROIBox, TimelineSignals, VideoInfo
from .audio import AudioSignals, compute_audio_signals
from .features import FEATURE_DIM, FEATURE_SCHEMA_V1, extract_frame_features
from .frames import (
    VideoDecodeError,
    compute_scaled_dims,
    iter_analysis_frames,
    running_baseline,
    smooth_1d,
)
from .gestures import (
    GESTURE_KEYS,
    detect_silhouette_gestures,
    fuse_audio_clap,
    score_pose_gestures,
)
from .model import ThrowTCN, load_default_model
from .pose import (
    PersonTrack,
    PoseFrame,
    associate_frame_poses,
    create_pose_landmarker,
    extract_pose_frame,
    select_primary_track,
)

# Cap in-memory thumbnail cache at ~48 MB so hour-long 15fps recordings stay bounded
MAX_THUMB_CACHE_BYTES = 48 * 1024 * 1024


@dataclass
class ExtractedVideoData:
    """Intermediate per-frame signals & feature matrix shared by inference and model training."""

    times: np.ndarray
    features: np.ndarray
    pose_score: np.ndarray
    motion_score: np.ndarray
    motion_hi_frac: np.ndarray
    audio: AudioSignals
    pose_gestures: dict[str, np.ndarray]
    pose_detected_ratio: float
    pose_available: bool
    missing_pose_mask: np.ndarray
    effective_roi: Optional[ROIBox]
    processing_seconds: float
    feature_schema_version: str = FEATURE_SCHEMA_V1


def _roi_to_thumb_px(
    roi_box: Optional[ROIBox], thumb_w: int, thumb_h: int
) -> tuple[int, int, int, int]:
    if roi_box is None:
        return 0, 0, thumb_w, thumb_h
    tx0 = max(0, min(thumb_w - 4, int(round(roi_box.x * thumb_w))))
    ty0 = max(0, min(thumb_h - 4, int(round(roi_box.y * thumb_h))))
    tx1 = max(tx0 + 4, min(thumb_w, int(round((roi_box.x + roi_box.w) * thumb_w))))
    ty1 = max(ty0 + 4, min(thumb_h, int(round((roi_box.y + roi_box.h) * thumb_h))))
    return tx0, ty0, tx1, ty1


def _compute_localized_motion(
    frames_gray_thumb: list[np.ndarray],
    roi_thumb_px: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute localized motion energy and high-motion area fraction inside ROI."""
    n = len(frames_gray_thumb)
    local_motion = np.zeros(n, dtype=np.float32)
    hi_fracs = np.zeros(n, dtype=np.float32)
    if n < 2:
        return local_motion, hi_fracs

    x0, y0, x1, y1 = roi_thumb_px
    prev_c = cv2.GaussianBlur(frames_gray_thumb[0][y0:y1, x0:x1], (3, 3), 0)
    for i in range(1, n):
        cur_c = cv2.GaussianBlur(frames_gray_thumb[i][y0:y1, x0:x1], (3, 3), 0)
        diff = cv2.absdiff(cur_c, prev_c)
        dc = np.where(diff > 14, diff.astype(np.float32) - 14.0, 0.0)
        hi_frac = float(np.mean(dc > 25.0))
        hi_fracs[i] = hi_frac
        mean_e = float(np.mean(dc))
        hi_e = float(np.mean(dc[dc > 25.0])) if hi_frac > 0.0 else 0.0
        local_motion[i] = mean_e * 0.6 + hi_e * hi_frac * 2.2
        prev_c = cur_c
    return local_motion, hi_fracs


def _compute_grid_roi_motion(
    grid_energy_history: list[np.ndarray],
    grid_hi_frac_history: list[np.ndarray],
    roi_box: ROIBox,
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate localized ROI motion from compact (R, C) spatial motion grids in O(1) RAM."""
    grid_e = np.stack(grid_energy_history, axis=0)  # (N, R, C)
    grid_h = np.stack(grid_hi_frac_history, axis=0)  # (N, R, C)
    _n, rows, cols = grid_e.shape
    weights = np.zeros((rows, cols), dtype=np.float32)
    rx0, ry0 = roi_box.x, roi_box.y
    rx1, ry1 = roi_box.x + roi_box.w, roi_box.y + roi_box.h
    for r in range(rows):
        cy0, cy1 = r / float(rows), (r + 1) / float(rows)
        oy = max(0.0, min(ry1, cy1) - max(ry0, cy0))
        for c in range(cols):
            cx0, cx1 = c / float(cols), (c + 1) / float(cols)
            ox = max(0.0, min(rx1, cx1) - max(rx0, cx0))
            weights[r, c] = ox * oy
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        weights[:] = 1.0 / float(rows * cols)
    else:
        weights /= w_sum
    motion = np.tensordot(grid_e, weights, axes=([1, 2], [0, 1])).astype(np.float32)
    hi_frac = np.tensordot(grid_h, weights, axes=([1, 2], [0, 1])).astype(np.float32)
    return motion, hi_frac


def _run_frame_pass(
    video: VideoInfo,
    options: AnalyzeOptions,
    explicit_roi: Optional[ROIBox],
    an_w: int,
    an_h: int,
    est_frames: int,
    prefer_cuda: bool,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
):
    use_pose = options.detection_backend in ("hybrid", "pose_only")
    landmarker = None
    mp = None
    pose_available = False
    if use_pose:
        num_poses = 1 if explicit_roi is not None else 3
        landmarker, mp = create_pose_landmarker(num_poses=num_poses)
        pose_available = landmarker is not None

    grid_cols, grid_rows = 6, 4
    grid_energy_history: list[np.ndarray] = []
    grid_hi_frac_history: list[np.ndarray] = []

    # Bound thumbnail storage cleanly for long recordings
    thumb_w, thumb_h = compute_scaled_dims(an_w, an_h, 160)
    per_thumb_bytes = thumb_w * thumb_h
    retain_thumbs = (est_frames * per_thumb_bytes) <= MAX_THUMB_CACHE_BYTES
    if not retain_thumbs:
        # Shrink thumbnail dimensions if a compact 80px thumbnail fits within budget
        small_w, small_h = compute_scaled_dims(an_w, an_h, 80)
        if (est_frames * small_w * small_h) <= MAX_THUMB_CACHE_BYTES:
            thumb_w, thumb_h = small_w, small_h
            retain_thumbs = True

    times_list: list[float] = []
    frames_gray_thumb: list[np.ndarray] = []
    thumb_bytes_used = 0
    roi_motion_raw: list[float] = []
    roi_hi_frac_raw: list[float] = []
    tracks: list[PersonTrack] = []
    next_track_id = 1
    frames_with_any_pose = 0

    prev_gray_blur: Optional[np.ndarray] = None
    last_ts_ms = -1

    if explicit_roi is not None:
        rx0 = max(0, int(round(explicit_roi.x * an_w)))
        ry0 = max(0, int(round(explicit_roi.y * an_h)))
        rx1 = min(an_w, max(rx0 + 4, int(round((explicit_roi.x + explicit_roi.w) * an_w))))
        ry1 = min(an_h, max(ry0 + 4, int(round((explicit_roi.y + explicit_roi.h) * an_h))))

        pad_x = int(round((rx1 - rx0) * 0.18))
        pad_y = int(round((ry1 - ry0) * 0.14))
        px0 = max(0, rx0 - pad_x)
        py0 = max(0, ry0 - pad_y)
        px1 = min(an_w, rx1 + pad_x)
        py1 = min(an_h, ry1 + pad_y)
    else:
        rx0, ry0, rx1, ry1 = 0, 0, an_w, an_h
        px0, py0, px1, py1 = 0, 0, an_w, an_h

    try:
        for idx, t_s, rgb in iter_analysis_frames(
            video,
            options.analysis_fps,
            options.max_width,
            prefer_cuda=prefer_cuda,
            cancel_event=cancel_event,
        ):
            times_list.append(round(t_s, 4))

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
            if retain_thumbs:
                if thumb_bytes_used + thumb_w * thumb_h <= MAX_THUMB_CACHE_BYTES:
                    frames_gray_thumb.append(
                        cv2.resize(gray, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
                    )
                    thumb_bytes_used += thumb_w * thumb_h
                else:
                    # Exceeded runtime budget (e.g. unknown duration turned out to be >1hr)
                    frames_gray_thumb.clear()
                    retain_thumbs = False

            if prev_gray_blur is not None:
                diff = cv2.absdiff(gray_blur, prev_gray_blur)
                diff_clean = np.where(diff > 14, diff.astype(np.float32) - 14.0, 0.0)

                roi_slice = diff_clean[ry0:ry1, rx0:rx1]
                if roi_slice.size > 0:
                    mean_e = float(np.mean(roi_slice))
                    hi_frac = float(np.mean(roi_slice > 25.0))
                    hi_e = float(np.mean(roi_slice[roi_slice > 25.0])) if hi_frac > 0.0 else 0.0
                    roi_motion_raw.append(mean_e * 0.6 + hi_e * hi_frac * 2.2)
                    roi_hi_frac_raw.append(hi_frac)
                else:
                    roi_motion_raw.append(0.0)
                    roi_hi_frac_raw.append(0.0)

                cell_e = np.zeros((grid_rows, grid_cols), dtype=np.float32)
                cell_h = np.zeros((grid_rows, grid_cols), dtype=np.float32)
                ch = max(1, an_h // grid_rows)
                cw = max(1, an_w // grid_cols)
                for r in range(grid_rows):
                    r0 = r * ch
                    r1 = an_h if r == grid_rows - 1 else (r + 1) * ch
                    for c in range(grid_cols):
                        c0 = c * cw
                        c1 = an_w if c == grid_cols - 1 else (c + 1) * cw
                        cell = diff_clean[r0:r1, c0:c1]
                        if cell.size > 0:
                            c_hi = float(np.mean(cell > 25.0))
                            c_mean = float(np.mean(cell))
                            c_hi_e = float(np.mean(cell[cell > 25.0])) if c_hi > 0.0 else 0.0
                            cell_e[r, c] = c_mean * 0.6 + c_hi_e * c_hi * 2.2
                            cell_h[r, c] = c_hi
                grid_energy_history.append(cell_e)
                grid_hi_frac_history.append(cell_h)
            else:
                roi_motion_raw.append(0.0)
                roi_hi_frac_raw.append(0.0)
                grid_energy_history.append(np.zeros((grid_rows, grid_cols), dtype=np.float32))
                grid_hi_frac_history.append(np.zeros((grid_rows, grid_cols), dtype=np.float32))

            prev_gray_blur = gray_blur

            if landmarker is not None and mp is not None:
                crop_rgb = np.ascontiguousarray(rgb[py0:py1, px0:px1])
                ts_ms = max(last_ts_ms + 1, int(round(t_s * 1000.0)))
                last_ts_ms = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                res = landmarker.detect_for_video(mp_img, ts_ms)

                if res.pose_landmarks:
                    crop_x = px0 / float(an_w)
                    crop_y = py0 / float(an_h)
                    crop_w = (px1 - px0) / float(an_w)
                    crop_h = (py1 - py0) / float(an_h)

                    frame_poses: list[PoseFrame] = []
                    for lm_list in res.pose_landmarks:
                        pf = extract_pose_frame(lm_list, crop_x, crop_y, crop_w, crop_h)
                        if pf is not None:
                            frame_poses.append(pf)

                    if frame_poses:
                        frames_with_any_pose += 1
                        next_track_id = associate_frame_poses(
                            tracks, frame_poses, idx, options, next_track_id
                        )

            if progress_cb and (idx % 12 == 0):
                frac = min(0.80, 0.05 + 0.75 * (idx / float(est_frames)))
                progress_cb(frac, f"Analyzing frame {idx + 1} (~{t_s:.1f}s)...")
    finally:
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass

    return (
        times_list,
        frames_gray_thumb,
        thumb_w,
        thumb_h,
        roi_motion_raw,
        roi_hi_frac_raw,
        grid_energy_history,
        grid_hi_frac_history,
        tracks,
        frames_with_any_pose,
        pose_available,
    )


def extract_video_data(
    video: VideoInfo,
    options: AnalyzeOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    feature_schema_version: str = FEATURE_SCHEMA_V1,
    cancel_event: Optional[threading.Event] = None,
) -> ExtractedVideoData:
    """Decode video, track primary thrower pose, extract motion/audio cues and 40-dim features."""
    t_start = time.perf_counter()

    if progress_cb:
        progress_cb(0.02, "Preparing video and pose tracker...")

    an_w, an_h = compute_scaled_dims(video.display_width, video.display_height, options.max_width)
    est_frames = max(1, int(math.ceil(max(video.duration, 0.5) * options.analysis_fps)))

    # Apply explicit ROI strictly in `roi` mode so stale ROIs never pollute `auto` or `full_frame`
    explicit_roi: Optional[ROIBox] = (
        options.roi.clamped() if (options.tracking_mode == "roi" and options.roi is not None) else None
    )
    if options.tracking_mode == "roi" and explicit_roi is None:
        explicit_roi = ROIBox(x=0.15, y=0.08, w=0.70, h=0.88)

    use_cuda_first = video.rotation == 0 and (video.display_width >= 1920 or video.is_high_fps)
    try:
        (
            times_list,
            frames_gray_thumb,
            thumb_w,
            thumb_h,
            roi_motion_raw,
            roi_hi_frac_raw,
            grid_energy_history,
            grid_hi_frac_history,
            tracks,
            frames_with_any_pose,
            pose_available,
        ) = _run_frame_pass(
            video=video,
            options=options,
            explicit_roi=explicit_roi,
            an_w=an_w,
            an_h=an_h,
            est_frames=est_frames,
            prefer_cuda=use_cuda_first,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    except VideoDecodeError:
        if not use_cuda_first or (cancel_event is not None and cancel_event.is_set()):
            raise
        if progress_cb:
            progress_cb(0.04, "CUDA decode interrupted; restarting cleanly on CPU...")
        (
            times_list,
            frames_gray_thumb,
            thumb_w,
            thumb_h,
            roi_motion_raw,
            roi_hi_frac_raw,
            grid_energy_history,
            grid_hi_frac_history,
            tracks,
            frames_with_any_pose,
            pose_available,
        ) = _run_frame_pass(
            video=video,
            options=options,
            explicit_roi=explicit_roi,
            an_w=an_w,
            an_h=an_h,
            est_frames=est_frames,
            prefer_cuda=False,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    n = len(times_list)
    times = np.asarray(times_list, dtype=np.float64)
    if n == 0:
        raise VideoDecodeError(f"Decoded 0 frames from {video.filename}")

    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / options.analysis_fps

    # Select & stitch primary thrower track
    selected_track = select_primary_track(tracks, n, options, explicit_roi)
    track_frames: dict[int, PoseFrame] = selected_track.frames if selected_track is not None else {}

    real_pose_count = sum(1 for f in track_frames.values() if not f.interpolated)
    pose_detected_ratio = (
        real_pose_count / float(n)
        if selected_track is not None
        else frames_with_any_pose / float(n)
    )

    # Compute effective ROI
    effective_roi = explicit_roi
    if effective_roi is None and len(track_frames) >= max(3, int(n * 0.12)):
        xs0 = [f.min_x for f in track_frames.values()]
        ys0 = [f.min_y for f in track_frames.values()]
        xs1 = [f.max_x for f in track_frames.values()]
        ys1 = [f.max_y for f in track_frames.values()]
        x0_n = float(np.percentile(xs0, 8))
        y0_n = float(np.percentile(ys0, 8))
        x1_n = float(np.percentile(xs1, 92))
        y1_n = float(np.percentile(ys1, 92))
        effective_roi = ROIBox(
            x=max(0.0, x0_n),
            y=max(0.0, y0_n),
            w=max(0.12, min(1.0 - max(0.0, x0_n), x1_n - max(0.0, x0_n))),
            h=max(0.18, min(1.0 - max(0.0, y0_n), y1_n - max(0.0, y0_n))),
        ).clamped()

    if explicit_roi is None and effective_roi is not None and options.tracking_mode == "auto":
        roi_thumb_px = _roi_to_thumb_px(effective_roi, thumb_w, thumb_h)
        if len(frames_gray_thumb) == n:
            motion_raw, motion_hi_frac = _compute_localized_motion(frames_gray_thumb, roi_thumb_px)
        else:
            motion_raw, motion_hi_frac = _compute_grid_roi_motion(
                grid_energy_history, grid_hi_frac_history, effective_roi
            )
    elif explicit_roi is None and options.tracking_mode == "auto" and grid_energy_history:
        grid_stack = np.stack(grid_energy_history, axis=0)
        # Group 6 grid columns into 3 horizontal thirds for legacy zone selection
        n_g, _r_g, c_g = grid_stack.shape
        thirds = 3
        col_series = np.zeros((n_g, thirds), dtype=np.float32)
        for t_i in range(thirds):
            c0 = (t_i * c_g) // thirds
            c1 = ((t_i + 1) * c_g) // thirds
            col_series[:, t_i] = np.mean(grid_stack[:, :, c0:c1], axis=(1, 2))
        best_col = 0
        best_burst = -1.0
        for c in range(thirds):
            s = col_series[:, c]
            med = float(np.percentile(s, 45)) + 0.15
            p98 = float(np.percentile(s, 98))
            burst = (p98 - med) * (p98 / med)
            if burst > best_burst:
                best_burst = burst
                best_col = c
        motion_raw = col_series[:, best_col].astype(np.float32)
        motion_hi_frac = np.asarray(roi_hi_frac_raw, dtype=np.float32)
        cw = max(1, an_w // thirds)
        ex0 = best_col * cw
        ex1 = an_w if best_col == thirds - 1 else (best_col + 1) * cw
        effective_roi = ROIBox(
            x=round(ex0 / float(an_w), 3),
            y=0.05,
            w=round((ex1 - ex0) / float(an_w), 3),
            h=0.90,
        ).clamped()
        roi_thumb_px = _roi_to_thumb_px(effective_roi, thumb_w, thumb_h)
    else:
        motion_raw = np.asarray(roi_motion_raw, dtype=np.float32)
        motion_hi_frac = np.asarray(roi_hi_frac_raw, dtype=np.float32)
        roi_thumb_px = _roi_to_thumb_px(effective_roi, thumb_w, thumb_h)

    if progress_cb:
        progress_cb(0.84, "Analyzing audio impulses and kinematics...")

    audio = compute_audio_signals(video=video, times=times, use_audio=options.use_audio)

    # Suppress motion spikes on frames where tracked subject walks right past the lens
    if len(track_frames) >= 5:
        ref_t = float(np.median([f.torso_h for f in track_frames.values()]))
        for idx_f, pf in track_frames.items():
            if pf.torso_h > ref_t * 1.75:
                motion_raw[idx_f] = 0.0

    base_r = max(4, int(round(1.4 / max(dt, 1e-3))))
    motion_smooth = smooth_1d(motion_raw, max(1, int(round(0.08 / max(dt, 1e-3)))))
    motion_baseline = running_baseline(motion_smooth, base_r, percentile=30.0)
    motion_burst = np.maximum(0.0, motion_smooth - motion_baseline * 0.85)
    m_p99 = float(np.percentile(motion_burst, 99.0)) if n > 0 else 0.0
    motion_score = np.clip(motion_burst / max(1.8, m_p99), 0.0, 1.0).astype(np.float32)

    aspect_ratio = (
        float(video.display_width) / float(max(1, video.display_height))
        if video.display_width > 0 and video.display_height > 0
        else 1.0
    )

    # Extract 40-dim kinematic + motion + audio features + heuristic pose score
    features, pose_score = extract_frame_features(
        times=times,
        track_frames=track_frames,
        motion_score=motion_score,
        motion_hi_frac=motion_hi_frac,
        audio=audio,
        aspect_ratio=aspect_ratio,
        schema_version=feature_schema_version,
    )

    # Post-throw marker gestures
    if track_frames and pose_detected_ratio >= 0.08:
        pose_gestures = score_pose_gestures(track_frames, times)
    else:
        pose_gestures = {
            "cross_overhead": np.zeros(n, dtype=np.float32),
            "clap": np.zeros(n, dtype=np.float32),
            "hands_up": np.zeros(n, dtype=np.float32),
            "one_hand_high": np.zeros(n, dtype=np.float32),
        }

    missing_pose_mask = np.ones(n, dtype=np.bool_)
    for i in track_frames.keys():
        if 0 <= i < n:
            missing_pose_mask[i] = False

    if np.any(missing_pose_mask) and len(frames_gray_thumb) == n:
        sil_gestures = detect_silhouette_gestures(frames_gray_thumb, roi_thumb_px, audio.clap)
        for k in ("cross_overhead", "clap", "hands_up", "one_hand_high"):
            pose_gestures[k] = np.where(
                missing_pose_mask,
                np.maximum(pose_gestures[k], sil_gestures[k]),
                pose_gestures[k],
            )

    fuse_audio_clap(pose_gestures, audio.clap, dt, pose_detected_ratio)

    return ExtractedVideoData(
        times=times,
        features=features,
        pose_score=pose_score,
        motion_score=motion_score,
        motion_hi_frac=motion_hi_frac,
        audio=audio,
        pose_gestures=pose_gestures,
        pose_detected_ratio=pose_detected_ratio,
        pose_available=pose_available,
        missing_pose_mask=missing_pose_mask,
        effective_roi=effective_roi,
        processing_seconds=round(time.perf_counter() - t_start, 3),
        feature_schema_version=feature_schema_version,
    )


def _compute_heuristic_throw_score(
    data: ExtractedVideoData,
    options: AnalyzeOptions,
    has_usable_audio: bool,
) -> tuple[np.ndarray, str]:
    """Improved fallback heuristic score when ML model is disabled or pose is unavailable."""
    pose_score = data.pose_score
    motion_score = data.motion_score
    audio_score = data.audio.throw_score
    effective_backend = options.detection_backend

    if options.detection_backend == "pose_only":
        if data.pose_available and data.pose_detected_ratio >= 0.10:
            return pose_score.copy(), effective_backend
        return motion_score.copy(), "motion_fallback"

    if options.detection_backend == "motion_audio":
        if has_usable_audio:
            return np.clip(0.80 * motion_score + 0.20 * audio_score, 0.0, 1.0), effective_backend
        return motion_score.copy(), effective_backend

    # hybrid heuristic
    if data.pose_available and data.pose_detected_ratio >= 0.20:
        if has_usable_audio:
            combined = 0.62 * pose_score + 0.24 * motion_score + 0.14 * audio_score
        else:
            combined = 0.72 * pose_score + 0.28 * motion_score
        synergy = np.sqrt(np.maximum(0.0, pose_score * motion_score)) * 0.22
        audio_gated_floor = np.where(
            data.missing_pose_mask & (audio_score >= 0.35),
            0.52 * motion_score + 0.25 * audio_score,
            0.0,
        )
        hybrid_raw = np.maximum(combined + synergy, audio_gated_floor)
        return np.clip(hybrid_raw, 0.0, 1.0).astype(np.float32), effective_backend

    if data.pose_available and data.pose_detected_ratio >= 0.08:
        w_a = 0.16 if has_usable_audio else 0.0
        score = np.clip(
            0.35 * pose_score + (0.65 - w_a) * motion_score + w_a * audio_score,
            0.0,
            1.0,
        )
        return score.astype(np.float32), "hybrid (low pose)"

    if has_usable_audio:
        return (
            np.clip(0.82 * motion_score + 0.18 * audio_score, 0.0, 1.0).astype(np.float32),
            "motion_audio (pose fallback)",
        )
    return motion_score.copy(), "motion_audio (pose fallback)"


def analyze_video(
    video: VideoInfo,
    options: AnalyzeOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    model_override: Optional[ThrowTCN] = None,
    cancel_event: Optional[threading.Event] = None,
) -> TimelineSignals:
    """Run modular pose + motion + audio + trained TCN throw recognition."""
    t_start = time.perf_counter()
    model = model_override if model_override is not None else load_default_model()
    schema_ver = model.config.feature_schema_version if model is not None else FEATURE_SCHEMA_V1

    data = extract_video_data(
        video,
        options,
        progress_cb=progress_cb,
        feature_schema_version=schema_ver,
        cancel_event=cancel_event,
    )
    n = data.times.size

    dt = float(np.median(np.diff(data.times))) if n > 1 else 1.0 / options.analysis_fps
    has_usable_audio = bool(
        options.use_audio and video.has_audio and float(np.max(data.audio.throw_score)) > 0.12
    )

    if progress_cb:
        progress_cb(0.92, "Scoring throws with temporal recognition model...")

    model_version = ""
    activity_score = np.zeros(n, dtype=np.float32)

    use_ml = (
        model is not None
        and model.config.feature_schema_version == data.feature_schema_version
        and options.detection_backend == "hybrid"
        and data.pose_available
        and data.pose_detected_ratio >= 0.15
    )

    if use_ml and model is not None:
        release_prob, activity_prob = model.predict(data.features, times=data.times)
        heur_score, _ = _compute_heuristic_throw_score(data, options, has_usable_audio)
        sync_mot_aud = (
            float(np.max(data.motion_score * data.audio.throw_score)) if has_usable_audio else 0.0
        )
        ood_evidence = (data.pose_detected_ratio < 0.65) or (sync_mot_aud >= 0.40)
        if float(np.max(release_prob)) < 0.35 and float(np.max(heur_score)) >= 0.68 and ood_evidence:
            use_ml = False
            throw_score = heur_score
            activity_score = smooth_1d(
                np.clip(0.65 * data.pose_score + 0.35 * data.motion_score, 0.0, 1.0),
                max(1, int(round(0.25 / max(dt, 1e-3)))),
            ).astype(np.float32)
            effective_backend = "hybrid (heuristic fallback)"
            model_version = ""
        else:
            throw_score = release_prob.astype(np.float32)
            activity_score = activity_prob.astype(np.float32)
            effective_backend = f"hybrid_ml ({model.config.version})"
            model_version = model.config.version
    else:
        throw_score, effective_backend = _compute_heuristic_throw_score(
            data, options, has_usable_audio
        )
        activity_score = smooth_1d(
            np.clip(0.65 * data.pose_score + 0.35 * data.motion_score, 0.0, 1.0),
            max(1, int(round(0.25 / max(dt, 1e-3)))),
        ).astype(np.float32)

    if not use_ml:
        overhead_g = np.maximum(
            data.pose_gestures["cross_overhead"], data.pose_gestures["hands_up"]
        )
        if np.any(overhead_g > 0.55):
            g_pad = max(2, int(round(0.45 / max(dt, 1e-3))))
            g_mask = np.zeros(n, dtype=np.float32)
            for i in range(n):
                if overhead_g[i] > 0.55:
                    lo_g = max(0, i - g_pad)
                    hi_g = min(n, i + g_pad + 1)
                    g_mask[lo_g:hi_g] = np.maximum(g_mask[lo_g:hi_g], overhead_g[i])
            throw_score = throw_score * (1.0 - 0.65 * g_mask)

    throw_score = smooth_1d(throw_score, max(1, int(round(0.06 / max(dt, 1e-3))))).astype(np.float32)
    if not use_ml:
        max_ts = float(np.max(throw_score))
        if max_ts > 0.35:
            throw_score = np.clip(throw_score / max(0.85, max_ts), 0.0, 1.0)
    else:
        throw_score = np.clip(throw_score, 0.0, 1.0)

    gesture_scores: dict[str, list[float]] = {
        "cross_overhead": [round(float(v), 4) for v in data.pose_gestures["cross_overhead"]],
        "clap": [round(float(v), 4) for v in data.pose_gestures["clap"]],
        "hands_up": [round(float(v), 4) for v in data.pose_gestures["hands_up"]],
        "one_hand_high": [round(float(v), 4) for v in data.pose_gestures["one_hand_high"]],
        "audio_clap": [round(float(v), 4) for v in data.audio.clap],
    }

    elapsed = round(time.perf_counter() - t_start, 3)
    if progress_cb:
        progress_cb(1.0, f"Analysis complete in {elapsed:.1f}s")

    return TimelineSignals(
        times=[round(float(t), 4) for t in data.times],
        throw_score=[round(float(v), 4) for v in throw_score],
        activity_score=[round(float(v), 4) for v in activity_score],
        pose_score=[round(float(v), 4) for v in data.pose_score],
        motion_score=[round(float(v), 4) for v in data.motion_score],
        audio_score=[round(float(v), 4) for v in data.audio.throw_score],
        gesture_scores=gesture_scores,
        pose_detected_ratio=round(float(data.pose_detected_ratio), 4),
        effective_backend=effective_backend,
        model_version=model_version,
        effective_roi=data.effective_roi,
        analysis_fps=options.analysis_fps,
        processing_seconds=elapsed,
    )
