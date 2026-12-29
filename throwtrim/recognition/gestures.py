from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from .frames import smooth_1d
from .pose import PoseFrame

GESTURE_KEYS = (
    "cross_overhead",
    "clap",
    "hands_up",
    "one_hand_high",
    "audio_clap",
)


def score_pose_gestures(
    track_frames: dict[int, PoseFrame],
    times: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-frame post-throw marker gesture scores from pose landmarks."""
    n = times.size
    gestures: dict[str, np.ndarray] = {
        "cross_overhead": np.zeros(n, dtype=np.float32),
        "clap": np.zeros(n, dtype=np.float32),
        "hands_up": np.zeros(n, dtype=np.float32),
        "one_hand_high": np.zeros(n, dtype=np.float32),
    }
    if not track_frames or n < 2:
        return gestures

    ref_torso = max(0.07, float(np.median([f.torso_h for f in track_frames.values()])))
    dt_med = max(1e-3, float(np.median(np.diff(times)))) if n > 1 else 1.0 / 15.0
    prev_idx: Optional[int] = None
    prev_wr_dist: Optional[float] = None

    for i in range(n):
        pf = track_frames.get(i)
        if pf is None:
            continue

        scale = max(pf.torso_h, ref_torso * 0.72, 0.06)
        sh_w = max(pf.shoulder_w, 0.04)

        lw_above_sh = (pf.mid_sh_y - pf.l_wr[1]) / scale
        rw_above_sh = (pf.mid_sh_y - pf.r_wr[1]) / scale
        lw_above_head = (pf.nose_y - pf.l_wr[1]) / scale
        rw_above_head = (pf.nose_y - pf.r_wr[1]) / scale

        wr_dist = math.hypot(pf.l_wr[0] - pf.r_wr[0], pf.l_wr[1] - pf.r_wr[1])
        wr_dx = abs(pf.l_wr[0] - pf.r_wr[0])
        el_dx = abs(pf.l_el[0] - pf.r_el[0])

        sh_sign = pf.l_sh[0] - pf.r_sh[0]
        wr_sign = pf.l_wr[0] - pf.r_wr[0]
        is_crossed = (abs(sh_sign) > 0.02 * scale) and ((sh_sign * wr_sign) < 0)

        # 1. cross_overhead: both wrists overhead AND crossed or forming overhead diamond/X
        both_overhead = min(lw_above_sh, rw_above_sh)
        if both_overhead > 0.22:
            elev_s = float(np.clip((both_overhead - 0.22) / 0.45, 0.0, 1.0))
            close_s = float(np.clip(1.0 - (wr_dist / (sh_w * 0.95)), 0.0, 1.0))
            elbows_wider = el_dx > max(wr_dx * 1.15, sh_w * 0.70)
            if is_crossed or close_s > 0.35 or (elbows_wider and wr_dx < sh_w * 1.05):
                cross_factor = 1.0 if is_crossed else max(close_s, 0.82 if elbows_wider else 0.0)
                x_shape = 1.0 if elbows_wider else 0.78
                gestures["cross_overhead"][i] = float(
                    np.clip(elev_s * cross_factor * x_shape, 0.0, 1.0)
                )

        # 2. hands_up: both wrists clearly above head/shoulders AND held wide/apart
        if both_overhead > 0.30 and not is_crossed:
            elbows_wider = el_dx > max(wr_dx * 1.18, sh_w * 0.75)
            if not elbows_wider and wr_dx >= sh_w * 0.55:
                elev_s = float(np.clip((both_overhead - 0.30) / 0.45, 0.0, 1.0))
                head_s = float(np.clip((min(lw_above_head, rw_above_head) + 0.15) / 0.45, 0.3, 1.0))
                apart_s = float(np.clip((wr_dx / sh_w - 0.50) / 0.50, 0.0, 1.0))
                gestures["hands_up"][i] = float(np.clip(elev_s * head_s * apart_s, 0.0, 1.0))

        # 3. one_hand_high: one hand raised clearly above head, other clearly low
        hi_above_sh = max(lw_above_sh, rw_above_sh)
        lo_above_sh = min(lw_above_sh, rw_above_sh)
        hi_above_head = max(lw_above_head, rw_above_head)
        if hi_above_sh > 0.48 and hi_above_head > 0.10 and lo_above_sh < 0.02:
            hi_s = float(np.clip((hi_above_sh - 0.48) / 0.45, 0.0, 1.0))
            head_s = float(np.clip((hi_above_head - 0.05) / 0.30, 0.0, 1.0))
            lo_s = float(np.clip((0.05 - lo_above_sh) / 0.35, 0.0, 1.0))
            gestures["one_hand_high"][i] = float(np.clip(hi_s * head_s * lo_s, 0.0, 1.0))

        # 4. clap: wrists converge tightly in front of chest WITH active closing motion
        in_chest_zone = (-0.75 < lw_above_sh < 0.25) and (-0.75 < rw_above_sh < 0.25)
        if in_chest_zone and wr_dist < sh_w * 0.68:
            prox_s = float(np.clip(1.0 - (wr_dist / (sh_w * 0.68)), 0.0, 1.0))
            close_vel = 0.0
            if prev_wr_dist is not None and prev_idx is not None and (i - prev_idx) <= 3:
                dt = max(dt_med * 0.25, float(times[i] - times[prev_idx]), 1e-3)
                close_vel = max(0.0, (prev_wr_dist - wr_dist) / (sh_w * dt))
            vel_bonus = float(np.clip(close_vel / 3.5, 0.0, 1.0))
            # Require at least modest closing velocity so passively resting hands together doesn't false-trigger
            if vel_bonus >= 0.15:
                gestures["clap"][i] = float(
                    np.clip(prox_s * (0.45 + 0.55 * vel_bonus), 0.0, 0.92)
                )

        prev_idx = i
        prev_wr_dist = wr_dist

    for k in ("cross_overhead", "hands_up", "one_hand_high"):
        gestures[k] = smooth_1d(gestures[k], 1).astype(np.float32)

    return gestures


def detect_silhouette_gestures(
    frames_gray: list[np.ndarray],
    roi_px: tuple[int, int, int, int],
    audio_clap: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fallback visual gesture detector when pose landmarks are unavailable."""
    n = len(frames_gray)
    out = {
        "cross_overhead": np.zeros(n, dtype=np.float32),
        "clap": np.zeros(n, dtype=np.float32),
        "hands_up": np.zeros(n, dtype=np.float32),
        "one_hand_high": np.zeros(n, dtype=np.float32),
    }
    if n < 5:
        return out

    x0, y0, x1, y1 = roi_px
    roi_h = max(8, y1 - y0)
    roi_w = max(8, x1 - x0)

    sample_idxs = np.linspace(0, n - 1, min(n, 25), dtype=int)
    stack = np.stack([frames_gray[idx][y0:y1, x0:x1] for idx in sample_idxs], axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)

    overhead_y = max(4, int(roi_h * 0.28))
    chest_y0 = int(roi_h * 0.34)
    chest_y1 = int(roi_h * 0.62)

    prev_chest_mass = 0.0
    for i, gray in enumerate(frames_gray):
        crop = gray[y0:y1, x0:x1]
        fg = (cv2.absdiff(crop, bg) > 22).astype(np.uint8)
        overhead = fg[:overhead_y, :]
        ov_ratio = float(np.sum(overhead)) / float(max(1, overhead.size))

        if ov_ratio > 0.025:
            third = max(1, roi_w // 3)
            left_m = float(np.mean(overhead[:, :third]))
            mid_m = float(np.mean(overhead[:, third : 2 * third]))
            right_m = float(np.mean(overhead[:, 2 * third :]))

            if (
                mid_m > 0.055
                and left_m > 0.022
                and right_m > 0.022
                and mid_m >= max(left_m, right_m) * 0.85
            ):
                out["cross_overhead"][i] = float(np.clip(mid_m / 0.15, 0.0, 1.0))
            elif left_m > 0.045 and right_m > 0.045 and mid_m < 0.75 * min(left_m, right_m):
                out["hands_up"][i] = float(np.clip(min(left_m, right_m) / 0.12, 0.0, 1.0))
            elif max(left_m, right_m) > 0.05 and min(left_m, right_m) < 0.015:
                out["one_hand_high"][i] = float(np.clip(max(left_m, right_m) / 0.14, 0.0, 1.0))

        chest = fg[chest_y0:chest_y1, roi_w // 4 : (3 * roi_w) // 4]
        chest_mass = float(np.mean(chest)) if chest.size > 0 else 0.0
        # Require visual chest motion alongside audio so audio-only claps stay in `audio_clap`
        visual_chest_impulse = chest_mass > max(0.04, prev_chest_mass + 0.015)
        if visual_chest_impulse and audio_clap[i] > 0.35:
            out["clap"][i] = float(np.clip(audio_clap[i] * 0.70 + min(0.30, chest_mass * 1.5), 0.0, 1.0))
        prev_chest_mass = chest_mass

    for k in ("cross_overhead", "hands_up", "one_hand_high"):
        out[k] = smooth_1d(out[k], 1).astype(np.float32)
    return out


def fuse_audio_clap(
    pose_gestures: dict[str, np.ndarray],
    audio_clap: np.ndarray,
    dt: float,
    pose_detected_ratio: float,
) -> None:
    """Reinforce visually-supported clap scores with synchronized audio claps in-place.

    Never promotes standalone audio impulses into the visual `clap` channel without visual
    support, so disabling `audio_clap` reliably excludes audio-only highlights.
    """
    _ = pose_detected_ratio
    n = audio_clap.size
    clap_win = max(1, int(round(0.18 / max(dt, 1e-3))))
    if not np.any(audio_clap > 0.2):
        return
    boosted = pose_gestures["clap"].copy()
    for i in range(n):
        if pose_gestures["clap"][i] <= 0.25:
            continue
        lo = max(0, i - clap_win)
        hi = min(n, i + clap_win + 1)
        local_aud = float(np.max(audio_clap[lo:hi]))
        if local_aud > 0.25:
            boosted[i] = min(1.0, pose_gestures["clap"][i] * 0.7 + local_aud * 0.55)
    pose_gestures["clap"] = boosted.astype(np.float32)
