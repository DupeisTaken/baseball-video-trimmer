from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from .media import extract_audio_mono, get_ffmpeg_exe, get_pose_model_path
from .models import AnalyzeOptions, ROIBox, TimelineSignals, VideoInfo

# MediaPipe Pose 33-landmark indices
LM_NOSE = 0
LM_L_SHOULDER = 11
LM_R_SHOULDER = 12
LM_L_ELBOW = 13
LM_R_ELBOW = 14
LM_L_WRIST = 15
LM_R_WRIST = 16
LM_L_HIP = 23
LM_R_HIP = 24

GESTURE_KEYS = (
    "cross_overhead",
    "clap",
    "hands_up",
    "one_hand_high",
    "audio_clap",
)


@dataclass
class _PoseFrame:
    cx: float
    cy: float
    torso_h: float
    shoulder_w: float
    mid_sh_x: float
    mid_sh_y: float
    mid_hp_y: float
    nose_y: float
    l_sh: tuple[float, float]
    r_sh: tuple[float, float]
    l_el: tuple[float, float]
    r_el: tuple[float, float]
    l_wr: tuple[float, float]
    r_wr: tuple[float, float]
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    confidence: float


@dataclass
class _PersonTrack:
    track_id: int
    last_frame: int
    last_cx: float
    last_cy: float
    last_torso: float
    frames: dict[int, _PoseFrame] = field(default_factory=dict)
    total_scale: float = 0.0
    total_whip: float = 0.0


def _compute_scaled_dims(disp_w: int, disp_h: int, max_width: int) -> tuple[int, int]:
    w = max(2, disp_w or 640)
    h = max(2, disp_h or 360)
    if w > max_width:
        scale = max_width / float(w)
        w = max_width
        h = max(2, int(round(h * scale)))
    # FFmpeg force_divisible_by=2 equivalent
    w = max(2, (w // 2) * 2)
    h = max(2, (h // 2) * 2)
    return w, h


def _iter_analysis_frames(
    video: VideoInfo,
    analysis_fps: float,
    max_width: int,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_s, rgb_frame) downscaled and auto-rotated via FFmpeg."""
    an_w, an_h = _compute_scaled_dims(video.display_width, video.display_height, max_width)
    frame_bytes = an_w * an_h * 3
    ffmpeg = get_ffmpeg_exe()

    # Use CUDA hardware decode + GPU scale for upright high-res high-FPS footage (e.g. 4K 120fps HEVC)
    # with automatic fallback to standard CPU pipeline if unsupported on a specific stream.
    attempts: list[list[str]] = []
    if video.rotation == 0 and (video.display_width >= 1920 or video.is_high_fps):
        attempts.append(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-hwaccel",
                "cuda",
                "-hwaccel_output_format",
                "cuda",
                "-i",
                video.path,
                "-vf",
                f"fps={analysis_fps:.4f},scale_cuda={an_w}:{an_h}:format=nv12,hwdownload,format=nv12",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )

    attempts.append(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            video.path,
            "-vf",
            f"fps={analysis_fps:.4f},scale={an_w}:{an_h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )

    yielded = 0
    for cmd in attempts:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=frame_bytes * 2,
        )
        try:
            assert proc.stdout is not None
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((an_h, an_w, 3)).copy()
                t = yielded / analysis_fps
                if video.duration > 0:
                    t = min(t, video.duration)
                yield yielded, t, frame
                yielded += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if yielded > 0:
            return

    # Fallback to OpenCV VideoCapture if FFmpeg pipe yielded no frames
    cap = cv2.VideoCapture(video.path)
    if not cap.isOpened():
        return
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or video.fps or 30.0
        stride = max(1, int(round(src_fps / analysis_fps)))
        raw_idx = 0
        out_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % stride == 0:
                rgb = cv2.cvtColor(cv2.resize(bgr, (an_w, an_h)), cv2.COLOR_BGR2RGB)
                t = raw_idx / max(src_fps, 1.0)
                yield out_idx, t, rgb
                out_idx += 1
            raw_idx += 1
    finally:
        cap.release()


def _smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or arr.size < 3:
        return arr.copy()
    win = 2 * radius + 1
    kernel = np.hanning(win + 2)[1:-1]
    s = float(np.sum(kernel))
    if s <= 0:
        return arr.copy()
    kernel = kernel / s
    return np.convolve(np.pad(arr, radius, mode="edge"), kernel, mode="valid")


def _running_baseline(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast local low-percentile baseline to separate impulsive bursts from steady motion."""
    n = arr.size
    if n == 0 or radius <= 1:
        return np.zeros_like(arr)
    out = np.empty_like(arr)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        out[i] = float(np.percentile(arr[lo:hi], 30))
    return out


def _compute_audio_signals(
    video: VideoInfo,
    times: np.ndarray,
    use_audio: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (audio_throw_score, audio_clap_score) aligned to analysis frame times."""
    n = times.size
    zeros = np.zeros(n, dtype=np.float32)
    if not use_audio or not video.has_audio or n == 0:
        return zeros, zeros.copy()

    samples, sr = extract_audio_mono(video.path, sample_rate=16000)
    if samples.size < sr // 10:
        return zeros, zeros.copy()

    # High-pass pre-emphasis emphasizes sharp glove pops & hand claps over low rumble/wind
    hp = np.empty_like(samples)
    hp[0] = 0.0
    hp[1:] = samples[1:] - 0.93 * samples[:-1]

    hop = max(64, int(sr * 0.01))  # 10ms resolution
    win = max(128, int(sr * 0.02))  # 20ms window
    n_hops = max(1, (samples.size - win) // hop + 1)

    rms_hp = np.zeros(n_hops, dtype=np.float32)
    rms_full = np.zeros(n_hops, dtype=np.float32)
    for k in range(n_hops):
        s0 = k * hop
        seg_hp = hp[s0 : s0 + win]
        seg_full = samples[s0 : s0 + win]
        rms_hp[k] = float(np.sqrt(np.mean(seg_hp * seg_hp) + 1e-12))
        rms_full[k] = float(np.sqrt(np.mean(seg_full * seg_full) + 1e-12))

    hop_times = (np.arange(n_hops, dtype=np.float64) * hop + win * 0.5) / float(sr)

    # Local noise floor over +-1.0s
    floor_r = max(5, int(1.0 / 0.01))
    # Fast moving median approx via strided percentiles
    noise_floor = np.zeros(n_hops, dtype=np.float32)
    step = 10
    for k in range(0, n_hops, step):
        lo = max(0, k - floor_r)
        hi = min(n_hops, k + floor_r + 1)
        val = float(np.percentile(rms_hp[lo:hi], 40))
        noise_floor[k : min(n_hops, k + step)] = val
    noise_floor = np.maximum(noise_floor, 0.004)

    # Sharpness: positive onset jump + ratio above floor + high-freq dominance
    onset = np.maximum(0.0, rms_hp - np.concatenate(([rms_hp[0]], rms_hp[:-1])))
    ratio = rms_hp / noise_floor
    hf_dominance = np.clip(rms_hp / np.maximum(rms_full, 1e-5), 0.0, 1.5)

    # Sharp clap / glove-pop impulse score at 10ms grid
    # Reject sustained noise by requiring sharp decay within ~150ms
    decay_win = 15  # 150ms
    glove_impulse = np.zeros(n_hops, dtype=np.float32)
    clap_impulse = np.zeros(n_hops, dtype=np.float32)
    for k in range(n_hops):
        if ratio[k] < 2.2 or rms_hp[k] < 0.015:
            continue
        after_lo = min(n_hops - 1, k + 4)
        after_hi = min(n_hops, k + decay_win)
        after_med = float(np.median(rms_hp[after_lo:after_hi])) if after_hi > after_lo else 0.0
        sharpness = rms_hp[k] / max(after_med, noise_floor[k])
        if sharpness >= 1.6:
            base = (
                min(1.0, (ratio[k] - 1.8) / 10.0)
                * min(1.0, (sharpness - 1.2) / 3.0)
                * min(1.0, (onset[k] / max(noise_floor[k], 0.004)) / 2.5 + 0.35)
            )
            glove_impulse[k] = base * min(1.0, 0.45 + 0.55 * hf_dominance[k])
            # Hand claps near camera have stronger high-frequency crispness & higher amplitude
            clap_impulse[k] = (
                base
                * float(rms_hp[k])
                * float(np.clip((hf_dominance[k] - 0.55) / 0.75, 0.0, 1.4))
            )

    # Resample onto video analysis frame times using local max around each frame
    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    half_bin = max(0.04, dt * 0.75)

    clap_frames = np.zeros(n, dtype=np.float32)
    throw_audio_frames = np.zeros(n, dtype=np.float32)

    for i, t in enumerate(times):
        # Sharp clap aligned tightly to timestamp
        lo_c = int(np.searchsorted(hop_times, t - half_bin, side="left"))
        hi_c = int(np.searchsorted(hop_times, t + half_bin, side="right"))
        if hi_c > lo_c:
            clap_frames[i] = float(np.max(clap_impulse[lo_c:hi_c]))

        # Glove pop typically occurs 0.15s..0.75s AFTER ball release; attribute gently back to release
        lo_t = int(np.searchsorted(hop_times, t + 0.05, side="left"))
        hi_t = int(np.searchsorted(hop_times, t + 0.65, side="right"))
        if hi_t > lo_t:
            throw_audio_frames[i] = float(np.max(glove_impulse[lo_t:hi_t]))

    # Normalize clap preserving amplitude separation (near-camera crisp clap vs softer distant mitt pop)
    clap_max = float(np.max(clap_frames))
    if clap_max > 0.04:
        clap_frames = np.clip(clap_frames / max(0.18, clap_max), 0.0, 1.0)
        # Boost double-clap pairs within 0.45s slightly
        dbl_r = max(2, int(round(0.45 / max(dt, 1e-3))))
        boosted = clap_frames.copy()
        for i in range(n):
            if clap_frames[i] >= 0.40:
                lo_d = max(0, i - dbl_r)
                hi_d = min(n, i + dbl_r + 1)
                # Another distinct peak at least 2 frames away
                others = [
                    clap_frames[j]
                    for j in range(lo_d, hi_d)
                    if abs(j - i) >= 2 and clap_frames[j] >= 0.40
                ]
                if others:
                    boosted[i] = min(1.0, clap_frames[i] * 1.25)
        clap_frames = boosted
    else:
        clap_frames[:] = 0.0

    throw_max = float(np.max(throw_audio_frames))
    if throw_max > 0.15:
        throw_audio_frames = np.clip(throw_audio_frames / max(0.45, throw_max), 0.0, 1.0)
        throw_audio_frames = _smooth_1d(throw_audio_frames, max(1, int(round(0.10 / max(dt, 1e-3)))))
    else:
        throw_audio_frames[:] = 0.0

    return throw_audio_frames.astype(np.float32), clap_frames.astype(np.float32)


def _extract_pose_frame(
    landmarks: list,
    crop_x: float,
    crop_y: float,
    crop_w: float,
    crop_h: float,
) -> Optional[_PoseFrame]:
    """Convert MediaPipe 33-landmark list to normalized full-frame _PoseFrame."""
    if len(landmarks) <= LM_R_HIP:
        return None

    def pt(idx: int) -> tuple[float, float, float]:
        lm = landmarks[idx]
        x = crop_x + float(lm.x) * crop_w
        y = crop_y + float(lm.y) * crop_h
        vis = float(getattr(lm, "visibility", getattr(lm, "presence", 1.0)) or 0.0)
        return x, y, vis

    nose = pt(LM_NOSE)
    l_sh = pt(LM_L_SHOULDER)
    r_sh = pt(LM_R_SHOULDER)
    l_el = pt(LM_L_ELBOW)
    r_el = pt(LM_R_ELBOW)
    l_wr = pt(LM_L_WRIST)
    r_wr = pt(LM_R_WRIST)
    l_hp = pt(LM_L_HIP)
    r_hp = pt(LM_R_HIP)

    key_vis = [l_sh[2], r_sh[2], l_wr[2], r_wr[2]]
    conf = float(np.mean(key_vis))
    if conf < 0.25:
        return None

    mid_sh_x = 0.5 * (l_sh[0] + r_sh[0])
    mid_sh_y = 0.5 * (l_sh[1] + r_sh[1])
    mid_hp_x = 0.5 * (l_hp[0] + r_hp[0])
    mid_hp_y = 0.5 * (l_hp[1] + r_hp[1])

    torso_h = max(0.05, math.hypot(mid_sh_x - mid_hp_x, mid_sh_y - mid_hp_y))
    shoulder_w = max(0.035, math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))

    xs = [p[0] for p in (nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hp, r_hp)]
    ys = [p[1] for p in (nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hp, r_hp)]

    return _PoseFrame(
        cx=0.5 * (mid_sh_x + mid_hp_x),
        cy=0.5 * (mid_sh_y + mid_hp_y),
        torso_h=torso_h,
        shoulder_w=shoulder_w,
        mid_sh_x=mid_sh_x,
        mid_sh_y=mid_sh_y,
        mid_hp_y=mid_hp_y,
        nose_y=nose[1],
        l_sh=(l_sh[0], l_sh[1]),
        r_sh=(r_sh[0], r_sh[1]),
        l_el=(l_el[0], l_el[1]),
        r_el=(r_el[0], r_el[1]),
        l_wr=(l_wr[0], l_wr[1]),
        r_wr=(r_wr[0], r_wr[1]),
        min_x=max(0.0, min(xs) - 0.35 * torso_h),
        min_y=max(0.0, min(ys) - 0.45 * torso_h),
        max_x=min(1.0, max(xs) + 0.35 * torso_h),
        max_y=min(1.0, max(ys) + 0.85 * torso_h),
        confidence=conf,
    )


def _score_pose_kinematics(
    track_frames: dict[int, _PoseFrame],
    times: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute throwing kinematics score and 4 pose-based post-throw gesture scores."""
    n = times.size
    pose_raw = np.zeros(n, dtype=np.float32)
    gestures: dict[str, np.ndarray] = {
        "cross_overhead": np.zeros(n, dtype=np.float32),
        "clap": np.zeros(n, dtype=np.float32),
        "hands_up": np.zeros(n, dtype=np.float32),
        "one_hand_high": np.zeros(n, dtype=np.float32),
    }

    if not track_frames or n < 2:
        return pose_raw, gestures

    # Reference standing torso height prevents foreshortened bend-overs (picking up a ball)
    # from artificially dividing wrist velocity by a tiny torso_h.
    ref_torso = max(
        0.07,
        float(np.median([f.torso_h for f in track_frames.values()])),
    )

    prev_idx: Optional[int] = None
    prev_pf: Optional[_PoseFrame] = None
    prev_wr_dist: Optional[float] = None
    prev_sh_span: Optional[float] = None

    for i in range(n):
        pf = track_frames.get(i)
        if pf is None:
            continue

        scale = max(pf.torso_h, ref_torso * 0.72, 0.06)
        sh_w = max(pf.shoulder_w, 0.04)
        is_lens_walkby = pf.torso_h > ref_torso * 1.75

        # --- Throwing kinematics (arm whip velocity + elevation + shoulder rotation) ---
        if (
            not is_lens_walkby
            and prev_pf is not None
            and prev_idx is not None
            and (i - prev_idx) <= 3
            and prev_pf.torso_h <= ref_torso * 1.75
        ):
            dt = max(1e-3, float(times[i] - times[prev_idx]))
            # Subtract torso translation so running/stepping alone doesn't trigger arm whip
            dcx = pf.cx - prev_pf.cx
            dcy = pf.cy - prev_pf.cy

            # Reject landmark teleports / re-acquisition jumps
            if math.hypot(dcx, dcy) <= 0.16:
                v_lw = math.hypot(
                    (pf.l_wr[0] - prev_pf.l_wr[0]) - dcx,
                    (pf.l_wr[1] - prev_pf.l_wr[1]) - dcy,
                ) / (scale * dt)
                v_rw = math.hypot(
                    (pf.r_wr[0] - prev_pf.r_wr[0]) - dcx,
                    (pf.r_wr[1] - prev_pf.r_wr[1]) - dcy,
                ) / (scale * dt)
                v_le = math.hypot(
                    (pf.l_el[0] - prev_pf.l_el[0]) - dcx,
                    (pf.l_el[1] - prev_pf.l_el[1]) - dcy,
                ) / (scale * dt)
                v_re = math.hypot(
                    (pf.r_el[0] - prev_pf.r_el[0]) - dcx,
                    (pf.r_el[1] - prev_pf.r_el[1]) - dcy,
                ) / (scale * dt)

                # Cap extreme single-frame landmark glitches
                v_lw = min(v_lw, 20.0)
                v_rw = min(v_rw, 20.0)
                v_le = min(v_le, 14.0)
                v_re = min(v_re, 14.0)

                # Dominant whipping arm speed + elevation factor (release happens around/above shoulder)
                if v_rw >= v_lw:
                    dom_wr_v = v_rw
                    dom_el_v = v_re
                    dom_wr_pt = pf.r_wr
                    dom_elev = (pf.mid_sh_y - pf.r_wr[1]) / scale
                else:
                    dom_wr_v = v_lw
                    dom_el_v = v_le
                    dom_wr_pt = pf.l_wr
                    dom_elev = (pf.mid_sh_y - pf.l_wr[1]) / scale

                # Reject edge-clipped wrist noise (walking in/out of far left/right border)
                near_border = (dom_wr_pt[0] < 0.025) or (dom_wr_pt[0] > 0.975) or (pf.cx < 0.04) or (pf.cx > 0.96)
                # Reject bent-over ball pickups (shoulders dropped near/below hip level + low hands)
                upright_ratio = (pf.mid_hp_y - pf.mid_sh_y) / ref_torso
                is_bent_pickup = (upright_ratio < 0.48) and (dom_elev < -0.15)

                if not near_border and not is_bent_pickup:
                    # Strong elevation shaping: arms near/above shoulder get full credit;
                    # low waist/knee swings (walking, glove tap, picking up ball) heavily damped.
                    elev_factor = float(np.clip((dom_elev + 0.35) / 0.55, 0.12, 1.30))

                    sh_span = pf.r_sh[0] - pf.l_sh[0]
                    rot_v = (
                        abs(sh_span - prev_sh_span) / (scale * dt)
                        if prev_sh_span is not None
                        else 0.0
                    )
                    rot_v = min(rot_v, 10.0)

                    # High-speed whip energy (suppress low walking speeds < 1.3 torso/s)
                    whip_base = max(0.0, dom_wr_v - 1.3) * 0.72 + max(0.0, dom_el_v - 0.9) * 0.28

                    # Suppress symmetric bilateral arm raising/lowering (overhead X or hands_up gestures)
                    vy_l = ((pf.l_wr[1] - prev_pf.l_wr[1]) - dcy) / (scale * dt)
                    vy_r = ((pf.r_wr[1] - prev_pf.r_wr[1]) - dcy) / (scale * dt)
                    bilateral_sym = (
                        (vy_l * vy_r > 0)
                        and min(v_lw, v_rw) > 0.62 * max(v_lw, v_rw, 1e-4)
                    )
                    sym_damp = 0.25 if bilateral_sym else 1.0
                    pose_raw[i] = float((whip_base * elev_factor + 0.10 * rot_v) * sym_damp)

        # --- Post-throw gesture scoring ---
        # Elevation above shoulder line in torso units (positive = higher than shoulders)
        lw_above_sh = (pf.mid_sh_y - pf.l_wr[1]) / scale
        rw_above_sh = (pf.mid_sh_y - pf.r_wr[1]) / scale
        le_above_sh = (pf.mid_sh_y - pf.l_el[1]) / scale
        re_above_sh = (pf.mid_sh_y - pf.r_el[1]) / scale

        # Elevation above nose/head
        lw_above_head = (pf.nose_y - pf.l_wr[1]) / scale
        rw_above_head = (pf.nose_y - pf.r_wr[1]) / scale

        wr_dist = math.hypot(pf.l_wr[0] - pf.r_wr[0], pf.l_wr[1] - pf.r_wr[1])
        wr_dx = abs(pf.l_wr[0] - pf.r_wr[0])
        el_dx = abs(pf.l_el[0] - pf.r_el[0])

        # Check horizontal crossing relative to shoulder ordering
        sh_sign = pf.l_sh[0] - pf.r_sh[0]
        wr_sign = pf.l_wr[0] - pf.r_wr[0]
        is_crossed = (abs(sh_sign) > 0.02 * scale) and ((sh_sign * wr_sign) < 0)

        # 1. cross_overhead: both wrists overhead AND crossed or forming overhead diamond/X
        # (wrists tightly converged or elbows clearly wider than wrists)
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

        # 2. hands_up: both wrists clearly above head/shoulders AND held wide/apart (not crossed/X)
        if both_overhead > 0.30 and not is_crossed:
            elbows_wider = el_dx > max(wr_dx * 1.18, sh_w * 0.75)
            if not elbows_wider and wr_dx >= sh_w * 0.55:
                elev_s = float(np.clip((both_overhead - 0.30) / 0.45, 0.0, 1.0))
                head_s = float(np.clip((min(lw_above_head, rw_above_head) + 0.15) / 0.45, 0.3, 1.0))
                apart_s = float(np.clip((wr_dx / sh_w - 0.50) / 0.50, 0.0, 1.0))
                gestures["hands_up"][i] = float(
                    np.clip(elev_s * head_s * apart_s, 0.0, 1.0)
                )

        # 3. one_hand_high: exactly one hand raised high above head, other low near/below shoulder
        hi_above_sh = max(lw_above_sh, rw_above_sh)
        lo_above_sh = min(lw_above_sh, rw_above_sh)
        if hi_above_sh > 0.38 and lo_above_sh < 0.08:
            hi_s = float(np.clip((hi_above_sh - 0.38) / 0.45, 0.0, 1.0))
            lo_s = float(np.clip((0.10 - lo_above_sh) / 0.35, 0.0, 1.0))
            gestures["one_hand_high"][i] = float(np.clip(hi_s * lo_s, 0.0, 1.0))

        # 4. clap: wrists converge tightly in front of chest/torso with closing motion
        in_chest_zone = (-0.85 < lw_above_sh < 0.30) and (-0.85 < rw_above_sh < 0.30)
        if in_chest_zone and wr_dist < sh_w * 0.72:
            prox_s = float(np.clip(1.0 - (wr_dist / (sh_w * 0.72)), 0.0, 1.0))
            close_vel = 0.0
            if prev_wr_dist is not None and prev_idx is not None and (i - prev_idx) <= 3:
                dt = max(1e-3, float(times[i] - times[prev_idx]))
                close_vel = max(0.0, (prev_wr_dist - wr_dist) / (sh_w * dt))
            vel_bonus = float(np.clip(close_vel / 3.5, 0.0, 1.0))
            # Visual clap reaches ~0.72 on crisp convergence, boosted higher with audio impulse
            gestures["clap"][i] = float(
                np.clip(prox_s * (0.55 + 0.45 * vel_bonus), 0.0, 0.92)
            )

        prev_idx = i
        prev_pf = pf
        prev_wr_dist = wr_dist
        prev_sh_span = pf.r_sh[0] - pf.l_sh[0]

    # Calibrated normalization for pose_raw using robust 99th percentile
    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    pose_smooth = _smooth_1d(pose_raw, max(1, int(round(0.07 / max(dt, 1e-3)))))
    p99 = float(np.percentile(pose_smooth, 99.0)) if n > 0 else 0.0
    ref_scale = max(4.2, p99)
    pose_norm = np.clip(pose_smooth / ref_scale, 0.0, 1.0).astype(np.float32)

    # Light temporal smoothing on sustained visual gestures (keep clap snappy)
    for k in ("cross_overhead", "hands_up", "one_hand_high"):
        gestures[k] = _smooth_1d(gestures[k], 1).astype(np.float32)

    return pose_norm, gestures


def _detect_visual_silhouette_gestures(
    frames_gray: list[np.ndarray],
    roi_px: tuple[int, int, int, int],
    audio_clap: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fallback visual gesture detector when pose landmarks are unavailable (e.g., offline or synthetic figures)."""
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

    # Estimate static background inside ROI using temporal median of sampled frames
    sample_idxs = np.linspace(0, n - 1, min(n, 25), dtype=int)
    stack = np.stack([frames_gray[idx][y0:y1, x0:x1] for idx in sample_idxs], axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)

    # Divide ROI vertically: top ~28% is overhead zone above head
    overhead_y = max(4, int(roi_h * 0.28))
    chest_y0 = int(roi_h * 0.34)
    chest_y1 = int(roi_h * 0.62)

    prev_chest_mass = 0.0
    for i, gray in enumerate(frames_gray):
        crop = gray[y0:y1, x0:x1]
        fg = (cv2.absdiff(crop, bg) > 22).astype(np.uint8)
        overhead = fg[:overhead_y, :]
        ov_pixels = int(np.sum(overhead))
        ov_ratio = ov_pixels / float(max(1, overhead.size))

        if ov_ratio > 0.025:
            # Analyze horizontal distribution in overhead band:
            # center-concentrated mass => cross_overhead (X)
            # left+right separated mass => hands_up
            # single-side mass => one_hand_high
            third = max(1, roi_w // 3)
            left_m = float(np.mean(overhead[:, :third]))
            mid_m = float(np.mean(overhead[:, third : 2 * third]))
            right_m = float(np.mean(overhead[:, 2 * third :]))

            # Cross overhead (X): strong centered wrist-cross AND both left/right upper-arm wings present
            if mid_m > 0.055 and left_m > 0.022 and right_m > 0.022 and mid_m >= max(left_m, right_m) * 0.85:
                out["cross_overhead"][i] = float(np.clip(mid_m / 0.15, 0.0, 1.0))
            elif left_m > 0.045 and right_m > 0.045 and mid_m < 0.75 * min(left_m, right_m):
                out["hands_up"][i] = float(np.clip(min(left_m, right_m) / 0.12, 0.0, 1.0))
            elif max(left_m, right_m) > 0.05 and min(left_m, right_m) < 0.015:
                out["one_hand_high"][i] = float(np.clip(max(left_m, right_m) / 0.14, 0.0, 1.0))

        # Clap: sudden chest-center foreground convergence + audio clap cue
        chest = fg[chest_y0:chest_y1, roi_w // 4 : (3 * roi_w) // 4]
        chest_mass = float(np.mean(chest)) if chest.size > 0 else 0.0
        if audio_clap[i] > 0.35:
            out["clap"][i] = float(np.clip(audio_clap[i] * 0.95 + 0.15 * (chest_mass > prev_chest_mass), 0.0, 1.0))
        prev_chest_mass = chest_mass

    for k in ("cross_overhead", "hands_up", "one_hand_high"):
        out[k] = _smooth_1d(out[k], 1).astype(np.float32)
    return out


def analyze_video(
    video: VideoInfo,
    options: AnalyzeOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> TimelineSignals:
    """Run downscaled pose + localized motion + audio analysis and return cached TimelineSignals."""
    t_start = time.perf_counter()

    if progress_cb:
        progress_cb(0.02, "Preparing video and pose tracker...")

    an_w, an_h = _compute_scaled_dims(video.display_width, video.display_height, options.max_width)
    est_frames = max(1, int(math.ceil(max(video.duration, 0.5) * options.analysis_fps)))

    # Determine explicit crop ROI if user provided one or requested roi mode
    explicit_roi: Optional[ROIBox] = options.roi.clamped() if options.roi is not None else None
    if options.tracking_mode == "roi" and explicit_roi is None:
        explicit_roi = ROIBox(x=0.15, y=0.08, w=0.70, h=0.88)

    use_pose = options.detection_backend in ("hybrid", "pose_only")
    landmarker = None
    pose_available = False
    pose_using_gpu = False
    mp = None
    pose_model_path = get_pose_model_path(auto_download=True) if use_pose else None

    def _create_landmarker(use_gpu_delegate: bool):
        import mediapipe as mp_mod
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        num_poses = 1 if explicit_roi is not None else 3
        base_kwargs: dict = {"model_asset_path": str(pose_model_path)}
        if hasattr(mp_python.BaseOptions, "Delegate"):
            base_kwargs["delegate"] = (
                mp_python.BaseOptions.Delegate.GPU
                if use_gpu_delegate
                else mp_python.BaseOptions.Delegate.CPU
            )
        mp_opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(**base_kwargs),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        return mp_mod, vision.PoseLandmarker.create_from_options(mp_opts)

    if use_pose and pose_model_path is not None:
        for try_gpu in (True, False):
            try:
                mp, landmarker = _create_landmarker(try_gpu)
                pose_available = True
                pose_using_gpu = try_gpu
                break
            except Exception:
                landmarker = None
                pose_available = False

    # Prepare spatial motion grid (3x2 grid) for auto primary-thrower localization when pose isn't locked
    grid_cols, grid_rows = 3, 2
    grid_energy_history: list[np.ndarray] = []

    # Compact grayscale thumbnail size (<= 160px wide) caps RAM even on 30-60 minute sessions
    thumb_w, thumb_h = _compute_scaled_dims(an_w, an_h, 160)

    times_list: list[float] = []
    frames_gray_thumb: list[np.ndarray] = []
    roi_motion_raw: list[float] = []
    tracks: list[_PersonTrack] = []
    next_track_id = 1
    frames_with_any_pose = 0

    prev_gray_blur: Optional[np.ndarray] = None
    last_ts_ms = -1

    # Compute pixel crop for ROI mode (with small 8% margin for PoseLandmarker so extended arms aren't clipped)
    if explicit_roi is not None:
        rx0 = int(round(explicit_roi.x * an_w))
        ry0 = int(round(explicit_roi.y * an_h))
        rx1 = max(rx0 + 4, int(round((explicit_roi.x + explicit_roi.w) * an_w)))
        ry1 = max(ry0 + 4, int(round((explicit_roi.y + explicit_roi.h) * an_h)))
        rx0, ry0 = max(0, rx0), max(0, ry0)
        rx1, ry1 = min(an_w, rx1), min(an_h, ry1)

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
        for idx, t_s, rgb in _iter_analysis_frames(video, options.analysis_fps, options.max_width):
            times_list.append(round(t_s, 4))

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
            frames_gray_thumb.append(cv2.resize(gray, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA))

            # Frame-diff motion energy
            if prev_gray_blur is not None:
                diff = cv2.absdiff(gray_blur, prev_gray_blur)
                # Suppress minor sensor/compression noise (< 14 gray levels)
                diff_clean = np.where(diff > 14, diff.astype(np.float32) - 14.0, 0.0)

                roi_slice = diff_clean[ry0:ry1, rx0:rx1]
                # Impulsive top-quartile motion inside ROI captures fast arm whip even when thrower is small
                if roi_slice.size > 0:
                    mean_e = float(np.mean(roi_slice))
                    hi_e = float(np.mean(roi_slice[roi_slice > 25.0])) if np.any(roi_slice > 25.0) else 0.0
                    hi_frac = float(np.mean(roi_slice > 25.0))
                    roi_motion_raw.append(mean_e * 0.6 + hi_e * hi_frac * 2.2)
                else:
                    roi_motion_raw.append(0.0)

                # Grid motion for auto-isolation when no explicit ROI
                cell_e = np.zeros((grid_rows, grid_cols), dtype=np.float32)
                ch = max(1, an_h // grid_rows)
                cw = max(1, an_w // grid_cols)
                for r in range(grid_rows):
                    for c in range(grid_cols):
                        cell = diff_clean[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
                        cell_e[r, c] = float(np.mean(cell)) if cell.size > 0 else 0.0
                grid_energy_history.append(cell_e)
            else:
                roi_motion_raw.append(0.0)
                grid_energy_history.append(np.zeros((grid_rows, grid_cols), dtype=np.float32))

            prev_gray_blur = gray_blur

            # MediaPipe Pose detection
            if landmarker is not None and mp is not None:
                crop_rgb = np.ascontiguousarray(rgb[py0:py1, px0:px1])
                ts_ms = max(last_ts_ms + 1, int(round(t_s * 1000.0)))
                last_ts_ms = ts_ms
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                try:
                    res = landmarker.detect_for_video(mp_img, ts_ms)
                except Exception:
                    if pose_using_gpu and pose_model_path is not None:
                        try:
                            landmarker.close()
                        except Exception:
                            pass
                        try:
                            mp, landmarker = _create_landmarker(False)
                            pose_using_gpu = False
                            res = landmarker.detect_for_video(mp_img, ts_ms)
                        except Exception:
                            landmarker = None
                            pose_available = False
                            res = None
                    else:
                        res = None

                if res is not None and res.pose_landmarks:
                    crop_x = px0 / float(an_w)
                    crop_y = py0 / float(an_h)
                    crop_w = (px1 - px0) / float(an_w)
                    crop_h = (py1 - py0) / float(an_h)

                    frame_poses: list[_PoseFrame] = []
                    for lm_list in res.pose_landmarks:
                        pf = _extract_pose_frame(lm_list, crop_x, crop_y, crop_w, crop_h)
                        if pf is not None:
                            frame_poses.append(pf)

                    if frame_poses:
                        frames_with_any_pose += 1
                        # Associate poses to tracks by nearest torso center
                        # Allow re-linking to same spatial mound/throwing spot even after a longer dropout
                        used_tracks: set[int] = set()
                        for pf in frame_poses:
                            best_tr: Optional[_PersonTrack] = None
                            best_dist = 0.22
                            for tr in tracks:
                                if tr.track_id in used_tracks:
                                    continue
                                max_gap = int(options.analysis_fps * 12.0) if options.tracking_mode != "full_frame" else int(options.analysis_fps * 2.5)
                                if idx - tr.last_frame > max_gap:
                                    continue
                                d = math.hypot(pf.cx - tr.last_cx, pf.cy - tr.last_cy)
                                if d < best_dist:
                                    best_dist = d
                                    best_tr = tr

                            if best_tr is None:
                                best_tr = _PersonTrack(
                                    track_id=next_track_id,
                                    last_frame=idx,
                                    last_cx=pf.cx,
                                    last_cy=pf.cy,
                                    last_torso=pf.torso_h,
                                )
                                next_track_id += 1
                                tracks.append(best_tr)

                            # Estimate instant wrist movement for primary-thrower selection
                            prev_f = best_tr.frames.get(best_tr.last_frame)
                            if prev_f is not None and idx > best_tr.last_frame:
                                dt_f = max(1e-3, (idx - best_tr.last_frame) / options.analysis_fps)
                                v_w = max(
                                    math.hypot(pf.l_wr[0] - prev_f.l_wr[0], pf.l_wr[1] - prev_f.l_wr[1]),
                                    math.hypot(pf.r_wr[0] - prev_f.r_wr[0], pf.r_wr[1] - prev_f.r_wr[1]),
                                ) / (max(pf.torso_h, 0.06) * dt_f)
                                best_tr.total_whip += min(v_w, 15.0)

                            best_tr.last_frame = idx
                            best_tr.last_cx = pf.cx
                            best_tr.last_cy = pf.cy
                            best_tr.last_torso = pf.torso_h
                            best_tr.total_scale += pf.torso_h
                            best_tr.frames[idx] = pf
                            used_tracks.add(best_tr.track_id)

            if progress_cb and (idx % 12 == 0):
                frac = min(0.82, 0.05 + 0.77 * (idx / float(est_frames)))
                progress_cb(frac, f"Analyzing frame {idx + 1} (~{t_s:.1f}s)...")
    finally:
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass

    n = len(times_list)
    if n == 0:
        return TimelineSignals(
            times=[],
            throw_score=[],
            pose_score=[],
            motion_score=[],
            audio_score=[],
            gesture_scores={k: [] for k in GESTURE_KEYS},
            pose_detected_ratio=0.0,
            effective_backend=options.detection_backend,
            effective_roi=explicit_roi,
            analysis_fps=options.analysis_fps,
            processing_seconds=round(time.perf_counter() - t_start, 3),
        )

    times = np.asarray(times_list, dtype=np.float64)
    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / options.analysis_fps

    # Select primary thrower track
    selected_track: Optional[_PersonTrack] = None
    if tracks:
        if explicit_roi is not None:
            # Prefer track whose average center falls inside explicit_roi
            def roi_track_key(tr: _PersonTrack) -> float:
                cxs = [f.cx for f in tr.frames.values()]
                cys = [f.cy for f in tr.frames.values()]
                mcx, mcy = float(np.mean(cxs)), float(np.mean(cys))
                inside = (
                    explicit_roi.x <= mcx <= explicit_roi.x + explicit_roi.w
                    and explicit_roi.y <= mcy <= explicit_roi.y + explicit_roi.h
                )
                return (1000.0 if inside else 0.0) + len(tr.frames) * 0.5 + tr.total_whip * 0.2 + tr.total_scale * 5.0

            selected_track = max(tracks, key=roi_track_key)
        elif options.tracking_mode == "full_frame":
            # Full-frame mode: merge highest-prominence/whip pose per frame to follow a running thrower
            merged_frames: dict[int, _PoseFrame] = {}
            ranked = sorted(
                tracks,
                key=lambda tr: tr.total_whip * 0.6 + tr.total_scale * 8.0 + len(tr.frames) * 0.4,
                reverse=True,
            )
            for tr in reversed(ranked):
                merged_frames.update(tr.frames)
            selected_track = _PersonTrack(
                track_id=0,
                last_frame=n - 1,
                last_cx=0.5,
                last_cy=0.5,
                last_torso=0.2,
                frames=merged_frames,
            )
        else:
            # Auto mode: pick the primary thrower track weighted strongly by presence so a
            # 2-frame camera walk-by can never outrank the real thrower on the mound.
            def auto_track_key(tr: _PersonTrack) -> float:
                presence = len(tr.frames) / float(max(1, n))
                avg_scale = min(0.38, tr.total_scale / float(max(1, len(tr.frames))))
                whip_rate = min(8.0, tr.total_whip / float(max(1, len(tr.frames))))
                return presence * (1.0 + avg_scale * 3.2 + whip_rate * 0.35)

            selected_track = max(tracks, key=auto_track_key)

    pose_detected_ratio = (
        len(selected_track.frames) / float(n)
        if selected_track is not None
        else frames_with_any_pose / float(n)
    )

    # Determine effective ROI (for localized motion & UI overlay)
    effective_roi = explicit_roi
    if effective_roi is None and selected_track is not None and len(selected_track.frames) >= max(3, int(n * 0.15)):
        xs0 = [f.min_x for f in selected_track.frames.values()]
        ys0 = [f.min_y for f in selected_track.frames.values()]
        xs1 = [f.max_x for f in selected_track.frames.values()]
        ys1 = [f.max_y for f in selected_track.frames.values()]
        x0_n = float(np.percentile(xs0, 10))
        y0_n = float(np.percentile(ys0, 10))
        x1_n = float(np.percentile(xs1, 90))
        y1_n = float(np.percentile(ys1, 90))
        effective_roi = ROIBox(
            x=max(0.0, x0_n),
            y=max(0.0, y0_n),
            w=max(0.12, min(1.0 - max(0.0, x0_n), x1_n - max(0.0, x0_n))),
            h=max(0.18, min(1.0 - max(0.0, y0_n), y1_n - max(0.0, y0_n))),
        ).clamped()

    def _roi_to_thumb_px(roi_box: Optional[ROIBox]) -> tuple[int, int, int, int]:
        if roi_box is None:
            return 0, 0, thumb_w, thumb_h
        tx0 = max(0, min(thumb_w - 4, int(round(roi_box.x * thumb_w))))
        ty0 = max(0, min(thumb_h - 4, int(round(roi_box.y * thumb_h))))
        tx1 = max(tx0 + 4, min(thumb_w, int(round((roi_box.x + roi_box.w) * thumb_w))))
        ty1 = max(ty0 + 4, min(thumb_h, int(round((roi_box.y + roi_box.h) * thumb_h))))
        return tx0, ty0, tx1, ty1

    # Recompute localized motion strictly inside effective_roi if auto-isolated a primary thrower
    if explicit_roi is None and effective_roi is not None and options.tracking_mode == "auto":
        erx0, ery0, erx1, ery1 = _roi_to_thumb_px(effective_roi)
        local_motion = np.zeros(n, dtype=np.float32)
        prev_c = cv2.GaussianBlur(frames_gray_thumb[0][ery0:ery1, erx0:erx1], (3, 3), 0)
        for i in range(1, n):
            cur_c = cv2.GaussianBlur(frames_gray_thumb[i][ery0:ery1, erx0:erx1], (3, 3), 0)
            diff = cv2.absdiff(cur_c, prev_c)
            dc = np.where(diff > 14, diff.astype(np.float32) - 14.0, 0.0)
            hi_frac = float(np.mean(dc > 25.0))
            # Suppress huge lens walk-bys (person filling >32% of ROI right in front of camera)
            if hi_frac > 0.32:
                local_motion[i] = 0.0
            else:
                mean_e = float(np.mean(dc))
                hi_e = float(np.mean(dc[dc > 25.0])) if hi_frac > 0.0 else 0.0
                local_motion[i] = mean_e * 0.6 + hi_e * hi_frac * 2.2
            prev_c = cur_c
        motion_raw = local_motion
        roi_thumb_px = (erx0, ery0, erx1, ery1)
    elif explicit_roi is None and options.tracking_mode == "auto" and grid_energy_history:
        # No pose detected in auto mode: pick spatial column with highest peak-to-median burstiness
        # (throws have sharp bursts; steady background traffic/walkers have lower burst ratio)
        grid_stack = np.stack(grid_energy_history, axis=0)  # (n, rows, cols)
        col_series = np.mean(grid_stack, axis=1)  # (n, cols)
        best_col = 0
        best_burst = -1.0
        for c in range(grid_cols):
            s = col_series[:, c]
            med = float(np.percentile(s, 45)) + 0.15
            p98 = float(np.percentile(s, 98))
            burst = (p98 - med) * (p98 / med)
            if burst > best_burst:
                best_burst = burst
                best_col = c
        motion_raw = col_series[:, best_col].astype(np.float32)
        cw = max(1, an_w // grid_cols)
        ex0 = best_col * cw
        ex1 = an_w if best_col == grid_cols - 1 else (best_col + 1) * cw
        effective_roi = ROIBox(
            x=round(ex0 / float(an_w), 3),
            y=0.05,
            w=round((ex1 - ex0) / float(an_w), 3),
            h=0.90,
        ).clamped()
        roi_thumb_px = _roi_to_thumb_px(effective_roi)
    else:
        motion_raw = np.asarray(roi_motion_raw, dtype=np.float32)
        roi_thumb_px = _roi_to_thumb_px(effective_roi)

    if progress_cb:
        progress_cb(0.86, "Analyzing audio impulses and post-throw gestures...")

    # Audio cues
    audio_throw_score, audio_clap_score = _compute_audio_signals(
        video=video,
        times=times,
        use_audio=options.use_audio,
    )

    # Motion burstiness normalization (subtract slow local baseline to reject steady background movement)
    # Also suppress motion spikes on frames where the tracked subject is walking right past the lens
    if selected_track is not None and len(selected_track.frames) >= 5:
        ref_t = float(np.median([f.torso_h for f in selected_track.frames.values()]))
        for idx_f, pf in selected_track.frames.items():
            if pf.torso_h > ref_t * 1.75:
                motion_raw[idx_f] = 0.0
    base_r = max(4, int(round(1.4 / max(dt, 1e-3))))
    motion_smooth = _smooth_1d(motion_raw, max(1, int(round(0.08 / max(dt, 1e-3)))))
    motion_baseline = _running_baseline(motion_smooth, base_r)
    motion_burst = np.maximum(0.0, motion_smooth - motion_baseline * 0.85)
    m_p99 = float(np.percentile(motion_burst, 99.0)) if n > 0 else 0.0
    motion_score = np.clip(motion_burst / max(1.8, m_p99), 0.0, 1.0).astype(np.float32)

    # Pose kinematics & pose gestures
    if selected_track is not None and pose_detected_ratio >= 0.08:
        pose_score, pose_gestures = _score_pose_kinematics(selected_track.frames, times)
    else:
        pose_score = np.zeros(n, dtype=np.float32)
        pose_gestures = {
            "cross_overhead": np.zeros(n, dtype=np.float32),
            "clap": np.zeros(n, dtype=np.float32),
            "hands_up": np.zeros(n, dtype=np.float32),
            "one_hand_high": np.zeros(n, dtype=np.float32),
        }

    # Fill visual silhouette fallback strictly on frames where pose landmarks are absent
    # (e.g., offline mode, distant thrower, or temporary head/arm occlusion during overhead X)
    missing_pose_frames = (
        {i for i in range(n) if selected_track is None or i not in selected_track.frames}
    )
    if missing_pose_frames:
        sil_gestures = _detect_visual_silhouette_gestures(frames_gray_thumb, roi_thumb_px, audio_clap_score)
        miss_mask = np.zeros(n, dtype=np.bool_)
        for i in missing_pose_frames:
            miss_mask[i] = True
        for k in ("cross_overhead", "clap", "hands_up", "one_hand_high"):
            pose_gestures[k] = np.where(
                miss_mask,
                np.maximum(pose_gestures[k], sil_gestures[k]),
                pose_gestures[k],
            )

    # Fuse audio clap cue into visual clap gesture (within +-0.18s)
    clap_win = max(1, int(round(0.18 / max(dt, 1e-3))))
    if np.any(audio_clap_score > 0.2):
        boosted_clap = pose_gestures["clap"].copy()
        for i in range(n):
            lo = max(0, i - clap_win)
            hi = min(n, i + clap_win + 1)
            local_aud = float(np.max(audio_clap_score[lo:hi]))
            if pose_gestures["clap"][i] > 0.25 and local_aud > 0.25:
                boosted_clap[i] = min(1.0, pose_gestures["clap"][i] * 0.7 + local_aud * 0.55)
            elif pose_detected_ratio < 0.25 and local_aud > 0.55:
                boosted_clap[i] = max(boosted_clap[i], local_aud * 0.85)
        pose_gestures["clap"] = boosted_clap.astype(np.float32)

    gesture_scores: dict[str, list[float]] = {
        "cross_overhead": [round(float(v), 4) for v in pose_gestures["cross_overhead"]],
        "clap": [round(float(v), 4) for v in pose_gestures["clap"]],
        "hands_up": [round(float(v), 4) for v in pose_gestures["hands_up"]],
        "one_hand_high": [round(float(v), 4) for v in pose_gestures["one_hand_high"]],
        "audio_clap": [round(float(v), 4) for v in audio_clap_score],
    }

    # Combine into final throw_score based on detection_backend
    has_usable_audio = bool(options.use_audio and video.has_audio and np.max(audio_throw_score) > 0.15)
    effective_backend = options.detection_backend

    if options.detection_backend == "pose_only":
        if pose_available and pose_detected_ratio >= 0.10:
            throw_score = pose_score.copy()
        else:
            effective_backend = "motion_fallback"
            throw_score = motion_score.copy()
    elif options.detection_backend == "motion_audio":
        if has_usable_audio:
            throw_score = np.clip(0.80 * motion_score + 0.20 * audio_throw_score, 0.0, 1.0)
        else:
            throw_score = motion_score.copy()
    else:
        # hybrid
        if pose_available and pose_detected_ratio >= 0.20:
            if has_usable_audio:
                combined = 0.56 * pose_score + 0.32 * motion_score + 0.12 * audio_throw_score
                mot_floor = 0.56 * motion_score + 0.16 * audio_throw_score
            else:
                combined = 0.64 * pose_score + 0.36 * motion_score
                mot_floor = 0.60 * motion_score
            synergy = np.sqrt(np.maximum(0.0, pose_score * motion_score)) * 0.22
            # Only apply the motion floor when pose landmarks dropped on this frame or pose is low;
            # prevents camera walk-bys / non-throwing body movement from overriding quiet pose arms.
            pose_missing_arr = np.zeros(n, dtype=np.bool_)
            for i in missing_pose_frames:
                pose_missing_arr[i] = True
            allow_floor = pose_missing_arr | (pose_score >= 0.25)
            hybrid_raw = np.where(allow_floor, np.maximum(combined + synergy, mot_floor), combined + synergy)
            throw_score = np.clip(hybrid_raw, 0.0, 1.0)
        elif pose_available and pose_detected_ratio >= 0.08:
            effective_backend = "hybrid (low pose)"
            w_a = 0.14 if has_usable_audio else 0.0
            throw_score = np.clip(
                0.35 * pose_score + (0.65 - w_a) * motion_score + w_a * audio_throw_score,
                0.0,
                1.0,
            )
        else:
            effective_backend = "motion_audio (pose fallback)"
            if has_usable_audio:
                throw_score = np.clip(0.82 * motion_score + 0.18 * audio_throw_score, 0.0, 1.0)
            else:
                throw_score = motion_score.copy()

    # Suppress phantom throw peaks caused by raising/lowering arms directly into/out of overhead marker gestures
    overhead_g = np.maximum(pose_gestures["cross_overhead"], pose_gestures["hands_up"])
    if np.any(overhead_g > 0.55):
        g_pad = max(2, int(round(0.45 / max(dt, 1e-3))))
        g_mask = np.zeros(n, dtype=np.float32)
        for i in range(n):
            if overhead_g[i] > 0.55:
                lo_g = max(0, i - g_pad)
                hi_g = min(n, i + g_pad + 1)
                g_mask[lo_g:hi_g] = np.maximum(g_mask[lo_g:hi_g], overhead_g[i])
        # Dampen throw_score where an overhead marker gesture is active or exiting
        throw_score = throw_score * (1.0 - 0.65 * g_mask)

    # Final light smoothing & rescale peak if strong throw detected
    throw_score = _smooth_1d(throw_score, max(1, int(round(0.06 / max(dt, 1e-3)))))
    max_ts = float(np.max(throw_score))
    if max_ts > 0.35:
        throw_score = np.clip(throw_score / max(0.85, max_ts), 0.0, 1.0)

    elapsed = round(time.perf_counter() - t_start, 3)
    if progress_cb:
        progress_cb(1.0, f"Analysis complete in {elapsed:.1f}s")

    return TimelineSignals(
        times=[round(float(t), 4) for t in times],
        throw_score=[round(float(v), 4) for v in throw_score],
        pose_score=[round(float(v), 4) for v in pose_score],
        motion_score=[round(float(v), 4) for v in motion_score],
        audio_score=[round(float(v), 4) for v in audio_throw_score],
        gesture_scores=gesture_scores,
        pose_detected_ratio=round(float(pose_detected_ratio), 4),
        effective_backend=effective_backend,
        effective_roi=effective_roi,
        analysis_fps=options.analysis_fps,
        processing_seconds=elapsed,
    )
