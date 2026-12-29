from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .audio import AudioSignals
from .frames import smooth_1d
from .pose import PoseFrame

FEATURE_NAMES: tuple[str, ...] = (
    "pose_valid",
    "pose_conf",
    "torso_h_rel",
    "upright_ratio",
    "near_border",
    "vx_aligned",
    "vx_abs",
    "vy_torso",
    "torso_speed",
    "x_pos_aligned",
    "dx_prev_1s_aligned",
    "dx_next_1s_aligned",
    "dom_wr_speed",
    "ndom_wr_speed",
    "wr_speed_asym",
    "dom_wr_accel",
    "dom_wr_jerk_pos",
    "dom_el_speed",
    "dom_wr_vx_aligned",
    "dom_wr_vy",
    "dom_wr_elev",
    "ndom_wr_elev",
    "max_wr_elev",
    "dom_wr_reach",
    "wr_separation",
    "dom_elbow_angle",
    "bilateral_sym",
    "shoulder_span_rel",
    "shoulder_rot_speed",
    "hip_rot_speed",
    "ankle_spread_x",
    "ankle_speed_max",
    "hip_drop",
    "roi_motion_burst",
    "roi_hi_frac",
    "audio_throw_cue",
    "audio_wall_thud",
    "audio_glove_pop",
    "pose_whip_heuristic",
    "vx_with_whip",
)

FEATURE_DIM = len(FEATURE_NAMES)


FEATURE_SCHEMA_V1 = "v1"
FEATURE_SCHEMA_V2_ISOTROPIC = "v2_isotropic"
SUPPORTED_FEATURE_SCHEMAS = frozenset({FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2_ISOTROPIC})


def _cos_elbow_angle(
    sh: tuple[float, float],
    el: tuple[float, float],
    wr: tuple[float, float],
    x_scale: float = 1.0,
) -> float:
    u_x, u_y = (sh[0] - el[0]) * x_scale, sh[1] - el[1]
    v_x, v_y = (wr[0] - el[0]) * x_scale, wr[1] - el[1]
    nu = math.hypot(u_x, u_y)
    nv = math.hypot(v_x, v_y)
    if nu < 1e-5 or nv < 1e-5:
        return 0.0
    return float(np.clip((u_x * v_x + u_y * v_y) / (nu * nv), -1.0, 1.0))


def extract_frame_features(
    times: np.ndarray,
    track_frames: dict[int, PoseFrame],
    motion_score: np.ndarray,
    motion_hi_frac: np.ndarray,
    audio: AudioSignals,
    aspect_ratio: float = 1.0,
    schema_version: str = FEATURE_SCHEMA_V1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (T, FEATURE_DIM) mirror-invariant kinematic/motion/audio features + heuristic pose score.

    When `schema_version == "v2_isotropic"`, X coordinates are scaled by `aspect_ratio`
    (`display_width / display_height`) before geometric distances, angles, and velocities so
    landscape and portrait footage share isotropic physical units.

    Returns:
        features: float32 array of shape (T, FEATURE_DIM)
        pose_norm: float32 array of shape (T,) calibrated heuristic pose whip score in [0, 1]
    """
    if schema_version not in SUPPORTED_FEATURE_SCHEMAS:
        raise ValueError(
            f"Unsupported feature schema '{schema_version}'. Supported: {sorted(SUPPORTED_FEATURE_SCHEMAS)}"
        )
    x_scale = float(aspect_ratio) if (schema_version == FEATURE_SCHEMA_V2_ISOTROPIC and aspect_ratio > 0.1) else 1.0
    n = times.size
    feats = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    pose_raw = np.zeros(n, dtype=np.float32)
    if n == 0:
        return feats, pose_raw

    dt_med = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    dt_med = max(dt_med, 1e-3)

    # Raw per-frame arrays needed before directional alignment
    cx_arr = np.full(n, np.nan, dtype=np.float32)
    hp_y_arr = np.full(n, np.nan, dtype=np.float32)
    vx_torso_raw = np.zeros(n, dtype=np.float32)
    vy_torso_raw = np.zeros(n, dtype=np.float32)
    dom_wr_vx_raw = np.zeros(n, dtype=np.float32)
    dom_wr_v_arr = np.zeros(n, dtype=np.float32)

    if track_frames:
        real_frames = [f for f in track_frames.values() if not f.interpolated] or list(
            track_frames.values()
        )
        ref_torso = max(0.065, float(np.median([f.torso_h for f in real_frames])))
        med_cx = float(np.median([f.cx for f in real_frames]))
        med_hp_y = float(np.median([f.mid_hp_y for f in real_frames]))
    else:
        ref_torso = 0.15
        med_cx = 0.5
        med_hp_y = 0.6

    prev_idx: Optional[int] = None
    prev_pf: Optional[PoseFrame] = None
    prev_sh_span: Optional[float] = None
    prev_hp_span: Optional[float] = None

    for i in range(n):
        pf = track_frames.get(i)
        if pf is None:
            continue

        cx_arr[i] = pf.cx
        hp_y_arr[i] = pf.mid_hp_y

        scale = max(pf.torso_h, ref_torso * 0.72, 0.055)
        is_lens_walkby = pf.torso_h > ref_torso * 1.75
        upright_ratio = (pf.mid_hp_y - pf.mid_sh_y) / ref_torso

        border_d = min(pf.cx, 1.0 - pf.cx)
        near_border = float(np.clip((0.06 - border_d) / 0.06, 0.0, 1.0))

        feats[i, 0] = 0.6 if pf.interpolated else 1.0  # pose_valid
        feats[i, 1] = float(np.clip(pf.confidence, 0.0, 1.0))  # pose_conf
        feats[i, 2] = float(np.clip(pf.torso_h / ref_torso, 0.0, 2.5) / 2.5)  # torso_h_rel
        feats[i, 3] = float(np.clip(upright_ratio, -0.5, 1.5))  # upright_ratio
        feats[i, 4] = near_border

        lw_elev = (pf.mid_sh_y - pf.l_wr[1]) / scale
        rw_elev = (pf.mid_sh_y - pf.r_wr[1]) / scale
        feats[i, 22] = float(np.clip(max(lw_elev, rw_elev), -1.5, 1.5) / 1.5)  # max_wr_elev
        feats[i, 24] = float(
            np.clip(
                math.hypot((pf.l_wr[0] - pf.r_wr[0]) * x_scale, pf.l_wr[1] - pf.r_wr[1]) / scale,
                0.0,
                3.0,
            )
            / 3.0
        )  # wr_separation
        sh_w_iso = math.hypot((pf.l_sh[0] - pf.r_sh[0]) * x_scale, pf.l_sh[1] - pf.r_sh[1])
        feats[i, 27] = float(np.clip(sh_w_iso / ref_torso, 0.0, 1.5) / 1.5)  # shoulder_span_rel

        # Lower body features (gated by lower_body_vis)
        if pf.lower_body_vis >= 0.30:
            an_spread = abs(pf.l_an[0] - pf.r_an[0]) * x_scale / scale
            feats[i, 30] = float(np.clip(an_spread, 0.0, 3.0) / 3.0)
        feats[i, 32] = float(np.clip((pf.mid_hp_y - med_hp_y) / ref_torso, -1.0, 1.0))  # hip_drop

        sh_span = (pf.r_sh[0] - pf.l_sh[0]) * x_scale
        hp_span = (pf.r_hp[0] - pf.l_hp[0]) * x_scale

        same_identity = (
            prev_pf is not None
            and (
                pf.track_id == 0
                or prev_pf.track_id == 0
                or pf.track_id == prev_pf.track_id
            )
        )

        if (
            not is_lens_walkby
            and same_identity
            and prev_pf is not None
            and prev_idx is not None
            and (i - prev_idx) <= 3
            and prev_pf.torso_h <= ref_torso * 1.75
        ):
            dt = max(dt_med * 0.25, float(times[i] - times[prev_idx]), 1e-3)
            dcx = (pf.cx - prev_pf.cx) * x_scale
            dcy = pf.cy - prev_pf.cy

            if math.hypot(dcx, dcy) <= 0.18 * max(1.0, x_scale):
                vx_t = dcx / (scale * dt)
                vy_t = dcy / (scale * dt)
                vx_torso_raw[i] = float(np.clip(vx_t, -5.0, 5.0))
                vy_torso_raw[i] = float(np.clip(vy_t, -4.0, 4.0))

                feats[i, 6] = float(np.clip(abs(vx_t), 0.0, 4.0) / 4.0)  # vx_abs
                feats[i, 7] = float(np.clip(vy_t, -3.0, 3.0) / 3.0)  # vy_torso
                feats[i, 8] = float(np.clip(math.hypot(vx_t, vy_t), 0.0, 4.0) / 4.0)  # torso_speed

                # Torso-relative wrist & elbow velocities
                l_wr_vx = ((pf.l_wr[0] - prev_pf.l_wr[0]) * x_scale - dcx) / (scale * dt)
                l_wr_vy = ((pf.l_wr[1] - prev_pf.l_wr[1]) - dcy) / (scale * dt)
                r_wr_vx = ((pf.r_wr[0] - prev_pf.r_wr[0]) * x_scale - dcx) / (scale * dt)
                r_wr_vy = ((pf.r_wr[1] - prev_pf.r_wr[1]) - dcy) / (scale * dt)

                v_lw = min(20.0, math.hypot(l_wr_vx, l_wr_vy))
                v_rw = min(20.0, math.hypot(r_wr_vx, r_wr_vy))
                v_le = min(
                    14.0,
                    math.hypot(
                        (pf.l_el[0] - prev_pf.l_el[0]) * x_scale - dcx,
                        (pf.l_el[1] - prev_pf.l_el[1]) - dcy,
                    )
                    / (scale * dt),
                )
                v_re = min(
                    14.0,
                    math.hypot(
                        (pf.r_el[0] - prev_pf.r_el[0]) * x_scale - dcx,
                        (pf.r_el[1] - prev_pf.r_el[1]) - dcy,
                    )
                    / (scale * dt),
                )

                right_dom = (v_rw > v_lw + 1e-4) or (abs(v_rw - v_lw) <= 1e-4 and rw_elev >= lw_elev)
                if right_dom:
                    dom_v, ndom_v = v_rw, v_lw
                    dom_el_v = v_re
                    dom_vx, dom_vy = r_wr_vx, r_wr_vy
                    dom_elev, ndom_elev = rw_elev, lw_elev
                    dom_reach = math.hypot((pf.r_wr[0] - pf.r_sh[0]) * x_scale, pf.r_wr[1] - pf.r_sh[1]) / scale
                    dom_el_ang = _cos_elbow_angle(pf.r_sh, pf.r_el, pf.r_wr, x_scale=x_scale)
                    dom_wr_pt = pf.r_wr
                else:
                    dom_v, ndom_v = v_lw, v_rw
                    dom_el_v = v_le
                    dom_vx, dom_vy = l_wr_vx, l_wr_vy
                    dom_elev, ndom_elev = lw_elev, rw_elev
                    dom_reach = math.hypot((pf.l_wr[0] - pf.l_sh[0]) * x_scale, pf.l_wr[1] - pf.l_sh[1]) / scale
                    dom_el_ang = _cos_elbow_angle(pf.l_sh, pf.l_el, pf.l_wr, x_scale=x_scale)
                    dom_wr_pt = pf.l_wr

                dom_wr_v_arr[i] = dom_v
                dom_wr_vx_raw[i] = float(np.clip(dom_vx, -16.0, 16.0))

                feats[i, 12] = float(np.clip(dom_v / 12.0, 0.0, 1.5))  # dom_wr_speed
                feats[i, 13] = float(np.clip(ndom_v / 12.0, 0.0, 1.5))  # ndom_wr_speed
                feats[i, 14] = float((dom_v - ndom_v) / (dom_v + ndom_v + 0.5))  # wr_speed_asym
                feats[i, 17] = float(np.clip(dom_el_v / 10.0, 0.0, 1.5))  # dom_el_speed
                feats[i, 19] = float(np.clip(dom_vy / 12.0, -1.5, 1.5))  # dom_wr_vy
                feats[i, 20] = float(np.clip(dom_elev, -1.5, 1.5) / 1.5)  # dom_wr_elev
                feats[i, 21] = float(np.clip(ndom_elev, -1.5, 1.5) / 1.5)  # ndom_wr_elev
                feats[i, 23] = float(np.clip(dom_reach, 0.0, 2.2) / 2.2)  # dom_wr_reach
                feats[i, 25] = dom_el_ang

                # Bilateral non-throwing gestures:
                #  1) Overhead raise/lower: both hands above shoulders moving vertically together
                #  2) Chest clap: both hands moving symmetrically in OPPOSITE horizontal directions
                # Does NOT flag two-handed medicine-ball throws (both hands whip forward in SAME horizontal direction).
                both_high = (lw_elev > 0.10) and (rw_elev > 0.10)
                vert_dom = (abs(l_wr_vy) > abs(l_wr_vx) * 1.15) and (abs(r_wr_vy) > abs(r_wr_vx) * 1.15)
                sym_speeds = min(v_lw, v_rw) > 0.62 * max(v_lw, v_rw, 1e-4) and dom_v > 1.2
                overhead_bilat = both_high and vert_dom and (l_wr_vy * r_wr_vy > 0) and sym_speeds
                clap_bilat = (l_wr_vx * r_wr_vx < 0) and sym_speeds and (max(lw_elev, rw_elev) < 0.35)
                bilateral_sym = overhead_bilat or clap_bilat
                feats[i, 26] = 1.0 if bilateral_sym else 0.0

                rot_sh = (
                    min(10.0, abs(sh_span - prev_sh_span) / (scale * dt))
                    if prev_sh_span is not None
                    else 0.0
                )
                rot_hp = (
                    min(10.0, abs(hp_span - prev_hp_span) / (scale * dt))
                    if prev_hp_span is not None
                    else 0.0
                )
                feats[i, 28] = float(np.clip(rot_sh / 8.0, 0.0, 1.5))  # shoulder_rot_speed
                feats[i, 29] = float(np.clip(rot_hp / 8.0, 0.0, 1.5))  # hip_rot_speed

                if pf.lower_body_vis >= 0.30 and prev_pf.lower_body_vis >= 0.30:
                    v_la = math.hypot(
                        (pf.l_an[0] - prev_pf.l_an[0]) * x_scale - dcx,
                        (pf.l_an[1] - prev_pf.l_an[1]) - dcy,
                    ) / (scale * dt)
                    v_ra = math.hypot(
                        (pf.r_an[0] - prev_pf.r_an[0]) * x_scale - dcx,
                        (pf.r_an[1] - prev_pf.r_an[1]) - dcy,
                    ) / (scale * dt)
                    feats[i, 31] = float(np.clip(max(v_la, v_ra) / 8.0, 0.0, 1.5))

                # Session-independent alignment between torso motion & whipping arm direction
                if abs(dom_vx) > 0.8 and abs(vx_t) > 0.15:
                    feats[i, 39] = float(
                        np.clip(vx_t * math.copysign(1.0, dom_vx), -3.0, 3.0) / 3.0
                    )

                # Heuristic pose whip score
                edge_clip = (
                    (dom_wr_pt[0] < 0.025)
                    or (dom_wr_pt[0] > 0.975)
                    or (pf.cx < 0.04)
                    or (pf.cx > 0.96)
                )
                is_bent_pickup = (upright_ratio < 0.48) and (dom_elev < -0.15)
                if not edge_clip and not is_bent_pickup:
                    elev_factor = float(np.clip((dom_elev + 0.35) / 0.55, 0.12, 1.30))
                    whip_base = max(0.0, dom_v - 1.3) * 0.72 + max(0.0, dom_el_v - 0.9) * 0.28
                    sym_damp = 0.25 if bilateral_sym else 1.0
                    pose_raw[i] = float((whip_base * elev_factor + 0.10 * rot_sh) * sym_damp)

        prev_idx = i
        prev_pf = pf
        prev_sh_span = sh_span
        prev_hp_span = hp_span

    # Wrist acceleration & positive acceleration burst (slot 16 named dom_wr_jerk_pos for weights compatibility)
    dom_v_sm = smooth_1d(dom_wr_v_arr, 1)
    if n >= 2:
        accel = np.gradient(dom_v_sm, dt_med).astype(np.float32)
    else:
        accel = np.zeros(n, dtype=np.float32)
    feats[:, 15] = np.clip(accel / 15.0, -1.5, 1.5)
    feats[:, 16] = np.clip(np.maximum(0.0, accel) / 15.0, 0.0, 1.5)

    # Calibrated heuristic pose score
    pose_smooth = smooth_1d(pose_raw, max(1, int(round(0.07 / dt_med))))
    p99 = float(np.percentile(pose_smooth, 99.0)) if n > 0 else 0.0
    pose_norm = np.clip(pose_smooth / max(4.2, p99), 0.0, 1.0).astype(np.float32)
    feats[:, 38] = pose_norm

    # Estimate dominant horizontal throwing direction for this video (+1 L->R, -1 R->L, 0 straight/front/rear)
    # Use torso forward delivery velocity in [-0.35s, +0.15s] around top whip peaks so arm back-swings
    # (e.g. Figure-8 windups) or low-throw-count videos never flip the estimated throwing direction.
    throw_dir_sign = 0.0
    valid_pose_mask = (feats[:, 0] > 0.5) & (feats[:, 4] < 0.3) & (feats[:, 2] < 0.68)
    p975 = float(np.percentile(pose_norm[valid_pose_mask], 97.5)) if np.any(valid_pose_mask) else 0.0
    peak_mask = valid_pose_mask & (pose_norm >= max(0.42, p975))
    peak_idxs = np.nonzero(peak_mask)[0]
    if peak_idxs.size > 0:
        pre_f = max(1, int(round(0.35 / dt_med)))
        post_f = max(1, int(round(0.15 / dt_med)))
        vx_samples: list[float] = []
        weights: list[float] = []
        for pi in peak_idxs:
            lo = max(0, int(pi) - pre_f)
            hi = min(n, int(pi) + post_f + 1)
            seg_v = vx_torso_raw[lo:hi]
            seg_ok = valid_pose_mask[lo:hi]
            if np.any(seg_ok):
                mean_seg_vx = float(np.mean(seg_v[seg_ok]))
                # Slight boost when backed by post-release audio impact
                w_p = float(pose_norm[pi]) * (1.0 + 0.8 * float(audio.throw_score[pi]))
                vx_samples.append(mean_seg_vx)
                weights.append(w_p)
        if vx_samples:
            v_arr = np.asarray(vx_samples, dtype=np.float64)
            w_arr = np.asarray(weights, dtype=np.float64)
            w_mean = float(np.sum(w_arr * v_arr) / max(1e-5, float(np.sum(w_arr))))
            w_abs = float(np.sum(w_arr * np.abs(v_arr)) / max(1e-5, float(np.sum(w_arr))))
            consistency = abs(w_mean) / max(0.15, w_abs)
            if abs(w_mean) >= 0.22 and consistency >= 0.35:
                throw_dir_sign = 1.0 if w_mean > 0 else -1.0

    # Fill direction-aligned horizontal kinematics (immediately separates roll-in vs walk-back!)
    feats[:, 5] = np.clip((vx_torso_raw * throw_dir_sign) / 4.0, -1.2, 1.2)  # vx_aligned
    feats[:, 18] = np.clip((dom_wr_vx_raw * throw_dir_sign) / 12.0, -1.5, 1.5)  # dom_wr_vx_aligned

    # Forward/backward 1-second net displacement along throw axis
    valid_cx = np.isfinite(cx_arr)
    if np.any(valid_cx):
        # Fill missing cx by nearest valid for stable 1s window displacement
        idx_all = np.arange(n)
        cx_filled = np.interp(idx_all, idx_all[valid_cx], cx_arr[valid_cx]).astype(np.float32)
        feats[:, 9] = np.where(
            valid_cx,
            np.clip(((cx_filled - med_cx) * x_scale * throw_dir_sign) / (ref_torso * 4.0), -1.2, 1.2),
            0.0,
        )
        win_1s = max(2, int(round(1.0 / dt_med)))
        dx_prev = np.zeros(n, dtype=np.float32)
        dx_next = np.zeros(n, dtype=np.float32)
        if win_1s < n:
            dx_scaled = (cx_filled[win_1s:] - cx_filled[:-win_1s]) * x_scale * throw_dir_sign / (ref_torso * 3.0)
            dx_prev[win_1s:] = dx_scaled
            dx_next[:-win_1s] = dx_scaled
        feats[:, 10] = np.where(valid_cx, np.clip(dx_prev, -1.2, 1.2), 0.0)
        feats[:, 11] = np.where(valid_cx, np.clip(dx_next, -1.2, 1.2), 0.0)

    # Localized motion + multi-band audio features
    feats[:, 33] = np.clip(motion_score, 0.0, 1.0)
    feats[:, 34] = np.clip(motion_hi_frac, 0.0, 1.0)
    feats[:, 35] = np.clip(audio.throw_score, 0.0, 1.0)
    feats[:, 36] = np.clip(audio.wall_thud, 0.0, 1.0)
    feats[:, 37] = np.clip(audio.glove_pop, 0.0, 1.0)

    # Guard against any NaN/Inf
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats, pose_norm
