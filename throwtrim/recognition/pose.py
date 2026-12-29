from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..media import get_pose_model_path
from ..models import AnalyzeOptions, ROIBox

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
LM_L_KNEE = 25
LM_R_KNEE = 26
LM_L_ANKLE = 27
LM_R_ANKLE = 28


@dataclass
class PoseFrame:
    cx: float
    cy: float
    torso_h: float
    shoulder_w: float
    hip_w: float
    mid_sh_x: float
    mid_sh_y: float
    mid_hp_x: float
    mid_hp_y: float
    nose_y: float
    l_sh: tuple[float, float]
    r_sh: tuple[float, float]
    l_el: tuple[float, float]
    r_el: tuple[float, float]
    l_wr: tuple[float, float]
    r_wr: tuple[float, float]
    l_hp: tuple[float, float]
    r_hp: tuple[float, float]
    l_kn: tuple[float, float]
    r_kn: tuple[float, float]
    l_an: tuple[float, float]
    r_an: tuple[float, float]
    lower_body_vis: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    confidence: float
    interpolated: bool = False
    track_id: int = 0


@dataclass
class PersonTrack:
    track_id: int
    last_frame: int
    last_cx: float
    last_cy: float
    last_torso: float
    frames: dict[int, PoseFrame] = field(default_factory=dict)
    total_scale: float = 0.0
    total_whip: float = 0.0


_GPU_DELEGATE_FAILED = False


def create_pose_landmarker(num_poses: int = 3):
    """Instantiate MediaPipe PoseLandmarker (prefers `full`, falls back to `lite` and GPU->CPU)."""
    global _GPU_DELEGATE_FAILED
    candidate_paths: list = []
    for variant in ("full", "lite"):
        p = get_pose_model_path(auto_download=(variant == "full"), variant=variant)
        if p is not None and p not in candidate_paths:
            candidate_paths.append(p)
    if not candidate_paths:
        return None, None
    try:
        import mediapipe as mp_mod
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        delegates = []
        if hasattr(mp_python.BaseOptions, "Delegate"):
            if not _GPU_DELEGATE_FAILED:
                delegates.append(mp_python.BaseOptions.Delegate.GPU)
            delegates.append(mp_python.BaseOptions.Delegate.CPU)
        else:
            delegates.append(None)

        for model_path in candidate_paths:
            for delegate in delegates:
                try:
                    base_kwargs = {"model_asset_path": str(model_path)}
                    if delegate is not None:
                        base_kwargs["delegate"] = delegate
                    mp_opts = vision.PoseLandmarkerOptions(
                        base_options=mp_python.BaseOptions(**base_kwargs),
                        running_mode=vision.RunningMode.VIDEO,
                        num_poses=num_poses,
                        min_pose_detection_confidence=0.35,
                        min_pose_presence_confidence=0.35,
                        min_tracking_confidence=0.35,
                    )
                    landmarker = vision.PoseLandmarker.create_from_options(mp_opts)
                    return landmarker, mp_mod
                except Exception:
                    if (
                        hasattr(mp_python.BaseOptions, "Delegate")
                        and delegate == mp_python.BaseOptions.Delegate.GPU
                    ):
                        _GPU_DELEGATE_FAILED = True
                    continue
    except Exception:
        pass
    return None, None


def extract_pose_frame(
    landmarks: list,
    crop_x: float,
    crop_y: float,
    crop_w: float,
    crop_h: float,
) -> Optional[PoseFrame]:
    """Convert MediaPipe 33-landmark list to normalized full-frame PoseFrame."""
    if len(landmarks) <= LM_R_ANKLE:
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
    l_kn = pt(LM_L_KNEE)
    r_kn = pt(LM_R_KNEE)
    l_an = pt(LM_L_ANKLE)
    r_an = pt(LM_R_ANKLE)

    key_vis = [l_sh[2], r_sh[2], l_wr[2], r_wr[2], l_hp[2], r_hp[2]]
    conf = float(np.mean(key_vis))
    if conf < 0.22:
        return None

    lower_vis = float(np.mean([l_kn[2], r_kn[2], l_an[2], r_an[2]]))

    mid_sh_x = 0.5 * (l_sh[0] + r_sh[0])
    mid_sh_y = 0.5 * (l_sh[1] + r_sh[1])
    mid_hp_x = 0.5 * (l_hp[0] + r_hp[0])
    mid_hp_y = 0.5 * (l_hp[1] + r_hp[1])

    torso_h = max(0.045, math.hypot(mid_sh_x - mid_hp_x, mid_sh_y - mid_hp_y))
    shoulder_w = max(0.03, math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))
    hip_w = max(0.025, math.hypot(l_hp[0] - r_hp[0], l_hp[1] - r_hp[1]))

    xs = [p[0] for p in (nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hp, r_hp)]
    ys = [p[1] for p in (nose, l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hp, r_hp)]
    if lower_vis >= 0.35:
        xs.extend([l_kn[0], r_kn[0], l_an[0], r_an[0]])
        ys.extend([l_kn[1], r_kn[1], l_an[1], r_an[1]])

    return PoseFrame(
        cx=0.5 * (mid_sh_x + mid_hp_x),
        cy=0.5 * (mid_sh_y + mid_hp_y),
        torso_h=torso_h,
        shoulder_w=shoulder_w,
        hip_w=hip_w,
        mid_sh_x=mid_sh_x,
        mid_sh_y=mid_sh_y,
        mid_hp_x=mid_hp_x,
        mid_hp_y=mid_hp_y,
        nose_y=nose[1],
        l_sh=(l_sh[0], l_sh[1]),
        r_sh=(r_sh[0], r_sh[1]),
        l_el=(l_el[0], l_el[1]),
        r_el=(r_el[0], r_el[1]),
        l_wr=(l_wr[0], l_wr[1]),
        r_wr=(r_wr[0], r_wr[1]),
        l_hp=(l_hp[0], l_hp[1]),
        r_hp=(r_hp[0], r_hp[1]),
        l_kn=(l_kn[0], l_kn[1]),
        r_kn=(r_kn[0], r_kn[1]),
        l_an=(l_an[0], l_an[1]),
        r_an=(r_an[0], r_an[1]),
        lower_body_vis=lower_vis,
        min_x=max(0.0, min(xs) - 0.35 * torso_h),
        min_y=max(0.0, min(ys) - 0.45 * torso_h),
        max_x=min(1.0, max(xs) + 0.35 * torso_h),
        max_y=min(1.0, max(ys) + 0.65 * torso_h),
        confidence=conf,
        interpolated=False,
    )


def associate_frame_poses(
    tracks: list[PersonTrack],
    frame_poses: list[PoseFrame],
    frame_idx: int,
    options: AnalyzeOptions,
    next_track_id: int,
) -> int:
    """Associate detected poses in one frame to existing tracks using lowest-cost matching."""
    max_gap = (
        int(options.analysis_fps * 14.0)
        if options.tracking_mode != "full_frame"
        else int(options.analysis_fps * 3.0)
    )

    # Compute all valid (cost, pf_idx, tr_idx) pairs and match globally in ascending cost order
    pair_costs: list[tuple[float, int, int]] = []
    for pf_idx, pf in enumerate(frame_poses):
        for tr_idx, tr in enumerate(tracks):
            gap = frame_idx - tr.last_frame
            if gap > max_gap or gap <= 0:
                continue
            scale_ratio = pf.torso_h / max(tr.last_torso, 0.04)
            if scale_ratio < 0.42 or scale_ratio > 2.35:
                continue
            d = math.hypot(pf.cx - tr.last_cx, pf.cy - tr.last_cy)
            max_dist = max(0.24, min(0.45, 1.8 * max(pf.torso_h, tr.last_torso)))
            if d < max_dist:
                cost = d + 0.08 * abs(math.log(scale_ratio))
                pair_costs.append((cost, pf_idx, tr_idx))

    pair_costs.sort(key=lambda item: item[0])
    assigned_tr: dict[int, PersonTrack] = {}
    used_tracks: set[int] = set()
    for _cost, pf_idx, tr_idx in pair_costs:
        if pf_idx in assigned_tr or tr_idx in used_tracks:
            continue
        assigned_tr[pf_idx] = tracks[tr_idx]
        used_tracks.add(tr_idx)

    for pf_idx, pf in enumerate(frame_poses):
        best_tr = assigned_tr.get(pf_idx)
        if best_tr is None:
            best_tr = PersonTrack(
                track_id=next_track_id,
                last_frame=frame_idx,
                last_cx=pf.cx,
                last_cy=pf.cy,
                last_torso=pf.torso_h,
            )
            next_track_id += 1
            tracks.append(best_tr)

        prev_f = best_tr.frames.get(best_tr.last_frame)
        if prev_f is not None and frame_idx > best_tr.last_frame:
            dt_f = max(1e-3, (frame_idx - best_tr.last_frame) / options.analysis_fps)
            v_w = max(
                math.hypot(pf.l_wr[0] - prev_f.l_wr[0], pf.l_wr[1] - prev_f.l_wr[1]),
                math.hypot(pf.r_wr[0] - prev_f.r_wr[0], pf.r_wr[1] - prev_f.r_wr[1]),
            ) / (max(pf.torso_h, 0.06) * dt_f)
            best_tr.total_whip += min(v_w, 15.0)

        best_tr.last_frame = frame_idx
        best_tr.last_cx = pf.cx
        best_tr.last_cy = pf.cy
        best_tr.last_torso = pf.torso_h
        best_tr.total_scale += pf.torso_h
        pf.track_id = best_tr.track_id
        best_tr.frames[frame_idx] = pf

    return next_track_id


def _lerp_pt(a: tuple[float, float], b: tuple[float, float], alpha: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * alpha, a[1] + (b[1] - a[1]) * alpha)


def interpolate_short_gaps(frames: dict[int, PoseFrame], max_gap: int = 3) -> dict[int, PoseFrame]:
    """Linearly interpolate brief 1..max_gap frame pose dropouts so rapid pivots don't leave holes."""
    if len(frames) < 2:
        return dict(frames)
    out = dict(frames)
    sorted_idxs = sorted(frames.keys())
    for k in range(len(sorted_idxs) - 1):
        i0 = sorted_idxs[k]
        i1 = sorted_idxs[k + 1]
        gap = i1 - i0 - 1
        if 1 <= gap <= max_gap:
            f0 = frames[i0]
            f1 = frames[i1]
            # Don't interpolate across big teleports, lens walk-bys, or distinct identities
            if f0.track_id and f1.track_id and f0.track_id != f1.track_id:
                continue
            if math.hypot(f1.cx - f0.cx, f1.cy - f0.cy) > 0.22:
                continue
            for step in range(1, gap + 1):
                a = step / float(gap + 1)
                idx = i0 + step
                out[idx] = PoseFrame(
                    cx=f0.cx + (f1.cx - f0.cx) * a,
                    cy=f0.cy + (f1.cy - f0.cy) * a,
                    torso_h=f0.torso_h + (f1.torso_h - f0.torso_h) * a,
                    shoulder_w=f0.shoulder_w + (f1.shoulder_w - f0.shoulder_w) * a,
                    hip_w=f0.hip_w + (f1.hip_w - f0.hip_w) * a,
                    mid_sh_x=f0.mid_sh_x + (f1.mid_sh_x - f0.mid_sh_x) * a,
                    mid_sh_y=f0.mid_sh_y + (f1.mid_sh_y - f0.mid_sh_y) * a,
                    mid_hp_x=f0.mid_hp_x + (f1.mid_hp_x - f0.mid_hp_x) * a,
                    mid_hp_y=f0.mid_hp_y + (f1.mid_hp_y - f0.mid_hp_y) * a,
                    nose_y=f0.nose_y + (f1.nose_y - f0.nose_y) * a,
                    l_sh=_lerp_pt(f0.l_sh, f1.l_sh, a),
                    r_sh=_lerp_pt(f0.r_sh, f1.r_sh, a),
                    l_el=_lerp_pt(f0.l_el, f1.l_el, a),
                    r_el=_lerp_pt(f0.r_el, f1.r_el, a),
                    l_wr=_lerp_pt(f0.l_wr, f1.l_wr, a),
                    r_wr=_lerp_pt(f0.r_wr, f1.r_wr, a),
                    l_hp=_lerp_pt(f0.l_hp, f1.l_hp, a),
                    r_hp=_lerp_pt(f0.r_hp, f1.r_hp, a),
                    l_kn=_lerp_pt(f0.l_kn, f1.l_kn, a),
                    r_kn=_lerp_pt(f0.r_kn, f1.r_kn, a),
                    l_an=_lerp_pt(f0.l_an, f1.l_an, a),
                    r_an=_lerp_pt(f0.r_an, f1.r_an, a),
                    lower_body_vis=min(f0.lower_body_vis, f1.lower_body_vis),
                    min_x=f0.min_x + (f1.min_x - f0.min_x) * a,
                    min_y=f0.min_y + (f1.min_y - f0.min_y) * a,
                    max_x=f0.max_x + (f1.max_x - f0.max_x) * a,
                    max_y=f0.max_y + (f1.max_y - f0.max_y) * a,
                    confidence=0.8 * min(f0.confidence, f1.confidence),
                    interpolated=True,
                    track_id=f0.track_id,
                )
    return out


def select_primary_track(
    tracks: list[PersonTrack],
    n_frames: int,
    options: AnalyzeOptions,
    explicit_roi: Optional[ROIBox],
) -> Optional[PersonTrack]:
    """Select the primary thrower track and stitch compatible fragments in auto/roi modes."""
    if not tracks:
        return None

    if explicit_roi is not None:
        def roi_track_key(tr: PersonTrack) -> float:
            cxs = [f.cx for f in tr.frames.values()]
            cys = [f.cy for f in tr.frames.values()]
            mcx, mcy = float(np.mean(cxs)), float(np.mean(cys))
            inside = (
                explicit_roi.x <= mcx <= explicit_roi.x + explicit_roi.w
                and explicit_roi.y <= mcy <= explicit_roi.y + explicit_roi.h
            )
            return (
                (1000.0 if inside else 0.0)
                + len(tr.frames) * 0.5
                + tr.total_whip * 0.2
                + tr.total_scale * 5.0
            )

        primary = max(tracks, key=roi_track_key)
        merged = dict(primary.frames)
        ref_t = float(np.median([f.torso_h for f in primary.frames.values()]))
        # Stitch non-overlapping in-ROI fragments of matching scale
        for tr in tracks:
            if tr.track_id == primary.track_id:
                continue
            for idx, pf in tr.frames.items():
                if idx in merged:
                    continue
                if not (
                    explicit_roi.x <= pf.cx <= explicit_roi.x + explicit_roi.w
                    and explicit_roi.y <= pf.cy <= explicit_roi.y + explicit_roi.h
                ):
                    continue
                if 0.50 * ref_t <= pf.torso_h <= 1.80 * ref_t:
                    merged[idx] = pf
        return PersonTrack(
            track_id=primary.track_id,
            last_frame=max(merged.keys()),
            last_cx=primary.last_cx,
            last_cy=primary.last_cy,
            last_torso=primary.last_torso,
            frames=interpolate_short_gaps(merged, max_gap=3),
            total_scale=primary.total_scale,
            total_whip=primary.total_whip,
        )

    if options.tracking_mode == "full_frame":
        # Pick the primary active thrower track first, then only stitch non-overlapping
        # fragments that are spatially & scale-continuous across boundaries so bystanders
        # are never silently injected into thrower gaps.
        ranked = sorted(
            tracks,
            key=lambda tr: tr.total_whip * 0.6 + tr.total_scale * 8.0 + len(tr.frames) * 0.4,
            reverse=True,
        )
        primary = ranked[0]
        merged_frames: dict[int, PoseFrame] = dict(primary.frames)
        ref_torso = float(np.median([f.torso_h for f in primary.frames.values()]))
        for tr in ranked[1:]:
            tr_frames = list(tr.frames.values())
            if not tr_frames:
                continue
            tr_torso = float(np.median([f.torso_h for f in tr_frames]))
            if not (0.55 * ref_torso <= tr_torso <= 1.75 * ref_torso):
                continue
            merged_keys = sorted(merged_frames.keys())
            tr_keys = sorted(tr.frames.keys())
            # Require at least one non-overlapping boundary to be velocity-plausible
            tr_start_f = tr.frames[tr_keys[0]]
            tr_end_f = tr.frames[tr_keys[-1]]
            max_gap_frames = max(6, int(options.analysis_fps * 2.0))
            continuous = False
            for mk in merged_keys:
                g_start = abs(mk - tr_keys[0])
                if g_start <= max_gap_frames:
                    gap_s = g_start / max(options.analysis_fps, 1.0)
                    max_jump = min(0.35, max(0.10, ref_torso * (0.65 + 1.2 * gap_s)))
                    if math.hypot(merged_frames[mk].cx - tr_start_f.cx, merged_frames[mk].cy - tr_start_f.cy) <= max_jump:
                        continuous = True
                        break
                g_end = abs(mk - tr_keys[-1])
                if g_end <= max_gap_frames:
                    gap_s = g_end / max(options.analysis_fps, 1.0)
                    max_jump = min(0.35, max(0.10, ref_torso * (0.65 + 1.2 * gap_s)))
                    if math.hypot(merged_frames[mk].cx - tr_end_f.cx, merged_frames[mk].cy - tr_end_f.cy) <= max_jump:
                        continuous = True
                        break
            if not continuous:
                continue
            for idx, pf in tr.frames.items():
                if idx not in merged_frames and (0.50 * ref_torso <= pf.torso_h <= 1.85 * ref_torso):
                    merged_frames[idx] = pf
        return PersonTrack(
            track_id=primary.track_id,
            last_frame=max(merged_frames.keys()),
            last_cx=primary.last_cx,
            last_cy=primary.last_cy,
            last_torso=primary.last_torso,
            frames=interpolate_short_gaps(merged_frames, max_gap=3),
            total_scale=primary.total_scale,
            total_whip=primary.total_whip,
        )

    # Auto mode: pick primary thrower weighted by presence, reasonable scale, and whip activity
    def auto_track_key(tr: PersonTrack) -> float:
        presence = len(tr.frames) / float(max(1, n_frames))
        avg_scale = min(0.38, tr.total_scale / float(max(1, len(tr.frames))))
        whip_rate = min(8.0, tr.total_whip / float(max(1, len(tr.frames))))
        return presence * (1.0 + avg_scale * 3.2 + whip_rate * 0.35)

    primary = max(tracks, key=auto_track_key)
    merged = dict(primary.frames)

    # Stitch compatible non-overlapping fragments (e.g., after a 180-deg Janitor pivot or lateral roll-in)
    p_frames = list(primary.frames.values())
    ref_torso = float(np.median([f.torso_h for f in p_frames]))
    p_cy_med = float(np.median([f.cy for f in p_frames]))
    p_x_lo = float(np.percentile([f.cx for f in p_frames], 5)) - max(0.22, 2.2 * ref_torso)
    p_x_hi = float(np.percentile([f.cx for f in p_frames], 95)) + max(0.22, 2.2 * ref_torso)

    other_tracks = sorted(
        (tr for tr in tracks if tr.track_id != primary.track_id),
        key=lambda tr: len(tr.frames),
        reverse=True,
    )
    for tr in other_tracks:
        tr_frames = list(tr.frames.values())
        if not tr_frames:
            continue
        tr_torso = float(np.median([f.torso_h for f in tr_frames]))
        tr_cy = float(np.median([f.cy for f in tr_frames]))
        # Must match primary thrower's depth/scale & vertical ground plane (rejects distant catchers & lens walk-bys)
        if not (0.58 * ref_torso <= tr_torso <= 1.65 * ref_torso):
            continue
        if abs(tr_cy - p_cy_med) > max(0.18, 1.35 * ref_torso):
            continue
        for idx, pf in tr.frames.items():
            if idx in merged:
                continue
            if p_x_lo <= pf.cx <= p_x_hi and (0.52 * ref_torso <= pf.torso_h <= 1.72 * ref_torso):
                merged[idx] = pf

    return PersonTrack(
        track_id=primary.track_id,
        last_frame=max(merged.keys()),
        last_cx=primary.last_cx,
        last_cy=primary.last_cy,
        last_torso=primary.last_torso,
        frames=interpolate_short_gaps(merged, max_gap=3),
        total_scale=primary.total_scale,
        total_whip=primary.total_whip,
    )
