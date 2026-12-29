from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from throwtrim.models import SliceOptions, TimelineSignals
from throwtrim.recognition.features import FEATURE_DIM, FEATURE_SCHEMA_V1
from throwtrim.recognition.frames import smooth_1d
from throwtrim.recognition.model import DEFAULT_WEIGHTS_PATH, TCNConfig, ThrowTCN
from throwtrim.slicer import slice_throws

# Indices of direction-aligned features & audio features for robustness dropout augmentation
DIR_FEAT_IDXS = (5, 9, 10, 11, 18)
AUDIO_FEAT_IDXS = (35, 36, 37)
POSE_FEAT_IDXS = tuple(range(0, 33)) + (38, 39)


@dataclass
class LabeledSample:
    stem: str
    date_group: str
    duration: float
    times: np.ndarray
    features: np.ndarray
    pose_score: np.ndarray
    motion_score: np.ndarray
    audio_score: np.ndarray
    missing_pose_mask: np.ndarray
    pose_detected_ratio: float
    throws: list[dict]
    non_throws: list[dict]
    y_release: np.ndarray
    y_activity: np.ndarray
    w_release: np.ndarray
    w_activity: np.ndarray
    analysis_fps: float = 15.0
    feature_schema_version: str = FEATURE_SCHEMA_V1


def build_targets(
    times: np.ndarray,
    throws: list[dict],
    non_throws: list[dict],
    release_sigma: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-frame soft supervision targets & sample weights for release and activity heads."""
    n = times.size
    y_rel = np.zeros(n, dtype=np.float32)
    y_act = np.zeros(n, dtype=np.float32)
    w_rel = np.ones(n, dtype=np.float32)
    w_act = np.ones(n, dtype=np.float32)

    for th in throws:
        st = float(th["start_time"])
        rel = float(th["release_time"])
        en = float(th["end_time"])

        # Gaussian peak centered at release_time
        g = np.exp(-0.5 * ((times - rel) / release_sigma) ** 2).astype(np.float32)
        y_rel = np.maximum(y_rel, g)

        # Suppress premature peaks during the early drill windup (e.g., figure-8 rhythm rocks)
        windup_mask = (times >= st) & (times <= rel - 0.65)
        w_rel[windup_mask] = np.maximum(w_rel[windup_mask], 3.0)

        # Activity target: 1.0 throughout full drill [st, en] with smooth 0.15s edge ramps
        in_mask = (times >= st) & (times <= en)
        y_act[in_mask] = 1.0
        ramp = 0.15
        pre_ramp = (times >= st - ramp) & (times < st)
        if np.any(pre_ramp):
            y_act[pre_ramp] = np.maximum(
                y_act[pre_ramp], ((times[pre_ramp] - (st - ramp)) / ramp).astype(np.float32)
            )
        post_ramp = (times > en) & (times <= en + ramp)
        if np.any(post_ramp):
            y_act[post_ramp] = np.maximum(
                y_act[post_ramp], (((en + ramp) - times[post_ramp]) / ramp).astype(np.float32)
            )

    # Strong positive weight around actual release peaks so sparse releases aren't drowned out
    w_rel = np.where(y_rel >= 0.25, 1.0 + 10.0 * y_rel, w_rel).astype(np.float32)
    w_act = np.where(y_act >= 0.5, 1.8, w_act).astype(np.float32)

    # Hard negative emphasis on walk-backs, ball pickups, dry rehearsals, camera walk-bys
    for nt in non_throws:
        st = float(nt["start_time"])
        en = float(nt["end_time"])
        kind = str(nt.get("kind", ""))
        mask = (times >= st) & (times <= en) & (y_rel < 0.05) & (y_act < 0.1)
        if kind in ("walk_back", "dry_rehearsal", "camera_walkby"):
            w_rel[mask] = np.maximum(w_rel[mask], 4.5)
            w_act[mask] = np.maximum(w_act[mask], 3.0)
        elif kind == "ball_pickup":
            w_rel[mask] = np.maximum(w_rel[mask], 3.5)
            w_act[mask] = np.maximum(w_act[mask], 2.2)

    return y_rel, y_act, w_rel, w_act


def _infer_session_group(meta: dict, stem: str) -> str:
    explicit = meta.get("session_group") or meta.get("date") or meta.get("session_id")
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    parts = stem.split("_")
    if len(parts) > 1 and parts[1].isdigit() and len(parts[1]) >= 6:
        return parts[1]
    return stem


def load_dataset(labels_dir: Path, feature_cache_dir: Path) -> list[LabeledSample]:
    samples: list[LabeledSample] = []
    expected_schema: Optional[str] = None
    expected_fps: Optional[float] = None
    for lp in sorted(labels_dir.glob("*.json")):
        stem = lp.stem
        fp = feature_cache_dir / f"{stem}.npz"
        if not fp.exists():
            print(f"[skip] missing feature cache for {stem}")
            continue
        meta = json.loads(lp.read_text(encoding="utf-8"))
        with np.load(str(fp), allow_pickle=False) as arr:
            times = arr["times"].astype(np.float64)
            feats = arr["features"].astype(np.float32)
            if times.ndim != 1 or feats.ndim != 2 or feats.shape[0] != times.size:
                raise ValueError(f"{stem}: misaligned times {times.shape} vs features {feats.shape}")
            if feats.shape[1] != FEATURE_DIM:
                raise ValueError(f"{stem}: feature dim {feats.shape[1]} != {FEATURE_DIM}")
            if times.size > 1 and np.any(np.diff(times) <= 0):
                raise ValueError(f"{stem}: non-monotonic timestamps in feature cache")

            schema_ver = (
                str(arr["feature_schema_version"][0])
                if "feature_schema_version" in arr
                else FEATURE_SCHEMA_V1
            )
            fps_val = (
                float(arr["analysis_fps"][0])
                if "analysis_fps" in arr
                else (round(1.0 / float(np.median(np.diff(times))), 2) if times.size > 1 else 15.0)
            )
            if expected_schema is None:
                expected_schema = schema_ver
            elif schema_ver != expected_schema:
                raise ValueError(
                    f"{stem}: feature schema '{schema_ver}' disagrees with dataset schema '{expected_schema}'"
                )
            if expected_fps is None:
                expected_fps = fps_val
            elif abs(fps_val - expected_fps) > 0.75:
                raise ValueError(
                    f"{stem}: analysis_fps {fps_val:.2f} disagrees with dataset fps {expected_fps:.2f}"
                )

            throws = meta.get("throws", [])
            non_throws = meta.get("non_throws", [])
            y_rel, y_act, w_rel, w_act = build_targets(times, throws, non_throws)
            date_group = _infer_session_group(meta, stem)
            samples.append(
                LabeledSample(
                    stem=stem,
                    date_group=date_group,
                    duration=float(arr["duration"][0]),
                    times=times,
                    features=feats,
                    pose_score=arr["pose_score"].astype(np.float32),
                    motion_score=arr["motion_score"].astype(np.float32),
                    audio_score=arr["audio_score"].astype(np.float32),
                    missing_pose_mask=arr["missing_pose_mask"].astype(np.bool_),
                    pose_detected_ratio=float(arr["pose_detected_ratio"][0]),
                    throws=throws,
                    non_throws=non_throws,
                    y_release=y_rel,
                    y_activity=y_act,
                    w_release=w_rel,
                    w_activity=w_act,
                    analysis_fps=fps_val,
                    feature_schema_version=schema_ver,
                )
            )
    return samples


def _augment_sequence(
    sample: LabeledSample,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply realistic temporal + sensor-robustness augmentations during training."""
    x = sample.features.copy()
    y_rel = sample.y_release.copy()
    y_act = sample.y_activity.copy()
    w_rel = sample.w_release.copy()
    w_act = sample.w_activity.copy()
    t = x.shape[0]

    # 1. Temporal speed jitter (0.86x..1.16x) to handle faster/slower drill tempos
    if rng.random() < 0.60 and t >= 30:
        scale = float(rng.uniform(0.86, 1.16))
        new_t = max(20, int(round(t * scale)))
        src_idx = np.linspace(0, t - 1, new_t, dtype=np.float32)
        lo = np.floor(src_idx).astype(np.int32)
        hi = np.minimum(t - 1, lo + 1)
        alpha = (src_idx - lo)[:, None]
        x = (1.0 - alpha) * x[lo] + alpha * x[hi]
        a1 = alpha[:, 0]
        y_rel = (1.0 - a1) * y_rel[lo] + a1 * y_rel[hi]
        y_act = (1.0 - a1) * y_act[lo] + a1 * y_act[hi]
        w_rel = (1.0 - a1) * w_rel[lo] + a1 * w_rel[hi]
        w_act = (1.0 - a1) * w_act[lo] + a1 * w_act[hi]
        t = new_t

    # 2. Random crop for long videos so gradients see varied temporal contexts
    max_len = 1350  # 90s at 15fps
    if t > max_len:
        start = int(rng.integers(0, t - max_len))
        sl = slice(start, start + max_len)
        x, y_rel, y_act, w_rel, w_act = x[sl], y_rel[sl], y_act[sl], w_rel[sl], w_act[sl]
        t = max_len

    # 3. Light sensor Gaussian jitter on continuous channels BEFORE dropout masks
    #    (preserves exact zeroed dropout channels and binary flags pose_valid / bilateral_sym)
    cont_mask = np.ones(x.shape[1], dtype=np.bool_)
    cont_mask[0] = False   # pose_valid
    cont_mask[26] = False  # bilateral_sym
    noise = rng.normal(0.0, 0.025, x.shape).astype(np.float32)
    x[:, cont_mask] += noise[:, cont_mask]

    # 4. Directional feature dropout (40%): ensures robustness on front/rear/stationary camera views
    if rng.random() < 0.40:
        x[:, list(DIR_FEAT_IDXS)] = 0.0

    # 4b. Two-handed / medicine-ball throw augmentation (15%): narrows dominant vs non-dominant arm gap
    if rng.random() < 0.15:
        blend = float(rng.uniform(0.55, 0.90))
        x[:, 13] = x[:, 13] * (1.0 - blend) + x[:, 12] * blend  # ndom_wr_speed -> dom_wr_speed
        x[:, 21] = x[:, 21] * (1.0 - blend) + x[:, 20] * blend  # ndom_wr_elev -> dom_wr_elev
        x[:, 14] *= (1.0 - blend * 0.85)  # wr_speed_asym

    # 5. Audio dropout (20%): ensures robustness on muted videos or --no-audio
    if rng.random() < 0.20:
        x[:, list(AUDIO_FEAT_IDXS)] = 0.0

    # 6. Random brief pose dropouts (simulates 2-6 frame MediaPipe dropouts during pivots)
    if rng.random() < 0.35 and t > 20:
        n_drops = int(rng.integers(1, 5))
        for _ in range(n_drops):
            d_len = int(rng.integers(2, 7))
            d_start = int(rng.integers(0, max(1, t - d_len)))
            x[d_start : d_start + d_len, list(POSE_FEAT_IDXS)] = 0.0

    return x, y_rel, y_act, w_rel, w_act


def _bce_loss_and_grad(
    logits: np.ndarray,
    y_rel: np.ndarray,
    y_act: np.ndarray,
    w_rel: np.ndarray,
    w_act: np.ndarray,
    rel_loss_weight: float = 1.6,
) -> tuple[float, np.ndarray]:
    """Weighted binary cross-entropy loss & dlogits for dual-head TCN."""
    targets = np.stack([y_rel, y_act], axis=1)
    weights = np.stack([w_rel * rel_loss_weight, w_act], axis=1)

    # Numerically stable BCE: max(z, 0) - z*y + log(1 + exp(-|z|))
    loss_mat = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    denom = max(1.0, float(np.sum(weights)))
    loss = float(np.sum(loss_mat * weights) / denom)

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    dlogits = ((probs - targets) * weights / denom).astype(np.float32)
    return loss, dlogits


def evaluate_predictions(
    samples: list[LabeledSample],
    preds_by_stem: dict[str, tuple[np.ndarray, np.ndarray]],
    slice_opts: Optional[SliceOptions] = None,
    use_model_version: str = "tcn_v1",
    strict_release_tol_s: float = 0.65,
) -> dict:
    """Run actual slice_throws() on predictions and compute strict release + overlap metrics."""
    opts = slice_opts or SliceOptions(exclude_gesture_from_clip=False)

    tp = 0
    fp = 0
    fn = 0
    strict_tp = 0
    strict_fp = 0
    strict_fn = 0
    walk_back_fp = 0
    non_throw_fp = 0
    start_cutoffs: list[float] = []
    end_cutoffs: list[float] = []
    walkback_leaks: list[float] = []
    ious: list[float] = []
    per_video: list[dict] = []

    for s in samples:
        rel_p, act_p = preds_by_stem[s.stem]
        # Mirror production pose-coverage gating (low-pose videos fall back to heuristic)
        eff_model_ver = use_model_version if s.pose_detected_ratio >= 0.15 else ""
        dt = float(np.median(np.diff(s.times))) if s.times.size > 1 else 1.0 / s.analysis_fps
        rel_sm = smooth_1d(rel_p, max(1, int(round(0.06 / max(dt, 1e-3)))))
        sig = TimelineSignals(
            times=s.times.tolist(),
            throw_score=np.clip(rel_sm, 0.0, 1.0).tolist(),
            activity_score=np.clip(act_p, 0.0, 1.0).tolist() if eff_model_ver else [],
            pose_score=s.pose_score.tolist(),
            motion_score=s.motion_score.tolist(),
            audio_score=s.audio_score.tolist(),
            gesture_scores={},
            pose_detected_ratio=s.pose_detected_ratio,
            effective_backend="eval",
            model_version=eff_model_ver,
            analysis_fps=s.analysis_fps,
        )
        clips = slice_throws(sig, s.duration, opts)

        # 1. Strict release-time 1-to-1 matching (|peak - gt_release| <= strict_release_tol_s)
        s_matched_gt: set[int] = set()
        s_matched_pred: set[int] = set()
        s_pairs: list[tuple[int, int, float]] = []
        for gi, gt in enumerate(s.throws):
            gt_rel = float(gt["release_time"])
            for pi, c in enumerate(clips):
                dist = abs(c.peak_time - gt_rel)
                if dist <= strict_release_tol_s:
                    s_pairs.append((gi, pi, dist))
        s_pairs.sort(key=lambda x: x[2])
        v_strict_tp = 0
        for gi, pi, _ in s_pairs:
            if gi in s_matched_gt or pi in s_matched_pred:
                continue
            s_matched_gt.add(gi)
            s_matched_pred.add(pi)
            v_strict_tp += 1
        strict_tp += v_strict_tp
        strict_fp += len(clips) - v_strict_tp
        strict_fn += len(s.throws) - v_strict_tp

        # 2. Interval-overlap matching for boundary IoU / cutoff diagnostics
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        pairs: list[tuple[int, int, float]] = []
        for gi, gt in enumerate(s.throws):
            gt_st, gt_rel, gt_en = float(gt["start_time"]), float(gt["release_time"]), float(gt["end_time"])
            for pi, c in enumerate(clips):
                dist = abs(c.peak_time - gt_rel)
                if dist <= 1.4 or (gt_st - 0.3 <= c.peak_time <= gt_en + 0.3):
                    pairs.append((gi, pi, dist))
        pairs.sort(key=lambda x: x[2])

        v_tp = 0
        for gi, pi, _ in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            v_tp += 1

            gt = s.throws[gi]
            c = clips[pi]
            gt_st, gt_en = float(gt["start_time"]), float(gt["end_time"])
            start_cutoffs.append(max(0.0, c.start_time - gt_st))
            end_cutoffs.append(max(0.0, gt_en - c.end_time))

            inter = max(0.0, min(c.end_time, gt_en) - max(c.start_time, gt_st))
            union = max(1e-6, max(c.end_time, gt_en) - min(c.start_time, gt_st))
            ious.append(inter / union)

            wb_leak = 0.0
            for nt in s.non_throws:
                if nt.get("kind") == "walk_back":
                    wb_st, wb_en = float(nt["start_time"]), float(nt["end_time"])
                    wb_leak += max(0.0, min(c.end_time, wb_en) - max(c.start_time, wb_st))
            walkback_leaks.append(wb_leak)

        v_fp = len(clips) - v_tp
        v_fn = len(s.throws) - v_tp
        v_wb_fp = 0
        for pi, c in enumerate(clips):
            if pi in matched_pred:
                continue
            for nt in s.non_throws:
                if float(nt["start_time"]) - 0.25 <= c.peak_time <= float(nt["end_time"]) + 0.25:
                    non_throw_fp += 1
                    if nt.get("kind") == "walk_back":
                        walk_back_fp += 1
                        v_wb_fp += 1
                    break

        tp += v_tp
        fp += v_fp
        fn += v_fn
        per_video.append(
            {
                "stem": s.stem,
                "gt": len(s.throws),
                "pred": len(clips),
                "tp": v_tp,
                "strict_tp": v_strict_tp,
                "fp": v_fp,
                "fn": v_fn,
                "wb_fp": v_wb_fp,
            }
        )

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)

    s_prec = strict_tp / max(1, strict_tp + strict_fp)
    s_rec = strict_tp / max(1, strict_tp + strict_fn)
    s_f1 = 2 * s_prec * s_rec / max(1e-6, s_prec + s_rec)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "strict_release_f1": round(s_f1, 4),
        "strict_release_precision": round(s_prec, 4),
        "strict_release_recall": round(s_rec, 4),
        "walk_back_fp": walk_back_fp,
        "non_throw_fp": non_throw_fp,
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "mean_start_cutoff_s": round(float(np.mean(start_cutoffs)) if start_cutoffs else 0.0, 3),
        "p90_start_cutoff_s": round(float(np.percentile(start_cutoffs, 90)) if start_cutoffs else 0.0, 3),
        "mean_end_cutoff_s": round(float(np.mean(end_cutoffs)) if end_cutoffs else 0.0, 3),
        "mean_walkback_leak_s": round(float(np.mean(walkback_leaks)) if walkback_leaks else 0.0, 3),
        "per_video": per_video,
    }


def train_tcn(
    train_samples: list[LabeledSample],
    val_samples: list[LabeledSample],
    epochs: int = 180,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-3,
    dropout_p: float = 0.15,
    channels: int = 48,
    seed: int = 42,
    verbose: bool = True,
    return_best_epoch: bool = False,
):
    """Train ThrowTCN with AdamW + cosine LR schedule + early selection on validation loss/strict F1."""
    if not train_samples:
        raise ValueError("train_samples must not be empty")
    schema_ver = train_samples[0].feature_schema_version
    train_fps = float(train_samples[0].analysis_fps)
    model_ver = "tcn_v2" if schema_ver != FEATURE_SCHEMA_V1 else "tcn_v1"
    cfg = TCNConfig(
        in_dim=FEATURE_DIM,
        channels=channels,
        kernel_size=5,
        dilations=(1, 2, 4, 8, 16, 32),
        version=model_ver,
        training_fps=train_fps,
        feature_schema_version=schema_ver,
    )
    model = ThrowTCN(config=cfg, seed=seed)

    # Fit feature standardization strictly on train_samples (zero val leakage!)
    all_train_x = np.concatenate([s.features for s in train_samples], axis=0)
    model.feat_mean = np.mean(all_train_x, axis=0).astype(np.float32)
    model.feat_std = np.maximum(0.05, np.std(all_train_x, axis=0)).astype(np.float32)

    rng = np.random.default_rng(seed)

    m_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_score = -1e9
    best_epoch = epochs
    best_params = {k: v.copy() for k, v in model.params.items()}

    for ep in range(1, epochs + 1):
        if ep <= 10:
            cur_lr = lr * (ep / 10.0)
        else:
            prog = (ep - 10) / max(1, epochs - 10)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        order = rng.permutation(len(train_samples))
        ep_loss = 0.0

        batch_size = 2
        for b0 in range(0, len(order), batch_size):
            batch_idxs = order[b0 : b0 + batch_size]
            acc_grads = {k: np.zeros_like(v) for k, v in model.params.items()}
            b_loss = 0.0
            for idx in batch_idxs:
                s = train_samples[int(idx)]
                x_aug, y_r, y_a, w_r, w_a = _augment_sequence(s, rng)
                logits, cache = model.forward_logits(
                    x_aug, dropout_p=dropout_p, rng=rng, return_cache=True
                )
                loss, dlogits = _bce_loss_and_grad(logits, y_r, y_a, w_r, w_a)
                grads = model.backward(dlogits, cache)
                b_loss += loss
                for k in acc_grads:
                    acc_grads[k] += grads[k]

            inv_b = 1.0 / float(len(batch_idxs))
            ep_loss += b_loss * inv_b

            total_norm = math.sqrt(
                sum(float(np.sum((g * inv_b) ** 2)) for g in acc_grads.values()) + 1e-12
            )
            clip_coef = min(1.0, 3.0 / total_norm)

            step += 1
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for k, p in model.params.items():
                g = acc_grads[k] * (inv_b * clip_coef)
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                m_hat = m_state[k] / bc1
                v_hat = v_state[k] / bc2
                if k.endswith("_w") or k.endswith("_w1") or k.endswith("_w2"):
                    p *= 1.0 - cur_lr * weight_decay
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        if val_samples and (ep % 10 == 0 or ep == epochs):
            val_loss = 0.0
            val_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for vs in val_samples:
                logits = model.forward_logits(vs.features, dropout_p=0.0, return_cache=False)
                vl, _ = _bce_loss_and_grad(
                    logits, vs.y_release, vs.y_activity, vs.w_release, vs.w_activity
                )
                val_loss += vl
                rp, ap = model.predict(vs.features, times=vs.times)
                val_preds[vs.stem] = (rp, ap)
            val_loss /= len(val_samples)
            metrics = evaluate_predictions(val_samples, val_preds, use_model_version=model_ver)
            sel_score = (
                metrics["strict_release_f1"] * 2.0
                + metrics["mean_iou"] * 0.8
                - val_loss * 1.5
                - metrics["walk_back_fp"] * 0.12
            )
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = ep
                best_params = {k: v.copy() for k, v in model.params.items()}
            if verbose and (ep % 30 == 0 or ep == epochs):
                print(
                    f"  ep {ep:3d}/{epochs} tr_loss={ep_loss / max(1, math.ceil(len(order)/batch_size)):.4f} "
                    f"val_loss={val_loss:.4f} strict_F1={metrics['strict_release_f1']:.3f} "
                    f"overlap_F1={metrics['f1']:.3f} wb_fp={metrics['walk_back_fp']} "
                    f"IoU={metrics['mean_iou']:.3f} cut_st={metrics['mean_start_cutoff_s']:.2f}s",
                    flush=True,
                )

    if val_samples:
        model.params = best_params
    if return_best_epoch:
        return model, best_epoch
    return model


def compute_old_heuristic_preds(samples: list[LabeledSample]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Simulate the original pre-refactor hybrid heuristic (including the missing-pose motion floor)."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in samples:
        combined = 0.56 * s.pose_score + 0.32 * s.motion_score + 0.12 * s.audio_score
        mot_floor = 0.56 * s.motion_score + 0.16 * s.audio_score
        synergy = np.sqrt(np.maximum(0.0, s.pose_score * s.motion_score)) * 0.22
        allow_floor = s.missing_pose_mask | (s.pose_score >= 0.25)
        raw = np.clip(np.where(allow_floor, np.maximum(combined + synergy, mot_floor), combined + synergy), 0.0, 1.0)
        mx = float(np.max(raw))
        if mx > 0.35:
            raw = np.clip(raw / max(0.85, mx), 0.0, 1.0)
        out[s.stem] = (raw.astype(np.float32), np.zeros_like(raw, dtype=np.float32))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate ThrowTCN recognition model.")
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--out-weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--channels", type=int, default=48)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.folds < 2:
        raise SystemExit(f"--folds must be >= 2, got {args.folds}")
    if args.epochs < 1:
        raise SystemExit(f"--epochs must be >= 1, got {args.epochs}")

    t0 = time.perf_counter()
    samples = load_dataset(args.labels_dir, args.features_dir)
    if len(samples) < 4:
        raise SystemExit(f"Need at least 4 labeled videos to train/validate; found {len(samples)}")

    unique_dates = sorted({s.date_group for s in samples})
    if len(unique_dates) < 2:
        raise SystemExit(
            f"Need at least 2 distinct session/date groups for grouped CV; found {unique_dates}. "
            "Set explicit 'session_group' or 'date' in label JSON files."
        )

    total_throws = sum(len(s.throws) for s in samples)
    total_wb = sum(sum(1 for nt in s.non_throws if nt.get("kind") == "walk_back") for s in samples)
    print(
        f"Loaded {len(samples)} videos | {len(unique_dates)} groups | "
        f"{total_throws} throws | {total_wb} walk-back intervals | "
        f"schema={samples[0].feature_schema_version} fps={samples[0].analysis_fps:.2f}",
        flush=True,
    )

    # 1. Evaluate old baseline on all videos
    base_preds = compute_old_heuristic_preds(samples)
    base_metrics = evaluate_predictions(samples, base_preds, use_model_version="")
    print("\n=== OLD HEURISTIC BASELINE (all videos) ===", flush=True)
    print(json.dumps({k: v for k, v in base_metrics.items() if k != "per_video"}, indent=2), flush=True)

    # 2. Nested Date-Grouped K-Fold Out-of-Fold Cross-Validation
    #    Inner validation group selects checkpoints; outer test fold stays strictly untouched!
    n_folds = min(args.folds, len(unique_dates))
    date_to_fold = {d: i % n_folds for i, d in enumerate(unique_dates)}
    print(f"\n=== RUNNING {n_folds}-FOLD NESTED DATE-GROUPED CROSS-VALIDATION ===", flush=True)
    oof_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    selected_epochs: list[int] = []
    for fold in range(n_folds):
        outer_val = [s for s in samples if date_to_fold[s.date_group] == fold]
        outer_tr = [s for s in samples if date_to_fold[s.date_group] != fold]
        inner_groups = sorted({s.date_group for s in outer_tr})
        if len(inner_groups) >= 2:
            inner_val_group = inner_groups[fold % len(inner_groups)]
            inner_val = [s for s in outer_tr if s.date_group == inner_val_group]
            inner_tr = [s for s in outer_tr if s.date_group != inner_val_group]
        else:
            inner_tr, inner_val = outer_tr, []
        print(
            f"\n[Fold {fold + 1}/{n_folds}] inner_train={len(inner_tr)} inner_val={len(inner_val)} "
            f"outer_test={[s.stem for s in outer_val]}",
            flush=True,
        )
        fold_model, best_ep = train_tcn(
            inner_tr,
            inner_val,
            epochs=args.epochs,
            channels=args.channels,
            seed=args.seed + fold,
            verbose=True,
            return_best_epoch=True,
        )
        selected_epochs.append(best_ep)
        for vs in outer_val:
            oof_preds[vs.stem] = fold_model.predict(vs.features, times=vs.times)

    eval_ver = "tcn_v2" if samples[0].feature_schema_version != FEATURE_SCHEMA_V1 else "tcn_v1"
    oof_metrics = evaluate_predictions(samples, oof_preds, use_model_version=eval_ver)
    print("\n=== STRICT NESTED OUT-OF-FOLD (UNSEEN SESSIONS) ThrowTCN RESULTS ===", flush=True)
    print(json.dumps({k: v for k, v in oof_metrics.items() if k != "per_video"}, indent=2), flush=True)
    print("\nPer-video comparison (Old Baseline vs OOF ThrowTCN):", flush=True)
    base_pv = {d["stem"]: d for d in base_metrics["per_video"]}
    for d in oof_metrics["per_video"]:
        b = base_pv[d["stem"]]
        print(
            f"  {d['stem']:22s} GT={d['gt']:2d} | "
            f"OLD: pred={b['pred']:2d} TP={b['tp']:2d} strictTP={b['strict_tp']:2d} FP={b['fp']:2d} wbFP={b['wb_fp']:2d} | "
            f"TCN: pred={d['pred']:2d} TP={d['tp']:2d} strictTP={d['strict_tp']:2d} FP={d['fp']:2d} wbFP={d['wb_fp']:2d}",
            flush=True,
        )

    # 3. Train final production model using the median CV-validated epoch budget
    prod_epochs = max(10, int(round(float(np.median(selected_epochs))))) if selected_epochs else args.epochs
    print(
        f"\n=== TRAINING FINAL PRODUCTION MODEL ON FULL DATASET (epochs={prod_epochs}, CV epochs={selected_epochs}) ===",
        flush=True,
    )
    prod_model = train_tcn(
        samples,
        [],
        epochs=prod_epochs,
        channels=args.channels,
        seed=args.seed + 100,
        verbose=False,
    )
    prod_model.save_npz(args.out_weights)
    print(
        f"\nSaved production weights to {args.out_weights} "
        f"({args.out_weights.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
