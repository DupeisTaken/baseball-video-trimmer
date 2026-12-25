from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from throwtrim.models import SliceOptions, TimelineSignals
from throwtrim.recognition.audio import AudioSignals
from throwtrim.recognition.features import FEATURE_DIM, extract_frame_features
from throwtrim.recognition.model import TCNConfig, ThrowTCN
from throwtrim.recognition.pose import PoseFrame, interpolate_short_gaps
from throwtrim.slicer import slice_throws


def _make_pose_frame(cx: float, cy: float, r_wr_x: float, r_wr_y: float, torso_h: float = 0.22) -> PoseFrame:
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
        confidence=0.92,
        interpolated=False,
    )


def _mirror_pose_frame(pf: PoseFrame) -> PoseFrame:
    def mx(pt: tuple[float, float]) -> tuple[float, float]:
        return (1.0 - pt[0], pt[1])

    # Mirror x AND swap left/right anatomical sides (simulates throwing right-to-left vs left-to-right)
    return PoseFrame(
        cx=1.0 - pf.cx,
        cy=pf.cy,
        torso_h=pf.torso_h,
        shoulder_w=pf.shoulder_w,
        hip_w=pf.hip_w,
        mid_sh_x=1.0 - pf.mid_sh_x,
        mid_sh_y=pf.mid_sh_y,
        mid_hp_x=1.0 - pf.mid_hp_x,
        mid_hp_y=pf.mid_hp_y,
        nose_y=pf.nose_y,
        l_sh=mx(pf.r_sh),
        r_sh=mx(pf.l_sh),
        l_el=mx(pf.r_el),
        r_el=mx(pf.l_el),
        l_wr=mx(pf.r_wr),
        r_wr=mx(pf.l_wr),
        l_hp=mx(pf.r_hp),
        r_hp=mx(pf.l_hp),
        l_kn=mx(pf.r_kn),
        r_kn=mx(pf.l_kn),
        l_an=mx(pf.r_an),
        r_an=mx(pf.l_an),
        lower_body_vis=pf.lower_body_vis,
        min_x=1.0 - pf.max_x,
        min_y=pf.min_y,
        max_x=1.0 - pf.min_x,
        max_y=pf.max_y,
        confidence=pf.confidence,
        interpolated=pf.interpolated,
    )


def test_tcn_gradient_check_and_npz_roundtrip(tmp_path: Path):
    rng = np.random.default_rng(123)
    cfg = TCNConfig(in_dim=8, channels=6, kernel_size=3, dilations=(1, 2, 4), version="test_v1")
    model = ThrowTCN(config=cfg, seed=7)
    x = rng.normal(0.0, 1.0, (24, 8)).astype(np.float32)
    target = rng.uniform(0.0, 1.0, (24, 2)).astype(np.float32)

    logits, cache = model.forward_logits(x, return_cache=True)
    probs = 1.0 / (1.0 + np.exp(-logits))
    dlogits = ((probs - target) / logits.size).astype(np.float32)
    grads = model.backward(dlogits, cache)

    eps = 5e-3
    for name in ("stem_w", "stem_ln_g", "b0_w1", "b1_w2", "b2_ln_g", "head_w", "head_b"):
        p = model.params[name]
        orig = float(p.flat[0])
        p.flat[0] = orig + eps
        l1 = model.forward_logits(x).astype(np.float64)
        loss1 = float(np.mean(np.maximum(l1, 0) - l1 * target + np.log1p(np.exp(-np.abs(l1)))))
        p.flat[0] = orig - eps
        l2 = model.forward_logits(x).astype(np.float64)
        loss2 = float(np.mean(np.maximum(l2, 0) - l2 * target + np.log1p(np.exp(-np.abs(l2)))))
        p.flat[0] = orig
        num_g = (loss1 - loss2) / (2.0 * eps)
        ana_g = float(grads[name].flat[0])
        abs_err = abs(num_g - ana_g)
        rel = abs_err / max(1e-5, abs(num_g) + abs(ana_g))
        assert abs_err < 1e-4 or rel < 1e-2, f"Gradient mismatch on {name}: ana={ana_g} num={num_g} rel={rel}"

    # Save & reload roundtrip
    rel_before, act_before = model.predict(x)
    weights_file = tmp_path / "tcn_test.npz"
    model.save_npz(weights_file)
    reloaded = ThrowTCN.load_npz(weights_file)
    rel_after, act_after = reloaded.predict(x)
    assert np.allclose(rel_before, rel_after, atol=1e-6)
    assert np.allclose(act_before, act_after, atol=1e-6)
    assert reloaded.config.version == "test_v1"


def test_tcn_inference_speed_on_two_minute_sequence():
    model = ThrowTCN(config=TCNConfig(), seed=1)
    x = np.random.default_rng(0).normal(0.0, 1.0, (1800, FEATURE_DIM)).astype(np.float32)
    t0 = time.perf_counter()
    rel, act = model.predict(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rel.shape == (1800,)
    assert act.shape == (1800,)
    assert np.all((rel >= 0.0) & (rel <= 1.0))
    assert np.all((act >= 0.0) & (act <= 1.0))
    assert elapsed_ms < 250.0, f"TCN inference took {elapsed_ms:.1f}ms (expected < 250ms)"


def test_features_mirror_invariance():
    """Left-to-right and right-to-left throwing sequences must produce identical aligned features."""
    n = 45
    times = np.arange(n, dtype=np.float64) / 15.0
    frames_lr: dict[int, PoseFrame] = {}
    frames_rl: dict[int, PoseFrame] = {}

    for i in range(n):
        # Forward stride + explosive right-arm whip around frame 20..25
        cx = 0.35 + 0.004 * i
        whip = max(0.0, 1.0 - abs(i - 22) / 4.0)
        r_wr_x = cx + 0.06 + 0.18 * whip * (1.0 if i >= 22 else -0.6)
        r_wr_y = 0.45 - 0.14 * whip
        pf = _make_pose_frame(cx=cx, cy=0.55, r_wr_x=r_wr_x, r_wr_y=r_wr_y)
        frames_lr[i] = pf
        frames_rl[i] = _mirror_pose_frame(pf)

    zeros = np.zeros(n, dtype=np.float32)
    aud = AudioSignals(zeros, zeros, zeros, zeros, zeros)
    f_lr, p_lr = extract_frame_features(times, frames_lr, zeros, zeros, aud)
    f_rl, p_rl = extract_frame_features(times, frames_rl, zeros, zeros, aud)

    assert f_lr.shape == (n, FEATURE_DIM)
    assert np.allclose(p_lr, p_rl, atol=1e-4)
    assert np.allclose(f_lr, f_rl, atol=1e-3), f"Max diff: {np.max(np.abs(f_lr - f_rl))}"


def test_short_gap_pose_interpolation():
    f0 = _make_pose_frame(cx=0.30, cy=0.50, r_wr_x=0.36, r_wr_y=0.40)
    f3 = _make_pose_frame(cx=0.36, cy=0.50, r_wr_x=0.48, r_wr_y=0.40)
    filled = interpolate_short_gaps({0: f0, 3: f3}, max_gap=3)
    assert set(filled.keys()) == {0, 1, 2, 3}
    assert filled[1].interpolated is True
    assert abs(filled[1].cx - 0.32) < 1e-5
    assert abs(filled[2].cx - 0.34) < 1e-5


def test_ml_activity_slicer_preserves_long_drill_windup_and_excludes_walkback():
    """Verify ML activity_score captures a 6.5s Figure-8 windup without bleeding into walk-back."""
    fps = 15.0
    duration = 30.0
    times = np.arange(0.0, duration, 1.0 / fps, dtype=np.float64)
    n = times.size

    # Throw 1: Figure 8 Rocker starting at 4.0s, releasing at 10.5s, follow-through ending at 12.0s
    # Walk-back happens 12.5s..17.5s (activity = 0.05, release = 0.02)
    # Throw 2: Quick roll-in starting at 19.0s, releasing at 22.0s, ending at 23.3s
    rel = np.full(n, 0.02, dtype=np.float32)
    rel += 0.94 * np.exp(-0.5 * ((times - 10.5) / 0.22) ** 2)
    rel += 0.91 * np.exp(-0.5 * ((times - 22.0) / 0.22) ** 2)
    rel = np.clip(rel, 0.0, 1.0)

    act = np.full(n, 0.04, dtype=np.float32)
    act[(times >= 4.0) & (times <= 12.0)] = 0.88
    act[(times >= 19.0) & (times <= 23.3)] = 0.86

    sig = TimelineSignals(
        times=times.tolist(),
        throw_score=rel.tolist(),
        activity_score=act.tolist(),
        pose_score=rel.tolist(),
        motion_score=rel.tolist(),
        audio_score=(rel * 0.5).tolist(),
        gesture_scores={},
        pose_detected_ratio=0.92,
        effective_backend="hybrid_ml (tcn_v1)",
        model_version="tcn_v1",
        analysis_fps=fps,
    )

    full = slice_throws(sig, duration, SliceOptions(tightness="full_motion", pre_pad=0.3, post_pad=0.3))
    tight = slice_throws(sig, duration, SliceOptions(tightness="tight_mechanics", pre_pad=0.0, post_pad=0.0))
    flight = slice_throws(sig, duration, SliceOptions(tightness="include_flight", pre_pad=0.0, post_pad=0.0))

    assert len(full) == 2
    # Full motion MUST capture the entire 6.5s Figure 8 windup starting at 4.0s!
    assert full[0].start_time <= 4.1, f"Drill windup cut off: start={full[0].start_time}"
    assert full[0].end_time <= 12.6, f"Clip leaked into walk-back: end={full[0].end_time}"
    # Tightness ordering holds with ML activity_score too
    full_nopad = slice_throws(sig, duration, SliceOptions(tightness="full_motion", pre_pad=0.0, post_pad=0.0))
    assert (tight[0].end_time - tight[0].start_time) < (full_nopad[0].end_time - full_nopad[0].start_time)
    assert (full_nopad[0].end_time - full_nopad[0].start_time) < (flight[0].end_time - flight[0].start_time)


def test_zero_and_one_frame_feature_extraction_safe():
    """0-frame and 1-frame videos must never crash np.gradient or produce NaNs."""
    for n in (0, 1):
        times = np.arange(n, dtype=np.float64) / 15.0
        zeros = np.zeros(n, dtype=np.float32)
        aud = AudioSignals(zeros, zeros, zeros, zeros, zeros)
        frames = {0: _make_pose_frame(0.5, 0.5, 0.56, 0.45)} if n == 1 else {}
        feats, pose_s = extract_frame_features(times, frames, zeros, zeros, aud)
        assert feats.shape == (n, FEATURE_DIM)
        assert pose_s.shape == (n,)
        assert np.all(np.isfinite(feats))


def test_load_default_model_env_override_and_missing_not_cached(tmp_path: Path, monkeypatch):
    from throwtrim.recognition.model import load_default_model

    missing = tmp_path / "does_not_exist.npz"
    monkeypatch.setenv("THROWTRIM_MODEL_PATH", str(missing))
    assert load_default_model() is None

    # Create valid weights at that same path — must load immediately (missing None not cached!)
    m = ThrowTCN(config=TCNConfig(version="override_test"), seed=9)
    m.save_npz(missing)
    loaded = load_default_model()
    assert loaded is not None
    assert loaded.config.version == "override_test"


def test_slicer_edge_cases_disjoint_asymmetric_clamp_and_zero_duration():
    fps = 15.0
    times = np.arange(0.0, 15.0, 1.0 / fps, dtype=np.float64)
    n = times.size

    # Two close peaks separated by 0.55s with min_throw_gap=0.50 -> MUST stay disjoint
    rel = np.full(n, 0.02, dtype=np.float32)
    rel += 0.92 * np.exp(-0.5 * ((times - 5.0) / 0.12) ** 2)
    rel += 0.90 * np.exp(-0.5 * ((times - 5.55) / 0.12) ** 2)
    rel = np.clip(rel, 0.0, 1.0)

    sig = TimelineSignals(
        times=times.tolist(),
        throw_score=rel.tolist(),
        pose_score=rel.tolist(),
        motion_score=rel.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={},
        pose_detected_ratio=0.9,
        effective_backend="hybrid",
        analysis_fps=fps,
    )
    clips = slice_throws(sig, 15.0, SliceOptions(min_throw_gap=0.5, min_clip_duration=1.5))
    assert len(clips) == 2
    assert clips[0].end_time <= clips[1].start_time + 1e-6

    # duration=0.0 must fall back to times[-1] and never yield negative duration
    clips_zero_dur = slice_throws(sig, 0.0, SliceOptions(min_throw_gap=2.0))
    assert len(clips_zero_dur) == 1
    assert clips_zero_dur[0].end_time > clips_zero_dur[0].start_time

    # Asymmetric max_clip_duration clamping reallocates unused pre-budget instead of over-chopping
    rel_single = np.full(n, 0.02, dtype=np.float32)
    rel_single += 0.95 * np.exp(-0.5 * ((times - 10.0) / 0.15) ** 2)
    act_single = np.full(n, 0.05, dtype=np.float32)
    act_single[(times >= 9.8) & (times <= 12.6)] = 0.90
    sig_asym = TimelineSignals(
        times=times.tolist(),
        throw_score=rel_single.tolist(),
        activity_score=act_single.tolist(),
        pose_score=rel_single.tolist(),
        motion_score=rel_single.tolist(),
        audio_score=np.zeros(n, dtype=np.float32).tolist(),
        gesture_scores={},
        pose_detected_ratio=0.9,
        effective_backend="hybrid_ml (tcn_v1)",
        model_version="tcn_v1",
        analysis_fps=fps,
    )
    clamped = slice_throws(
        sig_asym,
        15.0,
        SliceOptions(tightness="include_flight", pre_pad=0.0, post_pad=0.0, max_clip_duration=2.5),
    )
    assert len(clamped) == 1
    dur = clamped[0].end_time - clamped[0].start_time
    assert 2.3 <= dur <= 2.55, f"Asymmetric clamp over-chopped clip to {dur:.2f}s"


def test_get_pose_model_path_invalid_variant_no_keyerror():
    from throwtrim.media import get_pose_model_path

    # Must not raise KeyError on unknown variant string
    res = get_pose_model_path(auto_download=False, variant="nonexistent_variant")
    assert res is None or res.exists()
