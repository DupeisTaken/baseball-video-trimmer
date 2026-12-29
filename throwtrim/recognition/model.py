from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from .features import FEATURE_DIM, SUPPORTED_FEATURE_SCHEMAS

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "throw_tcn_v1.npz"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _silu_grad(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return dy * (s * (1.0 + x * (1.0 - s)))


def _layernorm_fwd(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple]:
    """Channel-wise LayerNorm over axis=-1 for x of shape (T, C)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xn = xc * inv_std
    y = xn * gamma + beta
    return y, (xn, inv_std, gamma)


def _layernorm_bwd(
    dy: np.ndarray, cache: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xn, inv_std, gamma = cache
    c = xn.shape[-1]
    dgamma = np.sum(dy * xn, axis=0)
    dbeta = np.sum(dy, axis=0)
    dxn = dy * gamma
    dx = (inv_std / c) * (
        c * dxn - np.sum(dxn, axis=-1, keepdims=True) - xn * np.sum(dxn * xn, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def _conv1d_im2col(x: np.ndarray, kernel_size: int, dilation: int) -> np.ndarray:
    """Build (T, kernel_size * C_in) matrix with replicate-edge padding for 1D dilated conv."""
    t, c = x.shape
    pad = ((kernel_size - 1) // 2) * dilation
    if pad > 0:
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    else:
        xp = x
    cols = np.empty((t, kernel_size, c), dtype=np.float32)
    for k in range(kernel_size):
        start = k * dilation
        cols[:, k, :] = xp[start : start + t, :]
    return cols.reshape(t, kernel_size * c)


def _conv1d_col2im(
    dcols: np.ndarray, t: int, c: int, kernel_size: int, dilation: int
) -> np.ndarray:
    """Exact adjoint of _conv1d_im2col with replicate-edge padding."""
    pad = ((kernel_size - 1) // 2) * dilation
    dxp = np.zeros((t + 2 * pad, c), dtype=np.float32)
    dcols_3d = dcols.reshape(t, kernel_size, c)
    for k in range(kernel_size):
        start = k * dilation
        dxp[start : start + t, :] += dcols_3d[:, k, :]
    if pad > 0:
        # Fold edge-padding gradients back onto boundary elements
        dxp[pad] += np.sum(dxp[:pad], axis=0)
        dxp[pad + t - 1] += np.sum(dxp[pad + t :], axis=0)
        return dxp[pad : pad + t]
    return dxp


@dataclass
class TCNConfig:
    in_dim: int = FEATURE_DIM
    channels: int = 48
    kernel_size: int = 5
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    version: str = "tcn_v1"
    training_fps: float = 15.0
    feature_schema_version: str = "v1"


class ThrowTCN:
    """Pure-NumPy Multi-Scale Residual Dilated 1D Temporal Convolutional Network.

    Outputs two per-frame probability curves in [0, 1]:
      - release_prob(t): probability that frame t is an actual throw release peak
      - activity_prob(t): probability that frame t is inside an active throw/drill interval
        (from windup/Figure-8/rocker/roll-in initiation through follow-through, excluding walk-back)

    Receptive field with dilations=(1, 2, 4, 8, 16, 32), k=5 at 15fps is 255 frames (~17.0s).
    Inference on a 2-minute 15fps video takes ~15ms on CPU in pure NumPy.
    """

    def __init__(
        self,
        config: Optional[TCNConfig] = None,
        seed: int = 42,
    ) -> None:
        self.config = config or TCNConfig()
        if self.config.kernel_size < 1 or self.config.kernel_size % 2 == 0:
            raise ValueError(f"TCN kernel_size must be a positive odd integer, got {self.config.kernel_size}")
        rng = np.random.default_rng(seed)
        c = self.config.channels
        k = self.config.kernel_size

        self.feat_mean = np.zeros(self.config.in_dim, dtype=np.float32)
        self.feat_std = np.ones(self.config.in_dim, dtype=np.float32)

        self.params: dict[str, np.ndarray] = {}

        # Stem: Conv1D(in_dim -> c, k=3, d=1) + LayerNorm
        self.params["stem_w"] = (
            rng.normal(0.0, np.sqrt(2.0 / (3 * self.config.in_dim)), (3 * self.config.in_dim, c))
            .astype(np.float32)
        )
        self.params["stem_b"] = np.zeros(c, dtype=np.float32)
        self.params["stem_ln_g"] = np.ones(c, dtype=np.float32)
        self.params["stem_ln_b"] = np.zeros(c, dtype=np.float32)

        # Residual dilated blocks
        for idx, _d in enumerate(self.config.dilations):
            self.params[f"b{idx}_w1"] = (
                rng.normal(0.0, np.sqrt(2.0 / (k * c)), (k * c, c)).astype(np.float32)
            )
            self.params[f"b{idx}_b1"] = np.zeros(c, dtype=np.float32)
            self.params[f"b{idx}_ln_g"] = np.ones(c, dtype=np.float32)
            self.params[f"b{idx}_ln_b"] = np.zeros(c, dtype=np.float32)
            self.params[f"b{idx}_w2"] = (
                rng.normal(0.0, np.sqrt(1.0 / c) * 0.5, (c, c)).astype(np.float32)
            )
            self.params[f"b{idx}_b2"] = np.zeros(c, dtype=np.float32)

        # Output head: Conv1D(c -> 2, k=1) -> [release_logit, activity_logit]
        self.params["head_w"] = rng.normal(0.0, np.sqrt(1.0 / c), (c, 2)).astype(np.float32)
        self.params["head_b"] = np.array([-2.2, -1.0], dtype=np.float32)

    def normalize(self, features: np.ndarray) -> np.ndarray:
        x = (features.astype(np.float32) - self.feat_mean) / np.maximum(self.feat_std, 1e-4)
        return np.clip(x, -6.0, 6.0)

    def forward_logits(
        self,
        features: np.ndarray,
        dropout_p: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        return_cache: bool = False,
    ):
        """Run forward pass returning logits of shape (T, 2)."""
        x0 = self.normalize(features)
        t = x0.shape[0]
        if t == 0:
            empty = np.zeros((0, 2), dtype=np.float32)
            return (empty, {"t": 0}) if return_cache else empty
        c = self.config.channels
        k = self.config.kernel_size
        cache: dict = {"t": t} if return_cache else {}

        # Stem
        stem_cols = _conv1d_im2col(x0, 3, 1)
        h = stem_cols @ self.params["stem_w"] + self.params["stem_b"]
        h_ln, stem_ln_cache = _layernorm_fwd(h, self.params["stem_ln_g"], self.params["stem_ln_b"])
        h_act = _silu(h_ln)

        if return_cache:
            cache["stem"] = (stem_cols, h_ln, stem_ln_cache)

        cur = h_act
        block_caches = []
        for idx, d in enumerate(self.config.dilations):
            cols = _conv1d_im2col(cur, k, d)
            z1 = cols @ self.params[f"b{idx}_w1"] + self.params[f"b{idx}_b1"]
            z1_ln, ln_cache = _layernorm_fwd(
                z1, self.params[f"b{idx}_ln_g"], self.params[f"b{idx}_ln_b"]
            )
            a1 = _silu(z1_ln)

            if dropout_p > 0.0 and rng is not None:
                mask = (rng.random(a1.shape) >= dropout_p).astype(np.float32) / (1.0 - dropout_p)
                a1_drop = a1 * mask
            else:
                mask = None
                a1_drop = a1

            z2 = a1_drop @ self.params[f"b{idx}_w2"] + self.params[f"b{idx}_b2"]
            nxt = cur + z2

            if return_cache:
                block_caches.append((cols, z1_ln, ln_cache, mask, a1_drop))
            cur = nxt

        logits = cur @ self.params["head_w"] + self.params["head_b"]
        if return_cache:
            cache["blocks"] = block_caches
            cache["pre_head"] = cur
            return logits, cache
        return logits

    def backward(self, dlogits: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        """Exact analytical backpropagation returning gradients for every parameter."""
        t = cache["t"]
        c = self.config.channels
        k = self.config.kernel_size
        grads: dict[str, np.ndarray] = {}

        pre_head = cache["pre_head"]
        grads["head_w"] = (pre_head.T @ dlogits).astype(np.float32)
        grads["head_b"] = np.sum(dlogits, axis=0).astype(np.float32)
        dcur = (dlogits @ self.params["head_w"].T).astype(np.float32)

        block_caches = cache["blocks"]
        for idx in range(len(self.config.dilations) - 1, -1, -1):
            d = self.config.dilations[idx]
            cols, z1_ln, ln_cache, mask, a1_drop = block_caches[idx]

            # Residual branch: nxt = cur + z2
            dz2 = dcur
            grads[f"b{idx}_w2"] = (a1_drop.T @ dz2).astype(np.float32)
            grads[f"b{idx}_b2"] = np.sum(dz2, axis=0).astype(np.float32)
            da1 = (dz2 @ self.params[f"b{idx}_w2"].T).astype(np.float32)
            if mask is not None:
                da1 = da1 * mask

            dz1_ln = _silu_grad(z1_ln, da1)
            dz1, dg, db = _layernorm_bwd(dz1_ln, ln_cache)
            grads[f"b{idx}_ln_g"] = dg.astype(np.float32)
            grads[f"b{idx}_ln_b"] = db.astype(np.float32)

            grads[f"b{idx}_w1"] = (cols.T @ dz1).astype(np.float32)
            grads[f"b{idx}_b1"] = np.sum(dz1, axis=0).astype(np.float32)
            dcols = (dz1 @ self.params[f"b{idx}_w1"].T).astype(np.float32)
            dprev_branch = _conv1d_col2im(dcols, t, c, k, d)
            dcur = dcur + dprev_branch

        # Stem
        stem_cols, h_ln, stem_ln_cache = cache["stem"]
        dh_ln = _silu_grad(h_ln, dcur)
        dh, dg, db = _layernorm_bwd(dh_ln, stem_ln_cache)
        grads["stem_ln_g"] = dg.astype(np.float32)
        grads["stem_ln_b"] = db.astype(np.float32)
        grads["stem_w"] = (stem_cols.T @ dh).astype(np.float32)
        grads["stem_b"] = np.sum(dh, axis=0).astype(np.float32)

        return grads

    def predict(
        self,
        features: np.ndarray,
        times: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (release_prob, activity_prob) float32 arrays of shape (T,).

        When `times` is provided and the source cadence differs materially from
        `self.config.training_fps`, resamples features onto the model's native cadence
        before dilated convolutions and maps probabilities back to `times`.
        """
        n = features.shape[0]
        if n == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty

        if times is not None and times.size == n and n >= 4:
            dt_src = float(np.median(np.diff(times)))
            target_fps = float(self.config.training_fps or 15.0)
            if dt_src > 1e-4 and target_fps > 0.0:
                src_fps = 1.0 / dt_src
                if abs(src_fps - target_fps) / target_fps > 0.04:
                    t0 = float(times[0])
                    t1 = float(times[-1])
                    n_target = max(4, int(round((t1 - t0) * target_fps)) + 1)
                    target_times = np.linspace(t0, t1, n_target, dtype=np.float64)
                    # Interpolate continuous features; nearest-neighbor for binary flags (0, 26)
                    resampled = np.empty((n_target, features.shape[1]), dtype=np.float32)
                    nearest_idx = np.clip(
                        np.round(np.interp(target_times, times, np.arange(n))).astype(np.int32),
                        0,
                        n - 1,
                    )
                    for col in range(features.shape[1]):
                        if col in (0, 26):
                            resampled[:, col] = features[nearest_idx, col]
                        else:
                            resampled[:, col] = np.interp(target_times, times, features[:, col])
                    logits = self.forward_logits(resampled, dropout_p=0.0, return_cache=False)
                    probs_rs = _sigmoid(logits).astype(np.float32)
                    rel_out = np.interp(times, target_times, probs_rs[:, 0]).astype(np.float32)
                    act_out = np.interp(times, target_times, probs_rs[:, 1]).astype(np.float32)
                    return rel_out, act_out

        logits = self.forward_logits(features, dropout_p=0.0, return_cache=False)
        probs = _sigmoid(logits).astype(np.float32)
        return probs[:, 0], probs[:, 1]

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "meta_in_dim": np.array([self.config.in_dim], dtype=np.int32),
            "meta_channels": np.array([self.config.channels], dtype=np.int32),
            "meta_kernel_size": np.array([self.config.kernel_size], dtype=np.int32),
            "meta_dilations": np.array(self.config.dilations, dtype=np.int32),
            "meta_version": np.array([self.config.version]),
            "meta_training_fps": np.array([self.config.training_fps], dtype=np.float32),
            "meta_feature_schema_version": np.array([self.config.feature_schema_version]),
            "feat_mean": self.feat_mean.astype(np.float32),
            "feat_std": self.feat_std.astype(np.float32),
        }
        for k, v in self.params.items():
            payload[f"p_{k}"] = v.astype(np.float32)
        np.savez_compressed(str(path), **payload)

    @classmethod
    def load_npz(cls, path: Path) -> "ThrowTCN":
        with np.load(str(path), allow_pickle=False) as data:
            training_fps = (
                float(data["meta_training_fps"][0])
                if "meta_training_fps" in data
                else 15.0
            )
            schema_ver = (
                str(data["meta_feature_schema_version"][0])
                if "meta_feature_schema_version" in data
                else "v1"
            )
            cfg = TCNConfig(
                in_dim=int(data["meta_in_dim"][0]),
                channels=int(data["meta_channels"][0]),
                kernel_size=int(data["meta_kernel_size"][0]),
                dilations=tuple(int(d) for d in data["meta_dilations"]),
                version=str(data["meta_version"][0]),
                training_fps=training_fps,
                feature_schema_version=schema_ver,
            )
            model = cls(config=cfg)
            model.feat_mean = data["feat_mean"].astype(np.float32)
            model.feat_std = data["feat_std"].astype(np.float32)
            for k in list(model.params.keys()):
                model.params[k] = data[f"p_{k}"].astype(np.float32)
        return model


@lru_cache(maxsize=4)
def _load_cached_model(resolved_path: str, mtime_ns: int) -> ThrowTCN:
    _ = mtime_ns  # part of cache key so updated weights invalidate cleanly
    return ThrowTCN.load_npz(Path(resolved_path))


def load_default_model(
    weights_path: Optional[str] = None,
    expected_schema_version: Optional[str] = None,
) -> Optional[ThrowTCN]:
    """Load the trained ThrowTCN weights if available on disk.

    Resolves THROWTRIM_MODEL_PATH outside the cache and keys on (path, mtime_ns)
    so environment overrides and retrained weights take effect immediately without
    caching missing-file `None` results. Validates feature dimension and schema version.
    """
    env_path = os.environ.get("THROWTRIM_MODEL_PATH", "").strip()
    path = Path(weights_path or env_path or DEFAULT_WEIGHTS_PATH)
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_size < 1024:
        return None
    try:
        model = _load_cached_model(str(path.resolve()), st.st_mtime_ns)
        if model.config.in_dim != FEATURE_DIM:
            return None
        if model.config.feature_schema_version not in SUPPORTED_FEATURE_SCHEMAS:
            return None
        if expected_schema_version and model.config.feature_schema_version != expected_schema_version:
            return None
        return model
    except Exception:
        return None
