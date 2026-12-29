from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..media import iter_audio_chunks
from ..models import VideoInfo
from .frames import smooth_1d


@dataclass
class AudioSignals:
    """Multi-band audio impulse cues aligned to video analysis timestamps."""

    throw_score: np.ndarray  # Combined post-release impact score (glove pop + plyo wall thud)
    glove_pop: np.ndarray  # High-frequency snap/glove-pop score (0.05..0.65s after release)
    wall_thud: np.ndarray  # Low-mid frequency plyo wall / net impact thud (0.05..0.75s after release)
    clap: np.ndarray  # Near-camera sharp hand clap (aligned to frame time)
    local_rms: np.ndarray  # Normalized local RMS envelope


def _stream_audio_hop_rms(
    video: VideoInfo,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream PCM chunks from FFmpeg and compute 10ms-hop multi-band RMS in O(chunk) RAM."""
    sr = sample_rate
    hop = max(64, int(sr * 0.01))  # 10ms
    win = max(128, int(sr * 0.02))  # 20ms
    lp_k = max(3, int(sr / 1200))
    dc_k = max(lp_k + 4, int(sr / 80))

    # Maintain a rolling prefix of dc_k samples for seamless filter continuity across chunks
    history = np.zeros(0, dtype=np.float32)
    pending_start = 0  # sample index of next hop relative to start of `history`
    global_sample_offset = 0  # global sample index corresponding to history[0]

    rms_hp_parts: list[np.ndarray] = []
    rms_full_parts: list[np.ndarray] = []
    rms_lm_parts: list[np.ndarray] = []
    hop_time_parts: list[np.ndarray] = []

    for chunk in iter_audio_chunks(
        video.path,
        sample_rate=sr,
        chunk_samples=sr * 10,
        audio_stream_index=video.audio_stream_index,
    ):
        if chunk.size == 0:
            continue
        buf = np.concatenate((history, chunk)) if history.size > 0 else chunk
        if buf.size < win:
            history = buf
            continue

        # 1. High-pass pre-emphasis
        hp = np.empty_like(buf)
        hp[0] = 0.0
        hp[1:] = buf[1:] - 0.93 * buf[:-1]

        # 2. Low-mid band (~80-1200 Hz) via fast boxcar lowpass minus DC moving average
        csum = np.cumsum(np.insert(buf, 0, 0.0), dtype=np.float64)
        lp = np.zeros_like(buf)
        if buf.size > lp_k:
            lp[lp_k:] = ((csum[lp_k + 1 :] - csum[1 : -lp_k]) / float(lp_k)).astype(np.float32)
        dc = np.zeros_like(buf)
        if buf.size > dc_k:
            dc[dc_k:] = ((csum[dc_k + 1 :] - csum[1 : -dc_k]) / float(dc_k)).astype(np.float32)
        low_mid = lp - dc

        # Compute all complete hops starting at pending_start
        avail = buf.size - pending_start
        if avail >= win:
            n_h = (avail - win) // hop + 1
            s0 = pending_start
            s_end = s0 + (n_h - 1) * hop + win

            sub_hp = np.ascontiguousarray(hp[s0:s_end])
            sub_full = np.ascontiguousarray(buf[s0:s_end])
            sub_lm = np.ascontiguousarray(low_mid[s0:s_end])
            stride_s = sub_full.strides[0]

            w_hp = np.lib.stride_tricks.as_strided(sub_hp, shape=(n_h, win), strides=(hop * stride_s, stride_s))
            w_full = np.lib.stride_tricks.as_strided(sub_full, shape=(n_h, win), strides=(hop * stride_s, stride_s))
            w_lm = np.lib.stride_tricks.as_strided(sub_lm, shape=(n_h, win), strides=(hop * stride_s, stride_s))

            rms_hp_parts.append(np.sqrt(np.mean(w_hp * w_hp, axis=1) + 1e-12).astype(np.float32))
            rms_full_parts.append(np.sqrt(np.mean(w_full * w_full, axis=1) + 1e-12).astype(np.float32))
            rms_lm_parts.append(np.sqrt(np.mean(w_lm * w_lm, axis=1) + 1e-12).astype(np.float32))

            hop_sample_centers = (
                global_sample_offset + s0 + np.arange(n_h, dtype=np.float64) * hop + win * 0.5
            )
            hop_time_parts.append(hop_sample_centers / float(sr))

            next_hop_pos = s0 + n_h * hop
            keep_from = max(0, next_hop_pos - dc_k)
            history = buf[keep_from:].copy()
            global_sample_offset += keep_from
            pending_start = next_hop_pos - keep_from
        else:
            history = buf

    if not rms_hp_parts:
        empty32 = np.zeros(0, dtype=np.float32)
        return empty32, empty32, empty32, np.zeros(0, dtype=np.float64)

    rms_hp = np.concatenate(rms_hp_parts)
    rms_full = np.concatenate(rms_full_parts)
    rms_lm = np.concatenate(rms_lm_parts)
    hop_times = np.concatenate(hop_time_parts)

    # Align audio timeline to video frame 0 when container streams have non-zero start offsets
    av_offset = float(video.audio_start_time) - float(video.video_start_time)
    if abs(av_offset) > 1e-3 and abs(av_offset) < 60.0:
        hop_times = hop_times + av_offset

    return rms_hp, rms_full, rms_lm, hop_times


def compute_audio_signals(
    video: VideoInfo,
    times: np.ndarray,
    use_audio: bool,
) -> AudioSignals:
    """Compute multi-band throwing impact and clap cues aligned to analysis timestamps."""
    n = times.size
    zeros = np.zeros(n, dtype=np.float32)
    if not use_audio or not video.has_audio or n == 0:
        return AudioSignals(
            throw_score=zeros.copy(),
            glove_pop=zeros.copy(),
            wall_thud=zeros.copy(),
            clap=zeros.copy(),
            local_rms=zeros.copy(),
        )

    rms_hp, rms_full, rms_lm, hop_times = _stream_audio_hop_rms(video, sample_rate=16000)
    n_hops = rms_hp.size
    if n_hops < 10:
        return AudioSignals(
            throw_score=zeros.copy(),
            glove_pop=zeros.copy(),
            wall_thud=zeros.copy(),
            clap=zeros.copy(),
            local_rms=zeros.copy(),
        )

    # Local noise floors over +-1.0s
    floor_r = max(5, int(1.0 / 0.01))
    noise_hp = np.zeros(n_hops, dtype=np.float32)
    noise_lm = np.zeros(n_hops, dtype=np.float32)
    step = 10
    for k in range(0, n_hops, step):
        lo = max(0, k - floor_r)
        hi = min(n_hops, k + floor_r + 1)
        noise_hp[k : min(n_hops, k + step)] = float(np.percentile(rms_hp[lo:hi], 40))
        noise_lm[k : min(n_hops, k + step)] = float(np.percentile(rms_lm[lo:hi], 40))
    noise_hp = np.maximum(noise_hp, 0.004)
    noise_lm = np.maximum(noise_lm, 0.005)

    onset_hp = np.maximum(0.0, rms_hp - np.concatenate(([rms_hp[0]], rms_hp[:-1])))
    ratio_hp = rms_hp / noise_hp
    hf_dom = np.clip(rms_hp / np.maximum(rms_full, 1e-5), 0.0, 1.5)

    onset_lm = np.maximum(0.0, rms_lm - np.concatenate(([rms_lm[0]], rms_lm[:-1])))
    ratio_lm = rms_lm / noise_lm

    decay_win = 15  # 150ms
    glove_impulse = np.zeros(n_hops, dtype=np.float32)
    clap_impulse = np.zeros(n_hops, dtype=np.float32)
    thud_impulse = np.zeros(n_hops, dtype=np.float32)

    hp_cands = np.nonzero((ratio_hp >= 2.2) & (rms_hp >= 0.015))[0]
    for k in hp_cands:
        after_lo = min(n_hops, int(k) + 4)
        after_hi = min(n_hops, int(k) + decay_win)
        after_med = float(np.median(rms_hp[after_lo:after_hi])) if after_hi > after_lo else 0.0
        sharpness = float(rms_hp[k]) / max(after_med, float(noise_hp[k]))
        if sharpness >= 1.6:
            base = (
                min(1.0, (float(ratio_hp[k]) - 1.8) / 10.0)
                * min(1.0, (sharpness - 1.2) / 3.0)
                * min(1.0, (float(onset_hp[k]) / max(float(noise_hp[k]), 0.004)) / 2.5 + 0.35)
            )
            glove_impulse[k] = base * min(1.0, 0.45 + 0.55 * float(hf_dom[k]))
            clap_impulse[k] = (
                base
                * float(rms_hp[k])
                * float(np.clip((float(hf_dom[k]) - 0.55) / 0.75, 0.0, 1.4))
            )

    lm_cands = np.nonzero((ratio_lm >= 2.4) & (rms_lm >= 0.018))[0]
    for k in lm_cands:
        after_lo = min(n_hops, int(k) + 5)
        after_hi = min(n_hops, int(k) + 22)
        after_med = float(np.median(rms_lm[after_lo:after_hi])) if after_hi > after_lo else 0.0
        sharpness = float(rms_lm[k]) / max(after_med, float(noise_lm[k]))
        if sharpness >= 1.5:
            thud_impulse[k] = (
                min(1.0, (float(ratio_lm[k]) - 2.0) / 10.0)
                * min(1.0, (sharpness - 1.2) / 3.0)
                * min(1.0, (float(onset_lm[k]) / max(float(noise_lm[k]), 0.005)) / 2.0 + 0.35)
            )

    dt = float(np.median(np.diff(times))) if n > 1 else 1.0 / 15.0
    half_bin = max(0.04, dt * 0.75)

    clap_frames = np.zeros(n, dtype=np.float32)
    glove_frames = np.zeros(n, dtype=np.float32)
    thud_frames = np.zeros(n, dtype=np.float32)
    rms_frames = np.zeros(n, dtype=np.float32)

    # Vectorized bin boundaries
    lo_c_arr = np.searchsorted(hop_times, times - half_bin, side="left")
    hi_c_arr = np.searchsorted(hop_times, times + half_bin, side="right")
    lo_g_arr = np.searchsorted(hop_times, times + 0.05, side="left")
    hi_g_arr = np.searchsorted(hop_times, times + 0.65, side="right")
    lo_th_arr = np.searchsorted(hop_times, times + 0.05, side="left")
    hi_th_arr = np.searchsorted(hop_times, times + 0.75, side="right")

    for i in range(n):
        lo_c, hi_c = int(lo_c_arr[i]), int(hi_c_arr[i])
        if hi_c > lo_c:
            clap_frames[i] = float(np.max(clap_impulse[lo_c:hi_c]))
            rms_frames[i] = float(np.mean(rms_full[lo_c:hi_c]))

        lo_g, hi_g = int(lo_g_arr[i]), int(hi_g_arr[i])
        if hi_g > lo_g:
            glove_frames[i] = float(np.max(glove_impulse[lo_g:hi_g]))

        lo_th, hi_th = int(lo_th_arr[i]), int(hi_th_arr[i])
        if hi_th > lo_th:
            thud_frames[i] = float(np.max(thud_impulse[lo_th:hi_th]))

    # Normalize clap preserving amplitude separation
    clap_max = float(np.max(clap_frames))
    if clap_max > 0.04:
        clap_frames = np.clip(clap_frames / max(0.18, clap_max), 0.0, 1.0)
        dbl_r = max(2, int(round(0.45 / max(dt, 1e-3))))
        boosted = clap_frames.copy()
        for i in range(n):
            if clap_frames[i] >= 0.40:
                lo_d = max(0, i - dbl_r)
                hi_d = min(n, i + dbl_r + 1)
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

    # Normalize glove pop & wall thud
    sm_r = max(1, int(round(0.10 / max(dt, 1e-3))))
    if float(np.max(glove_frames)) > 0.12:
        glove_frames = np.clip(glove_frames / max(0.45, float(np.max(glove_frames))), 0.0, 1.0)
        glove_frames = smooth_1d(glove_frames, sm_r).astype(np.float32)
    else:
        glove_frames[:] = 0.0

    if float(np.max(thud_frames)) > 0.12:
        thud_frames = np.clip(thud_frames / max(0.45, float(np.max(thud_frames))), 0.0, 1.0)
        thud_frames = smooth_1d(thud_frames, sm_r).astype(np.float32)
    else:
        thud_frames[:] = 0.0

    rms_p95 = float(np.percentile(rms_frames, 95)) if n > 0 else 0.0
    local_rms = np.clip(rms_frames / max(0.05, rms_p95), 0.0, 1.0).astype(np.float32)

    throw_score = np.maximum(glove_frames, 0.90 * thud_frames).astype(np.float32)

    return AudioSignals(
        throw_score=throw_score,
        glove_pop=glove_frames.astype(np.float32),
        wall_thud=thud_frames.astype(np.float32),
        clap=clap_frames.astype(np.float32),
        local_rms=local_rms,
    )
