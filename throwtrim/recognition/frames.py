from __future__ import annotations

import subprocess
from typing import Iterator

import cv2
import numpy as np

from ..media import get_ffmpeg_exe
from ..models import VideoInfo


def compute_scaled_dims(disp_w: int, disp_h: int, max_width: int) -> tuple[int, int]:
    """Compute even width/height scaled to fit within max_width."""
    w = max(2, disp_w or 640)
    h = max(2, disp_h or 360)
    if w > max_width:
        scale = max_width / float(w)
        w = max_width
        h = max(2, int(round(h * scale)))
    w = max(2, (w // 2) * 2)
    h = max(2, (h // 2) * 2)
    return w, h


def smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Apply symmetric Hanning smoothing with edge padding."""
    if radius <= 0 or arr.size < 3:
        return arr.copy()
    win = 2 * radius + 1
    kernel = np.hanning(win + 2)[1:-1]
    s = float(np.sum(kernel))
    if s <= 0:
        return arr.copy()
    kernel = kernel / s
    return np.convolve(np.pad(arr, radius, mode="edge"), kernel, mode="valid")


def running_baseline(arr: np.ndarray, radius: int, percentile: float = 30.0) -> np.ndarray:
    """Fast local low-percentile baseline to separate impulsive bursts from steady motion."""
    n = arr.size
    if n == 0 or radius <= 1:
        return np.zeros_like(arr)
    out = np.empty_like(arr)
    step = max(1, radius // 8)
    for i in range(0, n, step):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        val = float(np.percentile(arr[lo:hi], percentile))
        out[i : min(n, i + step)] = val
    return out


def iter_analysis_frames(
    video: VideoInfo,
    analysis_fps: float,
    max_width: int,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_s, rgb_frame) downscaled and auto-rotated via FFmpeg."""
    an_w, an_h = compute_scaled_dims(video.display_width, video.display_height, max_width)
    frame_bytes = an_w * an_h * 3
    ffmpeg = get_ffmpeg_exe()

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
                if video.duration > 0 and t > video.duration + (0.5 / max(analysis_fps, 1.0)):
                    break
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
