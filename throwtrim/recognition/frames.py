from __future__ import annotations

import subprocess
import threading
from collections import deque
from typing import Iterator, Optional

import cv2
import numpy as np

from ..media import get_ffmpeg_exe
from ..models import VideoInfo


class VideoDecodeError(RuntimeError):
    """Raised when video frame decoding fails or truncates prematurely."""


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


def _read_exact(stream, n_bytes: int) -> bytes:
    """Read exactly n_bytes from a binary pipe, handling short reads until EOF."""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")


def _iter_ffmpeg_frames(
    cmd: list[str],
    an_w: int,
    an_h: int,
    analysis_fps: float,
    video_duration: float,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    frame_bytes = an_w * an_h * 3
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_bytes * 2,
    )
    stderr_lines: deque[str] = deque(maxlen=10)

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for raw_line in proc.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    stderr_lines.append(line)
        except Exception:
            pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    yielded = 0
    terminated_early_by_duration = False
    try:
        assert proc.stdout is not None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                raise VideoDecodeError("Video analysis cancelled")
            raw = _read_exact(proc.stdout, frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((an_h, an_w, 3)).copy()
            t = yielded / analysis_fps
            if video_duration > 0 and t > video_duration + (0.5 / max(analysis_fps, 1.0)):
                terminated_early_by_duration = True
                break
            yield yielded, t, frame
            yielded += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        err_thread.join(timeout=2)
        if proc.stderr:
            proc.stderr.close()

    if cancel_event is not None and cancel_event.is_set():
        raise VideoDecodeError("Video analysis cancelled")

    err_msg = " | ".join(stderr_lines)
    if yielded == 0:
        raise VideoDecodeError(f"FFmpeg decoded 0 frames ({err_msg or f'exit code {proc.returncode}'})")

    if not terminated_early_by_duration and proc.returncode not in (0, None):
        raise VideoDecodeError(
            f"FFmpeg exited with code {proc.returncode} after {yielded} frames ({err_msg or 'decode error'})"
        )

    if video_duration > 3.0:
        expected_min = max(3, int(video_duration * analysis_fps * 0.65))
        if yielded < expected_min:
            raise VideoDecodeError(
                f"FFmpeg decoded only {yielded} frames for a {video_duration:.1f}s video "
                f"(expected >= {expected_min}; {err_msg or 'truncated stream'})"
            )


def iter_analysis_frames(
    video: VideoInfo,
    analysis_fps: float,
    max_width: int,
    prefer_cuda: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_idx, timestamp_s, rgb_frame) downscaled and auto-rotated via FFmpeg.

    Raises VideoDecodeError on mid-stream truncation or complete decode failure so callers
    can cleanly restart on CPU (when prefer_cuda=True) or surface an error instead of returning
    0 throws.
    """
    an_w, an_h = compute_scaled_dims(video.display_width, video.display_height, max_width)
    ffmpeg = get_ffmpeg_exe()
    v_map = f"0:v:{video.video_stream_index}"

    if prefer_cuda and video.rotation == 0 and (video.display_width >= 1920 or video.is_high_fps):
        cuda_cmd = [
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
            "-map",
            v_map,
            "-vf",
            f"fps={analysis_fps:.4f},scale_cuda={an_w}:{an_h}:format=nv12,hwdownload,format=nv12",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        yield from _iter_ffmpeg_frames(
            cuda_cmd, an_w, an_h, analysis_fps, video.duration, cancel_event=cancel_event
        )
        return

    cpu_cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video.path,
        "-map",
        v_map,
        "-vf",
        f"fps={analysis_fps:.4f},scale={an_w}:{an_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    cpu_err: Optional[Exception] = None
    yielded_cpu = 0
    try:
        for item in _iter_ffmpeg_frames(
            cpu_cmd, an_w, an_h, analysis_fps, video.duration, cancel_event=cancel_event
        ):
            yielded_cpu += 1
            yield item
        return
    except VideoDecodeError as exc:
        if yielded_cpu > 0 or (cancel_event is not None and cancel_event.is_set()):
            raise
        cpu_err = exc

    # Fallback to OpenCV only if FFmpeg produced 0 frames from the start
    cap = cv2.VideoCapture(video.path)
    if not cap.isOpened():
        raise VideoDecodeError(f"Could not open video for decoding: {cpu_err}")
    yielded_cv = 0
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or video.fps or 30.0
        stride = max(1, int(round(src_fps / analysis_fps)))
        raw_idx = 0
        out_idx = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise VideoDecodeError("Video analysis cancelled")
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % stride == 0:
                rgb = cv2.cvtColor(cv2.resize(bgr, (an_w, an_h)), cv2.COLOR_BGR2RGB)
                t = raw_idx / max(src_fps, 1.0)
                yield out_idx, t, rgb
                out_idx += 1
                yielded_cv += 1
            raw_idx += 1
    finally:
        cap.release()

    if yielded_cv == 0:
        raise VideoDecodeError(f"Decoded 0 frames from {video.filename}: {cpu_err}")
