from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import av
import numpy as np

from .models import VideoInfo

CACHE_ROOT = Path(os.environ.get("THROWTRIM_CACHE_DIR", ".throwtrim_cache"))
PROXY_DIR = CACHE_ROOT / "proxies"
UPLOAD_DIR = CACHE_ROOT / "uploads"
MODEL_DIR = CACHE_ROOT / "models"

POSE_MODEL_VARIANTS: dict[str, tuple[str, str]] = {
    "full": (
        "pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    ),
    "lite": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
}
POSE_MODEL_URL = POSE_MODEL_VARIANTS["lite"][1]
POSE_MODEL_FILENAME = POSE_MODEL_VARIANTS["lite"][0]


def ensure_cache_dirs() -> None:
    for d in (CACHE_ROOT, PROXY_DIR, UPLOAD_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_pose_model_path(auto_download: bool = True, variant: str = "full") -> Optional[Path]:
    """Return cached MediaPipe pose landmarker .task path, downloading once if needed.

    Prefers `variant` ("full" by default for superior tracking on rotated/side-profile drills)
    and falls back cleanly to a cached "lite" model if offline.
    """
    ensure_cache_dirs()
    if variant not in POSE_MODEL_VARIANTS:
        variant = "full"
    order = [variant] + [v for v in ("full", "lite") if v != variant]

    primary_fname, _ = POSE_MODEL_VARIANTS[variant]
    primary_target = MODEL_DIR / primary_fname
    if primary_target.exists() and primary_target.stat().st_size > 100_000:
        return primary_target

    # Check if an alternate cached fallback already exists (lets us use a shorter network timeout)
    fallback_cached: Optional[Path] = None
    for v in order[1:]:
        cand = MODEL_DIR / POSE_MODEL_VARIANTS[v][0]
        if cand.exists() and cand.stat().st_size > 100_000:
            fallback_cached = cand
            break

    if auto_download:
        dl_timeout = 8 if fallback_cached is not None else 15
        for v in order:
            fname, url = POSE_MODEL_VARIANTS[v]
            target = MODEL_DIR / fname
            if target.exists() and target.stat().st_size > 100_000:
                return target
            tmp = MODEL_DIR / f"{fname}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "ThrowTrim/1.0"},
                )
                with urllib.request.urlopen(req, timeout=dl_timeout) as resp, open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out)
                if tmp.exists() and tmp.stat().st_size > 100_000:
                    try:
                        os.replace(tmp, target)
                    except OSError:
                        if target.exists() and target.stat().st_size > 100_000:
                            return target
                        raise
                    return target
            except Exception:
                if target.exists() and target.stat().st_size > 100_000:
                    return target
                if fallback_cached is not None:
                    return fallback_cached
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    return fallback_cached


@lru_cache(maxsize=1)
def get_ffmpeg_exe() -> str:
    """Return path to FFmpeg executable (bundled imageio-ffmpeg or system PATH)."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "FFmpeg executable not found. Install imageio-ffmpeg or add ffmpeg to PATH."
    )


@lru_cache(maxsize=1)
def check_nvenc_available() -> bool:
    """Probe whether the active FFmpeg binary supports h264_nvenc on this GPU."""
    try:
        ffmpeg = get_ffmpeg_exe()
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1:r=30",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            timeout=12,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


@lru_cache(maxsize=1)
def check_drawtext_available() -> bool:
    """Check if the bundled FFmpeg has the drawtext filter compiled in."""
    try:
        ffmpeg = get_ffmpeg_exe()
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        return " drawtext " in res.stdout
    except Exception:
        return False


def _file_fingerprint(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def probe_video(path_str: str, session_id: Optional[str] = None) -> VideoInfo:
    """Inspect video metadata using PyAV (handles iPhone HEVC, high FPS, rotation, VFR)."""
    path = Path(path_str).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    fp = _file_fingerprint(path)
    sid = session_id or fp

    with av.open(str(path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            raise ValueError(f"No video stream found in {path.name}")
        v_stream = v_streams[0]
        a_streams = [s for s in container.streams if s.type == "audio"]

        width = int(getattr(v_stream.codec_context, "width", 0) or 0)
        height = int(getattr(v_stream.codec_context, "height", 0) or 0)

        # Rotation metadata (common on iPhone vertical .MOV)
        rotation = 0
        try:
            rot_meta = v_stream.metadata.get("rotate")
            if rot_meta is not None:
                rotation = int(float(rot_meta)) % 360
        except Exception:
            rotation = 0

        if rotation == 0:
            try:
                ffmpeg = get_ffmpeg_exe()
                res = subprocess.run(
                    [ffmpeg, "-hide_banner", "-i", str(path)],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=False,
                )
                import re

                m_rot = re.search(
                    r"displaymatrix:\s*rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees",
                    res.stderr or "",
                    flags=re.IGNORECASE,
                )
                if not m_rot:
                    m_rot = re.search(
                        r"display matrix:\s*rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees",
                        res.stderr or "",
                        flags=re.IGNORECASE,
                    )
                if m_rot:
                    rotation = int(round(float(m_rot.group(1)))) % 360
            except Exception:
                pass

        if rotation in (90, 270):
            display_w, display_h = height, width
        else:
            display_w, display_h = width, height

        fps = 30.0
        for rate in (v_stream.average_rate, v_stream.guessed_rate, v_stream.base_rate):
            if rate and float(rate) > 0 and float(rate) < 1000:
                fps = float(rate)
                break

        duration = 0.0
        if container.duration and container.duration > 0:
            duration = float(container.duration) / float(av.time_base)
        elif v_stream.duration and v_stream.time_base:
            duration = float(v_stream.duration * v_stream.time_base)
        elif v_stream.frames and fps > 0:
            duration = float(v_stream.frames) / fps

        codec_name = str(getattr(v_stream.codec_context, "name", "") or "").lower()
        has_audio = len(a_streams) > 0

    is_hevc = codec_name in ("hevc", "h265", "hev1", "hvc1")
    is_high_fps = fps >= 50.0

    return VideoInfo(
        session_id=sid,
        path=str(path),
        filename=path.name,
        duration=round(max(0.0, duration), 3),
        fps=round(fps, 3),
        width=width,
        height=height,
        display_width=display_w,
        display_height=display_h,
        rotation=rotation,
        codec=codec_name,
        has_audio=has_audio,
        file_size_bytes=path.stat().st_size,
        is_high_fps=is_high_fps,
        is_hevc=is_hevc,
        preview_url=f"/api/sessions/{sid}/video",
        proxy_generated=False,
    )


def needs_browser_proxy(info: VideoInfo) -> bool:
    """Return True when a lightweight H.264 30fps proxy gives much smoother browser scrubbing."""
    ext = Path(info.path).suffix.lower()
    if info.is_hevc:
        return True
    if ext not in (".mp4", ".webm"):
        return True
    if info.fps > 65.0:
        return True
    if info.rotation != 0:
        return True
    if info.file_size_bytes > 250 * 1024 * 1024:
        return True
    return False


def _fit_box_even(w: int, h: int, max_w: int = 1280, max_h: int = 720) -> tuple[int, int]:
    w = max(2, w or 1280)
    h = max(2, h or 720)
    scale = min(1.0, max_w / float(w), max_h / float(h))
    nw = max(2, (int(round(w * scale)) // 2) * 2)
    nh = max(2, (int(round(h * scale)) // 2) * 2)
    return nw, nh


def _run_ffmpeg_with_progress(
    cmd: list[str],
    total_duration: float,
    label: str,
    progress_cb: Optional[Callable[[float, str], None]],
) -> bool:
    """Run an FFmpeg command streaming -progress pipe:1 and emit 0..1 progress updates."""
    full_cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    dur = max(0.2, float(total_duration or 0.0))
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k == "out_time_us" and v.lstrip("-").isdigit() and progress_cb:
                cur_s = max(0.0, int(v) / 1_000_000.0)
                if total_duration > 0.5:
                    pct = min(0.98, 0.05 + 0.93 * (cur_s / dur))
                    progress_cb(pct, f"{label} ({cur_s:.0f}s / {dur:.0f}s)")
                else:
                    progress_cb(0.5, f"{label}...")
    finally:
        if proc.stdout:
            proc.stdout.close()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
    return proc.returncode == 0


def ensure_preview_proxy(
    info: VideoInfo,
    force: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Generate (or reuse cached) 30fps H.264 preview proxy using full CUDA+NVENC GPU acceleration."""
    ensure_cache_dirs()
    src = Path(info.path)
    if not force and not needs_browser_proxy(info):
        if progress_cb:
            progress_cb(1.0, "Ready")
        return src

    fp = _file_fingerprint(src)
    proxy_path = PROXY_DIR / f"{fp}_preview.mp4"
    if proxy_path.exists() and proxy_path.stat().st_size > 1024:
        if progress_cb:
            progress_cb(1.0, "Loaded cached preview proxy")
        return proxy_path

    ffmpeg = get_ffmpeg_exe()
    tmp_path = PROXY_DIR / f"{fp}_preview.{uuid.uuid4().hex[:8]}.tmp.mp4"
    use_nvenc = check_nvenc_available()
    pw, ph = _fit_box_even(info.display_width, info.display_height, 1280, 720)
    vf_cpu = f"scale={pw}:{ph}"
    map_audio = ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "96k"] if info.has_audio else ["-an"]

    attempts: list[tuple[str, list[str]]] = []
    if use_nvenc and info.rotation == 0:
        # Full GPU zero-copy path: NVDEC CUDA decode -> GPU scale_cuda -> NVENC H.264 encode
        attempts.append(
            (
                "Building GPU preview proxy (CUDA + NVENC)",
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-hwaccel",
                    "cuda",
                    "-hwaccel_output_format",
                    "cuda",
                    "-i",
                    str(src),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"fps=30,scale_cuda={pw}:{ph}:format=nv12",
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p3",
                    "-cq",
                    "26",
                    *map_audio,
                    "-movflags",
                    "+faststart",
                    str(tmp_path),
                ],
            )
        )
    if use_nvenc:
        attempts.append(
            (
                "Building GPU preview proxy (NVENC)",
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-map",
                    "0:v:0",
                    "-vf",
                    vf_cpu,
                    "-r",
                    "30",
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-cq",
                    "26",
                    "-pix_fmt",
                    "yuv420p",
                    *map_audio,
                    "-movflags",
                    "+faststart",
                    str(tmp_path),
                ],
            )
        )
    attempts.append(
        (
            "Building preview proxy (CPU x264)",
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-vf",
                vf_cpu,
                "-r",
                "30",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                *map_audio,
                "-movflags",
                "+faststart",
                str(tmp_path),
            ],
        )
    )

    try:
        succeeded = False
        for label, cmd in attempts:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if progress_cb:
                progress_cb(0.06, f"{label}...")
            if _run_ffmpeg_with_progress(cmd, info.duration, label, progress_cb):
                if tmp_path.exists() and tmp_path.stat().st_size > 1024:
                    succeeded = True
                    break

        if not succeeded:
            return src

        try:
            os.replace(tmp_path, proxy_path)
        except OSError:
            if proxy_path.exists() and proxy_path.stat().st_size > 1024:
                return proxy_path
            return src
        if progress_cb:
            progress_cb(1.0, "Preview proxy ready")
        return proxy_path
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def extract_audio_mono(path_str: str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Decode mono float32 audio via FFmpeg pipe for fast glove-pop and clap impulse analysis."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path_str),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32), sample_rate
    raw = res.stdout
    aligned_len = len(raw) - (len(raw) % 4)
    if aligned_len <= 0:
        return np.zeros(0, dtype=np.float32), sample_rate
    samples = np.frombuffer(raw[:aligned_len], dtype=np.float32)
    return samples.copy(), sample_rate
