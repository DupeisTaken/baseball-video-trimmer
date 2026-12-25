from __future__ import annotations

import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Callable, Optional

from .media import check_drawtext_available, check_nvenc_available, get_ffmpeg_exe
from .models import ExportClipSpec, ExportFileRecord, ExportOptions, VideoInfo


def _default_drawtext_font_opt() -> str:
    if os.name == "nt":
        for cand in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
            if Path(cand).exists():
                escaped = cand.replace("\\", "/").replace(":", "\\:")
                return f"fontfile='{escaped}':"
    return ""


def _sanitize_prefix(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_.-")
    return cleaned or "throws"


def _build_atempo_filter(speed: float) -> str:
    """Build valid FFmpeg atempo chain for playback speeds in [0.1, 2.0]."""
    if abs(speed - 1.0) < 1e-3:
        return ""
    parts: list[str] = []
    remaining = float(speed)
    while remaining < 0.5 - 1e-6:
        parts.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0 + 1e-6:
        parts.append("atempo=2.0")
        remaining /= 2.0
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def _select_clips(options: ExportOptions, max_duration: float) -> list[ExportClipSpec]:
    if options.clip_scope == "highlights_only":
        selected = [c for c in options.clips if c.is_highlight and c.kept]
        if not selected:
            selected = [c for c in options.clips if c.is_highlight]
    else:
        selected = [c for c in options.clips if c.kept]

    clamped: list[ExportClipSpec] = []
    for c in selected:
        s = max(0.0, min(max_duration, c.start_time))
        e = max(0.0, min(max_duration, c.end_time)) if max_duration > 0 else max(0.0, c.end_time)
        if e > s + 0.05:
            clamped.append(c.model_copy(update={"start_time": s, "end_time": e}))

    clamped.sort(key=lambda c: c.start_time)
    return clamped


def _run_ffmpeg(cmd: list[str]) -> tuple[bool, str]:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0, (res.stderr or "")


def _export_single_segment(
    ffmpeg: str,
    source_path: Path,
    out_path: Path,
    start_time: float,
    end_time: float,
    has_audio: bool,
    encode_mode: str,
    playback_speed: float,
    clip_label: Optional[str],
    use_nvenc: bool,
) -> str:
    """Export one trimmed segment; returns the encoder label actually used."""
    duration = max(0.05, end_time - start_time)
    can_burn = bool(clip_label and check_drawtext_available())
    needs_reencode = (
        encode_mode != "stream_copy"
        or abs(playback_speed - 1.0) > 1e-3
        or can_burn
    )

    if not needs_reencode:
        # Fast lossless stream copy (preserves exact original stream, snaps to nearest keyframe)
        map_audio = ["-map", "0:a:0?"] if has_audio else ["-an"]
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_time:.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:v:0",
            *map_audio,
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        ok, err = _run_ffmpeg(cmd)
        if ok and out_path.exists() and out_path.stat().st_size > 0:
            return "stream_copy"
        # Fall back to frame-accurate encode if stream copy fails on tricky container
        needs_reencode = True

    is_speed_changed = abs(playback_speed - 1.0) > 1e-3
    drawtext_filter = ""
    if can_burn and clip_label:
        safe_text = clip_label.replace(":", "\\:").replace("'", "")
        font_opt = _default_drawtext_font_opt()
        drawtext_filter = (
            f"drawtext={font_opt}text='{safe_text}':x=28:y=28:fontsize=36:fontcolor=white:"
            "box=1:boxcolor=black@0.55:boxborderw=10"
        )

    af_str = _build_atempo_filter(playback_speed) if has_audio else ""

    def build_encode_cmd(encoder: str, hwdecode: bool = False) -> list[str]:
        # Hybrid accurate seek: coarse seek before -i, exact seek/trim after -i.
        # When playback_speed != 1.0, trim inside the filtergraph BEFORE setpts/atempo
        # so the output duration is accurately scaled to duration / playback_speed.
        coarse_ss = max(0.0, start_time - 2.0)
        fine_ss = start_time - coarse_ss
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if hwdecode and encoder == "h264_nvenc":
            cmd += ["-hwaccel", "cuda"]
        cmd += [
            "-ss",
            f"{coarse_ss:.3f}",
            "-i",
            str(source_path),
        ]

        vf_parts: list[str] = []
        af_parts: list[str] = []

        if is_speed_changed:
            pts_factor = 1.0 / playback_speed
            vf_parts.append(
                f"trim=start={fine_ss:.3f}:duration={duration:.3f},"
                f"setpts=(PTS-STARTPTS)*{pts_factor:.6f}"
            )
            if drawtext_filter:
                vf_parts.append(drawtext_filter)
            if has_audio:
                af_parts.append(
                    f"atrim=start={fine_ss:.3f}:duration={duration:.3f},"
                    "asetpts=PTS-STARTPTS"
                )
                if af_str:
                    af_parts.append(af_str)
        else:
            cmd += ["-ss", f"{fine_ss:.3f}", "-t", f"{duration:.3f}"]
            if drawtext_filter:
                vf_parts.append(drawtext_filter)

        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts)]
        cmd += ["-map", "0:v:0"]
        if encoder == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]

        if has_audio:
            cmd += ["-map", "0:a:0?"]
            if af_parts:
                cmd += ["-af", ",".join(af_parts)]
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]

        cmd += ["-movflags", "+faststart", str(out_path)]
        return cmd

    def _valid_output(ok_flag: bool) -> bool:
        return ok_flag and out_path.exists() and out_path.stat().st_size > 0

    preferred = "h264_nvenc" if (encode_mode == "accurate_gpu" and use_nvenc) else "libx264"
    if preferred == "h264_nvenc":
        ok, err = _run_ffmpeg(build_encode_cmd("h264_nvenc", hwdecode=True))
        if not _valid_output(ok):
            ok, err = _run_ffmpeg(build_encode_cmd("h264_nvenc", hwdecode=False))
        if not _valid_output(ok):
            ok, err = _run_ffmpeg(build_encode_cmd("libx264", hwdecode=False))
            if _valid_output(ok):
                return "libx264 (NVENC fallback)"
    else:
        ok, err = _run_ffmpeg(build_encode_cmd("libx264", hwdecode=False))
    if not _valid_output(ok):
        raise RuntimeError(f"FFmpeg export failed: {err.strip() or 'unknown error'}")
    return preferred


def export_session_clips(
    video: VideoInfo,
    options: ExportOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[Path, str, list[ExportFileRecord]]:
    """Export individual trimmed clips and/or stitched highlight reel from the original video."""
    ffmpeg = get_ffmpeg_exe()
    source_path = Path(video.path)
    if not source_path.exists():
        raise FileNotFoundError(f"Original source video missing: {source_path}")

    clips = _select_clips(options, max_duration=video.duration)
    if not clips:
        raise ValueError("No clips selected for export. Keep at least one throw clip.")

    prefix = _sanitize_prefix(options.filename_prefix or source_path.stem)
    if options.output_dir:
        out_dir = Path(options.output_dir).expanduser().resolve()
    else:
        out_dir = source_path.parent / f"{prefix}_trimmed"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_nvenc = check_nvenc_available() if options.encode_mode == "accurate_gpu" else False
    wants_individual = options.output_mode in ("individual", "both")
    wants_reel = options.output_mode in ("reel", "both")

    total_steps = len(clips) + (1 if wants_reel else 0)
    records: list[ExportFileRecord] = []
    segment_paths: list[Path] = []
    encoder_used = ""

    temp_dir_ctx = tempfile.TemporaryDirectory(prefix="throwtrim_reel_") if not wants_individual else None
    try:
        seg_base_dir = out_dir if wants_individual else Path(temp_dir_ctx.name)  # type: ignore[union-attr]

        for i, clip in enumerate(clips, start=1):
            if progress_cb:
                progress_cb(
                    (i - 1) / max(1, total_steps),
                    f"Exporting throw {i} of {len(clips)} ({clip.start_time:.2f}s - {clip.end_time:.2f}s)...",
                )
            tag = "_highlight" if clip.is_highlight else ""
            speed_tag = (
                f"_{options.playback_speed:.2f}x".replace(".", "p")
                if abs(options.playback_speed - 1.0) > 1e-3
                else ""
            )
            seg_name = f"{prefix}_throw_{i:02d}{tag}{speed_tag}.mp4"
            seg_path = seg_base_dir / seg_name

            label = f"#{i}" if options.burn_clip_numbers else None
            enc = _export_single_segment(
                ffmpeg=ffmpeg,
                source_path=source_path,
                out_path=seg_path,
                start_time=clip.start_time,
                end_time=clip.end_time,
                has_audio=video.has_audio,
                encode_mode=options.encode_mode,
                playback_speed=options.playback_speed,
                clip_label=label,
                use_nvenc=use_nvenc,
            )
            encoder_used = enc
            segment_paths.append(seg_path)

            out_dur = round((clip.end_time - clip.start_time) / options.playback_speed, 3)
            if wants_individual:
                records.append(
                    ExportFileRecord(
                        kind="clip",
                        filename=seg_name,
                        path=str(seg_path),
                        duration=out_dur,
                        size_bytes=seg_path.stat().st_size,
                        clip_index=clip.index,
                    )
                )

        if wants_reel and segment_paths:
            if progress_cb:
                progress_cb(
                    len(clips) / max(1, total_steps),
                    f"Stitching {len(segment_paths)} clips into highlight reel...",
                )
            scope_tag = "_highlights" if options.clip_scope == "highlights_only" else ""
            speed_tag = (
                f"_{options.playback_speed:.2f}x".replace(".", "p")
                if abs(options.playback_speed - 1.0) > 1e-3
                else ""
            )
            reel_name = f"{prefix}{scope_tag}{speed_tag}_reel.mp4"
            reel_path = out_dir / reel_name

            concat_list = seg_base_dir / f"_concat_{uuid.uuid4().hex[:8]}.txt"
            lines = []
            for p in segment_paths:
                escaped = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(lines), encoding="utf-8")

            try:
                cmd = [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(reel_path),
                ]
                ok, err = _run_ffmpeg(cmd)
                if not ok:
                    # Re-encode fallback if stream parameters varied across stream-copied segments
                    def _reel_reencode_cmd(enc_name: str) -> list[str]:
                        v_args = (
                            ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19"]
                            if enc_name == "h264_nvenc"
                            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
                        )
                        return [
                            ffmpeg,
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-f",
                            "concat",
                            "-safe",
                            "0",
                            "-i",
                            str(concat_list),
                            *v_args,
                            "-pix_fmt",
                            "yuv420p",
                            *(["-c:a", "aac", "-b:a", "192k"] if video.has_audio else ["-an"]),
                            "-movflags",
                            "+faststart",
                            str(reel_path),
                        ]

                    pref = "h264_nvenc" if (options.encode_mode == "accurate_gpu" and use_nvenc) else "libx264"
                    ok, err = _run_ffmpeg(_reel_reencode_cmd(pref))
                    if not ok and pref == "h264_nvenc":
                        ok, err = _run_ffmpeg(_reel_reencode_cmd("libx264"))
                    if not ok:
                        raise RuntimeError(f"Failed to stitch highlight reel: {err.strip()}")
            finally:
                concat_list.unlink(missing_ok=True)

            total_dur = round(
                sum((c.end_time - c.start_time) / options.playback_speed for c in clips),
                3,
            )
            records.append(
                ExportFileRecord(
                    kind="reel",
                    filename=reel_name,
                    path=str(reel_path),
                    duration=total_dur,
                    size_bytes=reel_path.stat().st_size,
                    clip_index=None,
                )
            )
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()

    if progress_cb:
        progress_cb(1.0, f"Exported {len(records)} file(s) to {out_dir}")

    return out_dir, encoder_used or options.encode_mode, records
