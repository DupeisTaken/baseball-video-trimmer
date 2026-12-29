from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import av

from .media import check_drawtext_available, check_nvenc_available, get_ffmpeg_exe
from .models import ExportClipSpec, ExportFileRecord, ExportOptions, VideoInfo

OWNER_MANIFEST_NAME = ".throwtrim_owner.json"

_DEST_LOCKS_GUARD = threading.Lock()
_DEST_LOCKS: dict[str, threading.Lock] = {}


def _get_dest_lock(out_dir: Path) -> threading.Lock:
    key = str(out_dir.resolve()).lower() if os.name == "nt" else str(out_dir.resolve())
    with _DEST_LOCKS_GUARD:
        lock = _DEST_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _DEST_LOCKS[key] = lock
        return lock


def _source_identity(source_path: Path) -> str:
    try:
        resolved = source_path.resolve()
        st = resolved.stat()
        raw = f"{resolved}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", errors="surrogateescape")
    except OSError:
        raw = str(source_path).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def _paths_collide(a: Path, b: Path) -> bool:
    try:
        if a.resolve() == b.resolve():
            return True
    except OSError:
        pass
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def _default_drawtext_font_opt() -> str:
    if os.name == "nt":
        for cand in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
            if Path(cand).exists():
                escaped = cand.replace("\\", "/").replace(":", "\\:")
                return f"fontfile='{escaped}':"
    return ""


def _sanitize_prefix(name: str, source_fp: str = "") -> str:
    # Preserve Unicode letters/digits while stripping path separators and OS-illegal filename chars
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" _.-")
    if not cleaned:
        return f"throws_{source_fp[:6]}" if source_fp else "throws"
    return cleaned[:100]


def _owner_key(filename: str) -> str:
    return filename.lower() if os.name == "nt" else filename


def _load_owner_manifest(out_dir: Path) -> dict[str, str]:
    manifest_path = out_dir / OWNER_MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {_owner_key(str(k)): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_owner_manifest(out_dir: Path, owners: dict[str, str]) -> None:
    manifest_path = out_dir / OWNER_MANIFEST_NAME
    tmp = out_dir / f".owner.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(owners, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, manifest_path)
    except OSError:
        tmp.unlink(missing_ok=True)


def _reserve_output_path(
    out_dir: Path,
    desired_name: str,
    source_path: Path,
    source_fp: str,
    owners: dict[str, str],
    reserved_names: set[str],
    allow_overwrite_other_source: bool,
) -> Path:
    """Resolve a non-colliding final path respecting same-source replacement vs cross-source isolation."""
    base_stem = Path(desired_name).stem
    suffix = Path(desired_name).suffix or ".mp4"
    short_fp = source_fp[:6]

    candidates = [desired_name]
    if short_fp:
        candidates.append(f"{base_stem}_{short_fp}{suffix}")
    for n in range(2, 1000):
        candidates.append(f"{base_stem}_{short_fp}_{n}{suffix}" if short_fp else f"{base_stem}_{n}{suffix}")

    for cand_name in candidates:
        key = cand_name.lower() if os.name == "nt" else cand_name
        if key in reserved_names:
            continue
        cand_path = out_dir / cand_name
        if _paths_collide(cand_path, source_path):
            continue
        if not cand_path.exists():
            reserved_names.add(key)
            return cand_path
        existing_owner = owners.get(_owner_key(cand_name))
        if existing_owner == source_fp or allow_overwrite_other_source:
            reserved_names.add(key)
            return cand_path

    raise RuntimeError(f"Could not reserve a unique output filename for {desired_name} in {out_dir}")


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
    else:
        selected = [c for c in options.clips if c.kept]

    clamped: list[ExportClipSpec] = []
    for c in selected:
        if max_duration > 0:
            s = max(0.0, min(max_duration, c.start_time))
            e = max(0.0, min(max_duration, c.end_time))
        else:
            s = max(0.0, c.start_time)
            e = max(0.0, c.end_time)
        if e > s + 0.05:
            clamped.append(c.model_copy(update={"start_time": s, "end_time": e}))

    clamped.sort(key=lambda c: c.start_time)
    return clamped


def _run_ffmpeg(
    cmd: list[str],
    timeout: float = 300.0,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[bool, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr_chunks: list[str] = []

    def _read_err() -> None:
        if proc.stderr is None:
            return
        try:
            stderr_chunks.append(proc.stderr.read())
        except Exception:
            pass

    t_err = threading.Thread(target=_read_err, daemon=True)
    t_err.start()
    deadline = time.monotonic() + max(10.0, timeout)
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                proc.wait(timeout=5)
                t_err.join(timeout=2)
                return False, "Export cancelled"
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait(timeout=5)
                t_err.join(timeout=2)
                return False, f"FFmpeg timed out after {int(timeout)}s"
            time.sleep(0.05)
        t_err.join(timeout=2)
    finally:
        if proc.stderr:
            proc.stderr.close()
    err_txt = "".join(stderr_chunks)
    return proc.returncode == 0, err_txt


@dataclass
class _ValidatedMedia:
    duration: float
    codec: str
    pix_fmt: str
    width: int
    height: int
    has_audio: bool
    frames_decoded: int

    @property
    def stream_signature(self) -> tuple[str, str, int, int, bool]:
        return (self.codec, self.pix_fmt, self.width, self.height, self.has_audio)


def _validate_exported_mp4(path: Path, expect_audio: bool = False) -> Optional[_ValidatedMedia]:
    """Verify exported MP4 opens, has a decodable video frame, and return probed metadata."""
    if not path.exists():
        return None
    try:
        if path.stat().st_size < 256:
            return None
        with av.open(str(path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return None
            vs = v_streams[0]
            a_streams = [s for s in container.streams if s.type == "audio"]
            has_audio = len(a_streams) > 0
            if expect_audio and not has_audio:
                return None

            decoded = 0
            for _frame in container.decode(video=0):
                decoded += 1
                if decoded >= 1:
                    break
            if decoded < 1:
                return None

            duration = 0.0
            if container.duration and container.duration > 0:
                duration = float(container.duration) / float(av.time_base)
            elif vs.duration and vs.time_base:
                duration = float(vs.duration * vs.time_base)
            elif vs.frames and vs.average_rate:
                duration = float(vs.frames) / float(vs.average_rate)

            return _ValidatedMedia(
                duration=round(max(0.0, duration), 3),
                codec=str(getattr(vs.codec_context, "name", "") or "").lower(),
                pix_fmt=str(getattr(vs.codec_context, "pix_fmt", "") or "").lower(),
                width=int(getattr(vs.codec_context, "width", 0) or 0),
                height=int(getattr(vs.codec_context, "height", 0) or 0),
                has_audio=has_audio,
                frames_decoded=decoded,
            )
    except Exception:
        return None


def _export_single_segment(
    ffmpeg: str,
    source_path: Path,
    out_path: Path,
    start_time: float,
    end_time: float,
    video: VideoInfo,
    encode_mode: str,
    playback_speed: float,
    clip_label: Optional[str],
    use_nvenc: bool,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[str, _ValidatedMedia]:
    """Export one trimmed segment into out_path (caller passes a temp path); returns (encoder, validated_media)."""
    duration = max(0.05, end_time - start_time)
    has_audio = video.has_audio
    v_map = f"0:v:{video.video_stream_index}"
    a_map = f"0:a:{video.audio_stream_index}?" if video.audio_stream_index is not None else "0:a:0?"
    timeout_s = max(120.0, duration * 12.0 / max(0.1, playback_speed))

    can_burn = bool(clip_label and check_drawtext_available())
    needs_reencode = (
        encode_mode != "stream_copy"
        or abs(playback_speed - 1.0) > 1e-3
        or can_burn
    )

    if not needs_reencode:
        map_audio = ["-map", a_map] if has_audio else ["-an"]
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
            v_map,
            *map_audio,
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        ok, _err = _run_ffmpeg(cmd, timeout=timeout_s, cancel_event=cancel_event)
        if ok:
            val = _validate_exported_mp4(out_path, expect_audio=False)
            if val is not None:
                return "stream_copy", val
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Export cancelled")
        out_path.unlink(missing_ok=True)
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
    hdr_tonemap = (
        "zscale=t=linear:npl=100,format=gbrpf32le,"
        "zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
        "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
    )

    def build_encode_cmd(encoder: str, hwdecode: bool = False, tonemap_hdr: bool = False) -> list[str]:
        coarse_ss = max(0.0, start_time - 2.0)
        fine_ss = start_time - coarse_ss
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if hwdecode and encoder == "h264_nvenc" and not tonemap_hdr:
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
            if tonemap_hdr:
                vf_parts.append(hdr_tonemap)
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
            if tonemap_hdr:
                vf_parts.append(hdr_tonemap)
            if drawtext_filter:
                vf_parts.append(drawtext_filter)

        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts)]
        cmd += ["-map", v_map]
        if encoder == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]

        if tonemap_hdr:
            cmd += [
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]

        if has_audio:
            cmd += ["-map", a_map]
            if af_parts:
                cmd += ["-af", ",".join(af_parts)]
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]

        cmd += ["-movflags", "+faststart", str(out_path)]
        return cmd

    preferred = "h264_nvenc" if (encode_mode == "accurate_gpu" and use_nvenc) else "libx264"
    attempts: list[tuple[str, list[str]]] = []
    if video.is_hdr:
        attempts.append((preferred, build_encode_cmd(preferred, hwdecode=False, tonemap_hdr=True)))
        if preferred == "h264_nvenc":
            attempts.append(
                ("libx264 (NVENC fallback)", build_encode_cmd("libx264", hwdecode=False, tonemap_hdr=True))
            )
    if preferred == "h264_nvenc":
        attempts.append(("h264_nvenc", build_encode_cmd("h264_nvenc", hwdecode=True, tonemap_hdr=False)))
        attempts.append(("h264_nvenc", build_encode_cmd("h264_nvenc", hwdecode=False, tonemap_hdr=False)))
        attempts.append(("libx264 (NVENC fallback)", build_encode_cmd("libx264", hwdecode=False, tonemap_hdr=False)))
    else:
        attempts.append(("libx264", build_encode_cmd("libx264", hwdecode=False, tonemap_hdr=False)))

    last_err = ""
    for enc_label, cmd in attempts:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Export cancelled")
        out_path.unlink(missing_ok=True)
        ok, err = _run_ffmpeg(cmd, timeout=timeout_s, cancel_event=cancel_event)
        if ok:
            val = _validate_exported_mp4(out_path, expect_audio=False)
            if val is not None:
                return enc_label, val
        if err:
            last_err = err
    raise RuntimeError(f"FFmpeg export failed: {last_err.strip() or 'invalid or empty output'}")


def _stitch_reel_filtergraph(
    ffmpeg: str,
    segment_paths: list[Path],
    segment_metas: list[_ValidatedMedia],
    out_tmp_path: Path,
    encode_mode: str,
    use_nvenc: bool,
    timeout_s: float,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[bool, str, Optional[_ValidatedMedia]]:
    """Stitch heterogeneous segments reliably via FFmpeg's concat filtergraph (separate decoders)."""
    n = len(segment_paths)
    all_have_audio = all(m.has_audio for m in segment_metas)
    target_w = max(2, (segment_metas[0].width // 2) * 2)
    target_h = max(2, (segment_metas[0].height // 2) * 2)

    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for i, p in enumerate(segment_paths):
        inputs += ["-i", str(p)]
        filter_parts.append(
            f"[{i}:v:0]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]"
        )
        if all_have_audio:
            filter_parts.append(
                f"[{i}:a:0]aformat=sample_rates=48000:channel_layouts=stereo[a{i}]"
            )
            concat_inputs.append(f"[v{i}][a{i}]")
        else:
            concat_inputs.append(f"[v{i}]")

    if all_have_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
        map_args = ["-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")
        map_args = ["-map", "[vout]", "-an"]

    fc = ";".join(filter_parts)
    pref = "h264_nvenc" if (encode_mode == "accurate_gpu" and use_nvenc) else "libx264"
    enc_order = [pref] + (["libx264"] if pref == "h264_nvenc" else [])

    last_err = ""
    for enc_name in enc_order:
        out_tmp_path.unlink(missing_ok=True)
        v_args = (
            ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p"]
            if enc_name == "h264_nvenc"
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
        )
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            fc,
            *map_args,
            *v_args,
            "-movflags",
            "+faststart",
            str(out_tmp_path),
        ]
        ok, err = _run_ffmpeg(cmd, timeout=timeout_s, cancel_event=cancel_event)
        if ok:
            val = _validate_exported_mp4(out_tmp_path, expect_audio=all_have_audio)
            if val is not None:
                return True, "", val
        if err:
            last_err = err
    return False, last_err, None


def export_session_clips_detailed(
    video: VideoInfo,
    options: ExportOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, str, list[ExportFileRecord], list[str]]:
    """Export individual trimmed clips and/or stitched highlight reel safely with atomic publication."""
    ffmpeg = get_ffmpeg_exe()
    source_path = Path(video.path)
    if not source_path.exists():
        raise FileNotFoundError(f"Original source video missing: {source_path}")

    clips = _select_clips(options, max_duration=video.duration)
    if not clips:
        if options.clip_scope == "highlights_only":
            raise ValueError(
                "No kept highlight clips selected for export. Keep at least one marked throw or switch scope to Kept."
            )
        raise ValueError("No clips selected for export. Keep at least one throw clip.")

    source_fp = _source_identity(source_path)
    prefix = _sanitize_prefix(options.filename_prefix or source_path.stem, source_fp=source_fp)
    if options.output_dir:
        out_dir = Path(options.output_dir).expanduser().resolve()
    else:
        out_dir = (source_path.parent / f"{prefix}_trimmed").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    use_nvenc = check_nvenc_available() if options.encode_mode == "accurate_gpu" else False
    wants_individual = options.output_mode in ("individual", "both")
    wants_reel = options.output_mode in ("reel", "both")

    total_steps = len(clips) + (1 if wants_reel else 0)
    records: list[ExportFileRecord] = []
    warnings: list[str] = []
    segment_paths: list[Path] = []
    segment_metas: list[_ValidatedMedia] = []
    encoders_used: list[str] = []

    dest_lock = _get_dest_lock(out_dir)
    with dest_lock:
        owners = _load_owner_manifest(out_dir)
        owners_dirty = False
        any_kf_adjusted = False
        reserved_names: set[str] = set()
        temp_dir_ctx = tempfile.TemporaryDirectory(prefix="throwtrim_reel_") if not wants_individual else None
        temp_files_to_clean: list[Path] = []
        try:
            seg_base_dir = out_dir if wants_individual else Path(temp_dir_ctx.name)  # type: ignore[union-attr]

            for i, clip in enumerate(clips, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Export cancelled")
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
                desired_name = f"{prefix}_throw_{i:02d}{tag}{speed_tag}.mp4"

                if wants_individual:
                    final_seg_path = _reserve_output_path(
                        out_dir=out_dir,
                        desired_name=desired_name,
                        source_path=source_path,
                        source_fp=source_fp,
                        owners=owners,
                        reserved_names=reserved_names,
                        allow_overwrite_other_source=options.allow_overwrite_other_source,
                    )
                    tmp_seg_path = out_dir / f".{final_seg_path.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4"
                    temp_files_to_clean.append(tmp_seg_path)
                else:
                    final_seg_path = seg_base_dir / desired_name
                    tmp_seg_path = final_seg_path

                label = f"#{i}" if options.burn_clip_numbers else None
                enc, val_meta = _export_single_segment(
                    ffmpeg=ffmpeg,
                    source_path=source_path,
                    out_path=tmp_seg_path,
                    start_time=clip.start_time,
                    end_time=clip.end_time,
                    video=video,
                    encode_mode=options.encode_mode,
                    playback_speed=options.playback_speed,
                    clip_label=label,
                    use_nvenc=use_nvenc,
                    cancel_event=cancel_event,
                )
                if wants_individual:
                    os.replace(tmp_seg_path, final_seg_path)
                    owners[_owner_key(final_seg_path.name)] = source_fp
                    owners_dirty = True

                encoders_used.append(enc)
                segment_paths.append(final_seg_path)
                segment_metas.append(val_meta)

                expected_dur = round((clip.end_time - clip.start_time) / options.playback_speed, 3)
                actual_dur = val_meta.duration if val_meta.duration > 0 else expected_dur
                kf_adjusted = enc == "stream_copy" and abs(actual_dur - expected_dur) > 0.35
                if kf_adjusted:
                    any_kf_adjusted = True
                    warnings.append(
                        f"Throw #{clip.index} stream-copy snapped to keyframe ({actual_dur:.2f}s vs requested {expected_dur:.2f}s); use GPU/CPU accurate encode for exact cuts."
                    )

                if wants_individual:
                    st_seg = final_seg_path.stat()
                    records.append(
                        ExportFileRecord(
                            kind="clip",
                            filename=final_seg_path.name,
                            path=str(final_seg_path),
                            duration=actual_dur,
                            size_bytes=st_seg.st_size,
                            clip_index=clip.index,
                            mtime_ns=st_seg.st_mtime_ns,
                            keyframe_adjusted=kf_adjusted,
                        )
                    )

            if wants_reel and segment_paths:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Export cancelled")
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
                desired_reel_name = f"{prefix}{scope_tag}{speed_tag}_reel.mp4"
                reel_path = _reserve_output_path(
                    out_dir=out_dir,
                    desired_name=desired_reel_name,
                    source_path=source_path,
                    source_fp=source_fp,
                    owners=owners,
                    reserved_names=reserved_names,
                    allow_overwrite_other_source=options.allow_overwrite_other_source,
                )
                reel_tmp_path = out_dir / f".{reel_path.stem}.{uuid.uuid4().hex[:8]}.tmp.mp4"
                temp_files_to_clean.append(reel_tmp_path)

                expected_reel_dur = sum(
                    m.duration if m.duration > 0 else (c.end_time - c.start_time) / options.playback_speed
                    for m, c in zip(segment_metas, clips)
                )
                reel_timeout = max(180.0, expected_reel_dur * 8.0)

                unique_sigs = {m.stream_signature for m in segment_metas}
                unique_encs = set(encoders_used)
                can_fast_concat = len(unique_sigs) == 1 and len(unique_encs) == 1

                reel_meta: Optional[_ValidatedMedia] = None
                if can_fast_concat:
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
                            str(reel_tmp_path),
                        ]
                        ok, _err = _run_ffmpeg(cmd, timeout=reel_timeout, cancel_event=cancel_event)
                        if ok:
                            cand_meta = _validate_exported_mp4(
                                reel_tmp_path, expect_audio=all(m.has_audio for m in segment_metas)
                            )
                            # Verify concat did not silently drop segments
                            if cand_meta is not None and (
                                expected_reel_dur <= 0.5
                                or cand_meta.duration >= expected_reel_dur * 0.85
                            ):
                                reel_meta = cand_meta
                    finally:
                        concat_list.unlink(missing_ok=True)

                if reel_meta is None:
                    # Heterogeneous codecs/dimensions or concat-copy validation failed:
                    # stitch through concat filtergraph with separate decoders per input.
                    ok_fg, err_fg, reel_meta = _stitch_reel_filtergraph(
                        ffmpeg=ffmpeg,
                        segment_paths=segment_paths,
                        segment_metas=segment_metas,
                        out_tmp_path=reel_tmp_path,
                        encode_mode=options.encode_mode,
                        use_nvenc=use_nvenc,
                        timeout_s=reel_timeout,
                        cancel_event=cancel_event,
                    )
                    if not ok_fg or reel_meta is None:
                        raise RuntimeError(
                            f"Failed to stitch highlight reel: {err_fg.strip() or 'invalid reel output'}"
                        )

                os.replace(reel_tmp_path, reel_path)
                owners[_owner_key(reel_path.name)] = source_fp
                owners_dirty = True
                st_reel = reel_path.stat()
                records.append(
                    ExportFileRecord(
                        kind="reel",
                        filename=reel_path.name,
                        path=str(reel_path),
                        duration=reel_meta.duration if reel_meta.duration > 0 else round(expected_reel_dur, 3),
                        size_bytes=st_reel.st_size,
                        clip_index=None,
                        mtime_ns=st_reel.st_mtime_ns,
                        keyframe_adjusted=any_kf_adjusted,
                    )
                )
        finally:
            if owners_dirty:
                _save_owner_manifest(out_dir, owners)
            for tf in temp_files_to_clean:
                tf.unlink(missing_ok=True)
            if temp_dir_ctx is not None:
                temp_dir_ctx.cleanup()

    unique_enc_summary = list(dict.fromkeys(encoders_used))
    encoder_summary = (
        unique_enc_summary[0]
        if len(unique_enc_summary) == 1
        else ("mixed: " + ", ".join(unique_enc_summary))
        if unique_enc_summary
        else options.encode_mode
    )

    if progress_cb:
        progress_cb(1.0, f"Exported {len(records)} file(s) to {out_dir}")

    return out_dir, encoder_summary, records, warnings


def export_session_clips(
    video: VideoInfo,
    options: ExportOptions,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[Path, str, list[ExportFileRecord]]:
    """Backwards-compatible wrapper returning (output_dir, encoder_used, files)."""
    out_dir, enc, records, _warnings = export_session_clips_detailed(
        video=video,
        options=options,
        progress_cb=progress_cb,
    )
    return out_dir, enc, records
