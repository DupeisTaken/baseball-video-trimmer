from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import uuid
import webbrowser
from pathlib import Path
from typing import Optional, Sequence

from .detector import analyze_video
from .exporter import _paths_collide, _sanitize_prefix, export_session_clips_detailed
from .media import probe_video
from .models import (
    AnalyzeOptions,
    ExportClipSpec,
    ExportOptions,
    GestureType,
    ROIBox,
    SliceOptions,
)
from .slicer import slice_throws

ALL_GESTURES: tuple[GestureType, ...] = (
    "cross_overhead",
    "clap",
    "hands_up",
    "one_hand_high",
    "audio_clap",
)
DEFAULT_VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


def _parse_roi(val: Optional[str]) -> Optional[ROIBox]:
    if not val:
        return None
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be 4 comma-separated floats: x,y,w,h (0..1)")
    try:
        x, y, w, h = (float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI values must be valid numbers") from exc
    return ROIBox(x=x, y=y, w=w, h=h).clamped()


def _parse_gestures(val: str) -> list[GestureType]:
    if not val or val.strip().lower() == "none":
        return []
    if val.strip().lower() == "all":
        return list(ALL_GESTURES)
    chosen: list[GestureType] = []
    for raw in val.split(","):
        g = raw.strip()
        if not g:
            continue
        if g not in ALL_GESTURES:
            raise argparse.ArgumentTypeError(
                f"Unknown gesture '{g}'. Valid options: {', '.join(ALL_GESTURES)}"
            )
        if g not in chosen:
            chosen.append(g)  # type: ignore[arg-type]
    return chosen


def _add_analysis_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--tracking-mode",
        choices=["auto", "roi", "full_frame"],
        default="auto",
        help="Thrower tracking mode (default: auto)",
    )
    p.add_argument(
        "--backend",
        choices=["hybrid", "pose_only", "motion_audio"],
        default="hybrid",
        help="Detection backend (default: hybrid)",
    )
    p.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Thrower Focus Zone normalized box as x,y,w,h (e.g. 0.25,0.1,0.5,0.85)",
    )
    p.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable audio glove-pop / clap analysis",
    )
    p.add_argument(
        "--analysis-fps",
        type=float,
        default=15.0,
        help="Analysis sample rate in FPS (default: 15.0)",
    )
    p.add_argument(
        "--max-width",
        type=int,
        default=640,
        help="Max analysis frame width in px (default: 640)",
    )


def _add_slice_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--sensitivity", type=float, default=0.55, help="Detection sensitivity 0.1..0.95")
    p.add_argument("--min-gap", type=float, default=2.0, help="Min seconds between throws")
    p.add_argument(
        "--tightness",
        choices=["full_motion", "tight_mechanics", "include_flight"],
        default="full_motion",
        help="Trim tightness preset",
    )
    p.add_argument("--pre-pad", type=float, default=0.55, help="Extra lead-in padding (s)")
    p.add_argument("--post-pad", type=float, default=0.70, help="Extra follow-through padding (s)")
    p.add_argument("--min-duration", type=float, default=0.70, help="Min clip duration (s)")
    p.add_argument("--max-duration", type=float, default=16.0, help="Max clip duration (s)")
    p.add_argument(
        "--gesture-filter",
        choices=["all", "include_only", "exclude_marked"],
        default="all",
        help="Post-throw gesture highlight filter mode",
    )
    p.add_argument(
        "--gestures",
        type=str,
        default="all",
        help="Comma-separated post-throw gestures (cross_overhead,clap,hands_up,one_hand_high,audio_clap) or 'all'/'none'",
    )
    p.add_argument("--gesture-threshold", type=float, default=0.55, help="Gesture confidence threshold")
    p.add_argument("--gesture-window-start", type=float, default=0.45, help="Seconds after release to start gesture scan")
    p.add_argument("--gesture-window-end", type=float, default=6.0, help="Seconds after release to end gesture scan")
    p.add_argument(
        "--keep-gesture-in-clip",
        action="store_true",
        help="Do NOT trim out the post-throw marker gesture from the clip tail",
    )
    p.add_argument("--gesture-cut-buffer", type=float, default=0.15, help="Buffer (s) before gesture onset when excluding gesture")


def _add_export_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--output-mode",
        choices=["individual", "reel", "both"],
        default="both",
        help="Export individual clips, stitched highlight reel, or both",
    )
    p.add_argument(
        "--clip-scope",
        choices=["kept", "highlights_only"],
        default="kept",
        help="Export all kept clips or highlights only",
    )
    p.add_argument(
        "--encode-mode",
        choices=["accurate_gpu", "accurate_cpu", "stream_copy"],
        default="accurate_gpu",
        help="Video export encoder mode",
    )
    p.add_argument("--speed", type=float, default=1.0, help="Playback speed (1.0, 0.5, 0.25)")
    p.add_argument("--burn-numbers", action="store_true", help="Burn clip numbers (#1, #2, ...) into video")
    p.add_argument("--output-dir", type=str, default=None, help="Output directory")
    p.add_argument("--prefix", type=str, default=None, help="Output filename prefix")


def _build_options(args: argparse.Namespace) -> tuple[AnalyzeOptions, SliceOptions]:
    an_opts = AnalyzeOptions(
        tracking_mode=args.tracking_mode,
        detection_backend=args.backend,
        roi=_parse_roi(args.roi),
        use_audio=not args.no_audio,
        analysis_fps=args.analysis_fps,
        max_width=args.max_width,
    )
    sl_opts = SliceOptions(
        sensitivity=args.sensitivity,
        min_throw_gap=args.min_gap,
        tightness=args.tightness,
        pre_pad=args.pre_pad,
        post_pad=args.post_pad,
        min_clip_duration=args.min_duration,
        max_clip_duration=args.max_duration,
        gesture_filter_mode=args.gesture_filter,
        enabled_gestures=_parse_gestures(args.gestures),
        gesture_threshold=args.gesture_threshold,
        gesture_window_start=args.gesture_window_start,
        gesture_window_end=args.gesture_window_end,
        exclude_gesture_from_clip=not args.keep_gesture_in_clip,
        gesture_cut_buffer=args.gesture_cut_buffer,
    )
    return an_opts, sl_opts


def _build_export_options(args: argparse.Namespace, clips, output_dir: Optional[str] = None, prefix: Optional[str] = None) -> ExportOptions:
    specs = [
        ExportClipSpec(
            id=c.id,
            index=c.index,
            start_time=c.start_time,
            end_time=c.end_time,
            kept=c.kept,
            is_highlight=c.is_highlight,
        )
        for c in clips
    ]
    return ExportOptions(
        output_mode=args.output_mode,
        clip_scope=args.clip_scope,
        encode_mode=args.encode_mode,
        playback_speed=args.speed,
        burn_clip_numbers=args.burn_numbers,
        output_dir=output_dir if output_dir is not None else args.output_dir,
        filename_prefix=prefix if prefix is not None else args.prefix,
        clips=specs,
    )


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    url = f"http://{args.host}:{args.port}"
    print(f"ThrowTrim workbench running at {url}")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    uvicorn.run("throwtrim.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    an_opts, sl_opts = _build_options(args)
    video_path = Path(args.video).expanduser()
    if args.json_out:
        out_p = Path(args.json_out).expanduser()
        if _paths_collide(video_path, out_p):
            print(
                f"Refusing to write --json-out to input video path: {out_p}",
                file=sys.stderr,
            )
            return 2

    info = probe_video(args.video)
    signals = analyze_video(info, an_opts)
    eff_dur = info.duration if info.duration > 0 else (signals.times[-1] if signals.times else 0.0)
    clips = slice_throws(signals, eff_dur, sl_opts)

    print(
        f"Video: {info.filename} | {eff_dur:.2f}s | {info.fps:.2f}fps | "
        f"{info.display_width}x{info.display_height} ({info.codec})"
    )
    print(
        f"Analyzed in {signals.processing_seconds:.2f}s | backend={signals.effective_backend} | "
        f"pose={signals.pose_detected_ratio * 100:.0f}% | throws={len(clips)}"
    )
    for c in clips:
        g_str = ", ".join(f"{g.gesture}@{g.start_time:.2f}s({g.confidence:.2f})" for g in c.gestures) or "-"
        status = "KEEP" if c.kept else "SKIP"
        mark = "*" if c.is_highlight else " "
        trim_tag = " [gesture-cut]" if c.gesture_trimmed else ""
        print(
            f"  #{c.index:02d} [{status}]{mark} {c.start_time:6.2f}s -> {c.end_time:6.2f}s "
            f"(peak {c.peak_time:6.2f}s, conf {c.confidence:.2f}) gestures={g_str}{trim_tag}"
        )

    if args.json_out:
        out_p = Path(args.json_out).expanduser().resolve()
        if _paths_collide(Path(info.path), out_p):
            print(
                f"Refusing to write --json-out to input video path: {out_p}",
                file=sys.stderr,
            )
            return 2
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "video": info.model_dump(),
            "analyze_options": an_opts.model_dump(),
            "slice_options": sl_opts.model_dump(),
            "clips": [c.model_dump() for c in clips],
            "signals_summary": {
                "effective_backend": signals.effective_backend,
                "model_version": signals.model_version,
                "pose_detected_ratio": signals.pose_detected_ratio,
                "effective_roi": signals.effective_roi.model_dump() if signals.effective_roi else None,
                "processing_seconds": signals.processing_seconds,
            },
        }
        tmp_p = out_p.parent / f".{out_p.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_p, out_p)
        finally:
            tmp_p.unlink(missing_ok=True)
        print(f"Saved report to {out_p}")
    return 0


def _cmd_trim(args: argparse.Namespace) -> int:
    an_opts, sl_opts = _build_options(args)
    info = probe_video(args.video)
    signals = analyze_video(info, an_opts)
    eff_dur = info.duration if info.duration > 0 else (signals.times[-1] if signals.times else 0.0)
    clips = slice_throws(signals, eff_dur, sl_opts)

    kept_count = sum(1 for c in clips if c.kept)
    print(f"Detected {len(clips)} throw(s) ({kept_count} kept) in {info.filename}")
    if not clips or kept_count == 0:
        print("No kept clips matched the current filter settings.")
        return 1

    exp_opts = _build_export_options(args, clips)
    try:
        out_dir, enc, files, warnings = export_session_clips_detailed(info, exp_opts)
    except ValueError as exc:
        print(str(exc))
        return 1
    print(f"Exported {len(files)} file(s) to {out_dir} using {enc}:")
    for f in files:
        print(f"  [{f.kind:4s}] {f.filename} ({f.duration:.2f}s, {f.size_bytes / 1024:.0f} KB)")
    for w in warnings:
        print(f"  [warn] {w}", file=sys.stderr)
    return 0


def _is_generated_trimmed_path(path: Path, root: Optional[Path] = None) -> bool:
    if root is not None:
        try:
            rel_parts = path.resolve().relative_to(root.resolve()).parent.parts
            return any(part.lower().endswith("_trimmed") for part in rel_parts)
        except ValueError:
            pass
    return path.parent.name.lower().endswith("_trimmed")


def _collect_batch_videos(inputs: Sequence[str], recursive: bool, exts: set[str]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(it):
                if child.is_file() and child.suffix.lower() in exts:
                    if recursive and _is_generated_trimmed_path(child, root=p):
                        continue
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
        else:
            for m in sorted(glob.glob(item, recursive=recursive)):
                mp = Path(m)
                if mp.is_file() and mp.suffix.lower() in exts:
                    if recursive and _is_generated_trimmed_path(mp):
                        continue
                    rp = mp.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
    return found


def _reserve_unique_name(base: str, used_keys: set[str]) -> str:
    clean = _sanitize_prefix(base)
    cand = clean
    n = 2
    while (cand.lower() if os.name == "nt" else cand) in used_keys:
        cand = f"{clean}_{n}"
        n += 1
    used_keys.add(cand.lower() if os.name == "nt" else cand)
    return cand


def _cmd_batch(args: argparse.Namespace) -> int:
    exts = {
        e.strip().lower() if e.strip().startswith(".") else f".{e.strip().lower()}"
        for e in args.extensions.split(",")
        if e.strip()
    } or DEFAULT_VIDEO_EXTS
    videos = _collect_batch_videos(args.inputs, recursive=args.recursive, exts=exts)
    if not videos:
        print("No video files matched the provided batch inputs.")
        return 1

    an_opts, sl_opts = _build_options(args)
    succeeded = 0
    failed = 0
    total_exported = 0
    reserved_dirs: set[str] = set()
    for idx, vp in enumerate(videos, start=1):
        print(f"\n[{idx}/{len(videos)}] Processing {vp.name}...")
        try:
            info = probe_video(str(vp))
            signals = analyze_video(info, an_opts)
            eff_dur = info.duration if info.duration > 0 else (signals.times[-1] if signals.times else 0.0)
            clips = slice_throws(signals, eff_dur, sl_opts)
            kept = [c for c in clips if c.kept]
            if args.clip_scope == "highlights_only":
                kept = [c for c in kept if c.is_highlight]
            if not kept:
                print(f"  Skipped export: 0 matching clips (detected {len(clips)} throws)")
                continue

            if args.output_dir:
                root_out = Path(args.output_dir).expanduser().resolve()
                unique_sub = _reserve_unique_name(vp.stem, reserved_dirs)
                sub_out = str(root_out / unique_sub)
                file_prefix = args.prefix or unique_sub
            else:
                parent_base = str(vp.parent.resolve())
                desired_dir_name = f"{_sanitize_prefix(args.prefix or vp.stem)}_trimmed"
                unique_dir_name = desired_dir_name
                n = 2
                while (
                    f"{parent_base}::{unique_dir_name}".lower()
                    if os.name == "nt"
                    else f"{parent_base}::{unique_dir_name}"
                ) in reserved_dirs:
                    unique_dir_name = f"{_sanitize_prefix(args.prefix or vp.stem)}_{n}_trimmed"
                    n += 1
                reserved_dirs.add(
                    f"{parent_base}::{unique_dir_name}".lower()
                    if os.name == "nt"
                    else f"{parent_base}::{unique_dir_name}"
                )
                sub_out = str(vp.parent.resolve() / unique_dir_name)
                file_prefix = args.prefix or vp.stem

            exp_opts = _build_export_options(args, clips, output_dir=sub_out, prefix=file_prefix)
            out_dir, enc, files, warnings = export_session_clips_detailed(info, exp_opts)
            print(f"  Exported {len(files)} file(s) -> {out_dir} ({enc})")
            for w in warnings:
                print(f"  [warn] {w}", file=sys.stderr)
            succeeded += 1
            total_exported += len(files)
        except Exception as exc:
            failed += 1
            print(f"  Error processing {vp.name}: {exc}", file=sys.stderr)

    print(
        f"\nBatch complete: {succeeded}/{len(videos)} video(s) exported, "
        f"{failed} failed, {total_exported} total file(s)."
    )
    if failed > 0:
        return 2 if succeeded > 0 else 1
    return 0 if succeeded > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="throwtrim",
        description="ThrowTrim: auto-trimmer & post-throw gesture highlight filter for baseball videos.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch local ThrowTrim web workbench")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--no-browser", action="store_true")
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    p_an = sub.add_parser("analyze", help="Analyze a video and print detected throws & gestures")
    p_an.add_argument("video", help="Path to video file")
    _add_analysis_args(p_an)
    _add_slice_args(p_an)
    p_an.add_argument("--json-out", default=None, help="Write JSON report to path")
    p_an.set_defaults(func=_cmd_analyze)

    p_trim = sub.add_parser("trim", help="Analyze and export trimmed throws/highlight reel")
    p_trim.add_argument("video", help="Path to video file")
    _add_analysis_args(p_trim)
    _add_slice_args(p_trim)
    _add_export_args(p_trim)
    p_trim.set_defaults(func=_cmd_trim)

    p_batch = sub.add_parser("batch", help="Batch-trim a folder or glob of baseball videos")
    p_batch.add_argument("inputs", nargs="+", help="Files, folders, or glob patterns")
    p_batch.add_argument("--recursive", action="store_true", help="Recurse into subdirectories")
    p_batch.add_argument(
        "--extensions",
        default=".mp4,.mov,.m4v,.mkv",
        help="Comma-separated extensions to include",
    )
    _add_analysis_args(p_batch)
    _add_slice_args(p_batch)
    _add_export_args(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
