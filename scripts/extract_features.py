"""Extract versioned per-frame feature caches (.npz) for ThrowTCN training & evaluation."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from throwtrim.media import probe_video
from throwtrim.models import AnalyzeOptions
from throwtrim.recognition.features import (
    FEATURE_DIM,
    FEATURE_SCHEMA_V1,
    FEATURE_SCHEMA_V2_ISOTROPIC,
)
from throwtrim.recognition.pipeline import extract_video_data

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract validated ThrowTrim feature caches (.npz) for model training."
    )
    parser.add_argument("--videos-dir", type=Path, required=True, help="Directory containing source videos")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz caches")
    parser.add_argument("--analysis-fps", type=float, default=15.0, help="Target extraction FPS (default: 15.0)")
    parser.add_argument("--max-width", type=int, default=640, help="Max frame width (default: 640)")
    parser.add_argument(
        "--schema",
        choices=[FEATURE_SCHEMA_V1, FEATURE_SCHEMA_V2_ISOTROPIC],
        default=FEATURE_SCHEMA_V2_ISOTROPIC,
        help="Feature coordinate schema version (default: v2_isotropic)",
    )
    parser.add_argument("--no-audio", action="store_true", help="Disable audio feature extraction")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing .npz files")
    args = parser.parse_args()

    if not args.videos_dir.exists() or not args.videos_dir.is_dir():
        print(f"Videos directory not found: {args.videos_dir}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        p for p in args.videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        print(f"No videos found in {args.videos_dir}", file=sys.stderr)
        return 1

    opts = AnalyzeOptions(
        tracking_mode="auto",
        detection_backend="hybrid",
        use_audio=not args.no_audio,
        analysis_fps=args.analysis_fps,
        max_width=args.max_width,
    )

    t0 = time.perf_counter()
    extracted = 0
    failed = 0
    for idx, vp in enumerate(videos, start=1):
        out_npz = args.out_dir / f"{vp.stem}.npz"
        if out_npz.exists() and not args.overwrite:
            print(f"[{idx}/{len(videos)}] Skipping cached {vp.name}")
            continue
        print(f"[{idx}/{len(videos)}] Extracting {vp.name} (schema={args.schema}, fps={args.analysis_fps})...")
        try:
            info = probe_video(str(vp))
            data = extract_video_data(info, opts, feature_schema_version=args.schema)
            eff_dur = info.duration if info.duration > 0 else (float(data.times[-1]) if data.times.size else 0.0)
            np.savez_compressed(
                str(out_npz),
                times=data.times.astype(np.float64),
                features=data.features.astype(np.float32),
                pose_score=data.pose_score.astype(np.float32),
                motion_score=data.motion_score.astype(np.float32),
                audio_score=data.audio.throw_score.astype(np.float32),
                missing_pose_mask=data.missing_pose_mask.astype(np.bool_),
                pose_detected_ratio=np.array([data.pose_detected_ratio], dtype=np.float32),
                duration=np.array([eff_dur], dtype=np.float32),
                analysis_fps=np.array([args.analysis_fps], dtype=np.float32),
                feature_dim=np.array([FEATURE_DIM], dtype=np.int32),
                feature_schema_version=np.array([args.schema]),
            )
            extracted += 1
        except Exception as exc:
            failed += 1
            print(f"  Error extracting {vp.name}: {exc}", file=sys.stderr)

    print(
        f"Done in {time.perf_counter() - t0:.1f}s: extracted={extracted}, failed={failed}, out={args.out_dir}"
    )
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
