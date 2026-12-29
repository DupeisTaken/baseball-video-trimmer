# ThrowTrim

Local web workbench and CLI tool that automatically detects, trims, filters, and exports baseball throwing clips from continuous bullpen, long-toss, pulldown, and single-throw recordings.

Built for high-frame-rate phone and camera footage (`60fps`, `120fps`, `240fps` `.MOV`/`.mp4`, HEVC/H.265, VFR, rotation metadata) with bundled FFmpeg + PyAV, MediaPipe Pose kinematics (WebGPU GPU delegate with automatic CPU fallback), localized motion tracking, optional audio glove-pop/clap analysis, and CUDA + NVIDIA NVENC GPU acceleration with automatic CPU `libx264` fallback.

## Features

- **Flexible Detection & Tracking**
  - **Tracking modes:** `auto` (locks onto the primary thrower and ignores teammates/catchers), `roi` (draw a Thrower Focus Zone directly on the video frame), and `full_frame` (tracks running long-toss/pulldown/infield throws).
  - **Detection backends:** `hybrid` (pose arm-whip kinematics + localized ROI motion + optional audio cue), `pose_only`, and `motion_audio`.
  - **Instant live re-slicing (<50ms):** Per-frame signals are cached after one scan so adjusting tightness presets (`full_motion`, `tight_mechanics`, `include_flight`), `sensitivity`, `min_throw_gap`, `pre_pad`, `post_pad`, `min_clip_duration`, `max_clip_duration`, or gesture filters updates immediately without re-scanning the video.
- **Post-Throw Highlight Marker Filters**
  - Detect and combine up to 5 post-throw marker gestures performed right after a throw:
    1. `cross_overhead` — Hands Crossed Overhead (X)
    2. `clap` — Clap / Glove Slap (wrists converging at chest + optional audio impulse)
    3. `hands_up` — Both Hands Raised Overhead
    4. `one_hand_high` — One Hand Raised High (easy when wearing a baseball glove)
    5. `audio_clap` — Sharp Audio Clap / Double-Pop
  - **Filter modes:** `all` (keep all throws, tag highlights), `include_only` (keep only marked highlights), `exclude_marked` (drop marked throws).
  - **Auto-cut marker from clip tail:** Enabled by default (`exclude_gesture_from_clip=True`) to end the clip cleanly `gesture_cut_buffer` seconds before the marker gesture starts so highlight reels stay clean.
- **Export Options**
  - **Output modes:** `individual`, `reel` (single stitched highlight reel), or `both`.
  - **Clip scope:** `kept` or `highlights_only`.
  - **Encoders:** `accurate_gpu` (`h264_nvenc` with automatic `libx264` fallback), `accurate_cpu` (`libx264`), or `stream_copy` (fast lossless keyframe-snapped).
  - **Playback speed:** `1.0x` real-time, `0.5x` slow-mo, or `0.25x` slow-mo (proper `trim`/`setpts` + chained `atempo` audio).
  - Optional burn-in clip numbers (`#1`, `#2`, ...), custom output folder, and filename prefix.
- **Local Web Workbench + CLI Batch Mode**
  - Open files directly by local or NAS UNC path (e.g., `\\YOUR-NAS\Videos\Baseball\...`) without duplicating multi-GB `.MOV` files, browse folders newest-first (optionally setting `THROWTRIM_DEFAULT_DIR`), or drag-and-drop upload with live upload and GPU proxy progress bars.
  - Interactive dual-track canvas timeline (arm-whip waveform + release peaks + draggable clip edges + post-throw marker track) and keyboard shortcuts (`Space`, `Left`/`Right`, `Up`/`Down`, `K`).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

The first pose analysis automatically downloads and caches MediaPipe's `pose_landmarker_lite.task` model under `.throwtrim_cache/models/` (falling back gracefully to motion + audio if offline).

## Usage

### Local Web Workbench

```powershell
.\.venv\Scripts\python -m throwtrim serve --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in your browser. You can also deep-link a local or NAS file via query string:

```text
http://127.0.0.1:8765/?path=E:\clips\bullpen.mov&autoAnalyze=1
```

### CLI Commands

Analyze a video and print detected throws & post-throw markers:

```powershell
.\.venv\Scripts\python -m throwtrim analyze "E:\clips\bullpen.mov" --tracking-mode auto --json-out report.json
```

Trim and export only throws marked with Hands Crossed Overhead (X) or a Clap into a `0.5x` slow-mo highlight reel:

```powershell
.\.venv\Scripts\python -m throwtrim trim "E:\clips\bullpen.mov" `
  --gesture-filter include_only `
  --gestures cross_overhead,clap,audio_clap `
  --output-mode reel `
  --encode-mode accurate_gpu `
  --speed 0.5 `
  --burn-numbers `
  --output-dir "E:\exports\bullpen_highlights"
```

Batch-process an entire folder (or NAS archive):

```powershell
.\.venv\Scripts\python -m throwtrim batch "\\YOUR-NAS\Videos\Baseball" `
  --output-mode both `
  --encode-mode accurate_gpu `
  --output-dir "E:\exports\mechanics_batch"
```

Run `python -m throwtrim <serve|analyze|trim|batch> --help` to see all available flags.

## Testing

Generate the synthetic 60fps baseball throwing session and run the test suite:

```powershell
.\.venv\Scripts\python -m scripts.generate_test_session
.\.venv\Scripts\pytest -v
```

### Training & Feature Extraction

Extract versioned `.npz` feature caches from a folder of labeled videos and run nested cross-validation training:

```powershell
.\.venv\Scripts\python -m scripts.extract_features --videos-dir "E:\dataset\videos" --out-dir "E:\dataset\features" --schema v2_isotropic
.\.venv\Scripts\python -m scripts.train_throw_model --labels-dir "E:\dataset\labels" --features-dir "E:\dataset\features" --out-weights throwtrim/recognition/weights/throw_tcn_v2.npz
```
