"""Generate a realistic synthetic 60fps baseball throwing session MP4 with audio.

Scenario (24.0s @ 60fps, 1280x720, 16kHz mono AAC audio):
- 4 baseball throws by the primary pitcher (center-left x~0.44):
  * Throw #1: release at 3.0s (standard throw, no post-throw marker)
  * Throw #2: release at 8.5s -> Hands Crossed Overhead (X) marker at 9.8s..10.9s
  * Throw #3: release at 14.0s (standard throw, no post-throw marker)
  * Throw #4: release at 19.5s -> Chest Clap + sharp audio clap spike at 20.9s..21.6s
- Distractors:
  * Background teammate jogging steadily along the left outfield fence (x=0.05..0.24)
  * Catcher crouching on the far right (x=0.86) receiving the ball
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np

from throwtrim.media import get_ffmpeg_exe

THROW_TIMES = (3.0, 8.5, 14.0, 19.5)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp01((x - edge0) / max(1e-6, edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def _draw_capsule(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int] = (22, 26, 30),
) -> None:
    cv2.line(img, p1, p2, outline, thickness=radius * 2 + 4, lineType=cv2.LINE_AA)
    cv2.line(img, p1, p2, color, thickness=radius * 2, lineType=cv2.LINE_AA)


def _build_background(w: int, h: int) -> np.ndarray:
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Dusk stadium sky gradient
    for y in range(int(h * 0.42)):
        frac = y / max(1, int(h * 0.42))
        bg[y, :] = (
            int(58 + 26 * frac),
            int(42 + 22 * frac),
            int(30 + 18 * frac),
        )
    # Outfield wall
    wall_y0, wall_y1 = int(h * 0.36), int(h * 0.50)
    bg[wall_y0:wall_y1, :] = (44, 66, 38)
    cv2.line(bg, (0, wall_y0), (w, wall_y0), (60, 175, 210), 4)

    # Turf grass
    bg[wall_y1 : int(h * 0.72), :] = (46, 98, 52)
    # Subtle mowed turf stripes
    for sx in range(0, w, 96):
        cv2.rectangle(bg, (sx, wall_y1), (min(w, sx + 48), int(h * 0.72)), (52, 108, 58), -1)

    # Infield dirt & pitching mound
    bg[int(h * 0.72) :, :] = (68, 98, 134)
    cv2.ellipse(bg, (int(w * 0.44), int(h * 0.80)), (170, 36), 0, 0, 360, (78, 112, 152), -1)
    # Pitching rubber
    cv2.rectangle(bg, (int(w * 0.42), int(h * 0.78)), (int(w * 0.46), int(h * 0.795)), (235, 238, 240), -1)
    # Foul line
    cv2.line(bg, (0, int(h * 0.88)), (w, int(h * 0.68)), (215, 222, 228), 3, cv2.LINE_AA)
    return bg


def _draw_pitcher(img: np.ndarray, t: float, w: int, h: int) -> tuple[int, int, bool]:
    """Draw primary pitcher with realistic throwing kinematics and post-throw gestures.

    Returns (ball_x, ball_y, ball_in_flight).
    """
    base_x = int(w * 0.44)
    hip_y = int(h * 0.58)
    sh_y = int(h * 0.41)
    head_y = int(h * 0.32)
    torso_h = hip_y - sh_y  # ~122px
    sh_half = int(torso_h * 0.34)

    # Default neutral athletic stance (facing right slightly toward catcher)
    stride_dx = 0.0
    torso_lean = 0.0
    leg_lift = 0.0

    # Relative angles for throwing (right) and glove (left) arms
    r_el_off = (-38.0, 28.0)
    r_wr_off = (-18.0, 56.0)
    l_el_off = (34.0, 26.0)
    l_wr_off = (48.0, 42.0)

    ball_in_flight = False
    ball_pos = (base_x, sh_y)

    # Check active throw window
    for t_rel in THROW_TIMES:
        dt = t - t_rel
        if -1.10 <= dt <= 0.75:
            if dt < -0.35:
                # Windup + leg lift + arm cocking back
                p = _smoothstep(-1.10, -0.35, dt)
                leg_lift = p * 44.0
                stride_dx = -12.0 * p
                torso_lean = -10.0 * p
                r_el_off = (-38.0 - 44.0 * p, 28.0 - 52.0 * p)
                r_wr_off = (-18.0 - 76.0 * p, 56.0 - 118.0 * p)
                l_el_off = (34.0 + 36.0 * p, 26.0 - 24.0 * p)
                l_wr_off = (48.0 + 52.0 * p, 42.0 - 44.0 * p)
            elif dt < 0.06:
                # Explosive arm acceleration -> ball release
                p = _smoothstep(-0.35, 0.06, dt)
                leg_lift = (1.0 - p) * 44.0
                stride_dx = -12.0 + 54.0 * p
                torso_lean = -10.0 + 32.0 * p
                # Whip right arm rapidly over the top from far back to extended forward release
                ang = math.radians(-155.0 + 175.0 * p)
                r_el_off = (math.cos(ang) * 58.0, math.sin(ang) * 52.0)
                r_wr_off = (math.cos(ang + 0.25) * 112.0, math.sin(ang + 0.25) * 108.0)
                l_el_off = (70.0 - 58.0 * p, 2.0 + 34.0 * p)
                l_wr_off = (100.0 - 94.0 * p, -2.0 + 52.0 * p)
            else:
                # Follow-through deceleration & recovery
                p = _smoothstep(0.06, 0.75, dt)
                stride_dx = 42.0 * (1.0 - p * 0.85)
                torso_lean = 22.0 * (1.0 - p)
                r_el_off = (52.0 * (1.0 - p) - 24.0 * p, 12.0 + 26.0 * p)
                r_wr_off = (96.0 * (1.0 - p) - 20.0 * p, 48.0 + 18.0 * p)
                l_el_off = (12.0 + 22.0 * p, 36.0 - 10.0 * p)
                l_wr_off = (6.0 + 42.0 * p, 50.0 - 8.0 * p)

        # Ball flight from release to catcher (0.0s .. 0.34s after release)
        if 0.0 <= dt <= 0.34:
            fp = dt / 0.34
            bx = int(base_x + 110 + fp * (w * 0.85 - (base_x + 110)))
            by = int(sh_y - 45 + fp * 95 - math.sin(fp * math.pi) * 24)
            ball_pos = (bx, by)
            ball_in_flight = True

    # Post-throw Marker Gesture #1: After Throw #2 (release 8.5s), Hands Crossed Overhead (X) at 9.8s..10.9s
    if 9.55 <= t <= 11.40:
        if t < 9.85:
            g = _smoothstep(9.55, 9.85, t)
        elif t <= 10.85:
            g = 1.0
        else:
            g = 1.0 - _smoothstep(10.85, 11.40, t)
        # Raise both elbows wide and cross wrists clearly above head!
        r_el_off = (r_el_off[0] * (1 - g) + (-68.0) * g, r_el_off[1] * (1 - g) + (-64.0) * g)
        r_wr_off = (r_wr_off[0] * (1 - g) + (28.0) * g, r_wr_off[1] * (1 - g) + (-132.0) * g)
        l_el_off = (l_el_off[0] * (1 - g) + (68.0) * g, l_el_off[1] * (1 - g) + (-64.0) * g)
        l_wr_off = (l_wr_off[0] * (1 - g) + (-28.0) * g, l_wr_off[1] * (1 - g) + (-132.0) * g)

    # Post-throw Marker Gesture #2: After Throw #4 (release 19.5s), Clap at chest at 20.85s..21.55s
    if 20.65 <= t <= 21.75:
        # Rapid open -> clap shut -> hold -> release
        if t < 20.92:
            # Spread hands wide before clapping
            s = _smoothstep(20.65, 20.92, t)
            r_el_off = (-72.0 * s + r_el_off[0] * (1 - s), 14.0 * s + r_el_off[1] * (1 - s))
            r_wr_off = (-104.0 * s + r_wr_off[0] * (1 - s), 6.0 * s + r_wr_off[1] * (1 - s))
            l_el_off = (72.0 * s + l_el_off[0] * (1 - s), 14.0 * s + l_el_off[1] * (1 - s))
            l_wr_off = (104.0 * s + l_wr_off[0] * (1 - s), 6.0 * s + l_wr_off[1] * (1 - s))
        elif t <= 21.35:
            # Snap hands together sharply in front of chest (peaks right around 21.15s)
            c = _smoothstep(20.92, 21.12, t)
            r_el_off = (-72.0 * (1 - c) + (-42.0) * c, 14.0)
            r_wr_off = (-104.0 * (1 - c) + (-4.0) * c, 6.0)
            l_el_off = (72.0 * (1 - c) + (42.0) * c, 14.0)
            l_wr_off = (104.0 * (1 - c) + (4.0) * c, 6.0)
        else:
            r = _smoothstep(21.35, 21.75, t)
            r_el_off = (-42.0 * (1 - r) + r_el_off[0] * r, 14.0 * (1 - r) + r_el_off[1] * r)
            r_wr_off = (-4.0 * (1 - r) + r_wr_off[0] * r, 6.0 * (1 - r) + r_wr_off[1] * r)
            l_el_off = (42.0 * (1 - r) + l_el_off[0] * r, 14.0 * (1 - r) + l_el_off[1] * r)
            l_wr_off = (4.0 * (1 - r) + l_wr_off[0] * r, 6.0 * (1 - r) + l_wr_off[1] * r)

    # Compute joint pixel positions
    hip_cx = int(base_x + stride_dx * 0.5)
    sh_cx = int(hip_cx + torso_lean)
    l_hip = (hip_cx + 18, hip_y)
    r_hip = (hip_cx - 18, hip_y)
    l_sh = (sh_cx + sh_half, sh_y)
    r_sh = (sh_cx - sh_half, sh_y)

    # Legs (baseball pants: chalk white/gray)
    l_knee = (int(l_hip[0] + 14 + stride_dx * 0.4), int(hip_y + 74 - leg_lift))
    l_foot = (int(l_knee[0] + 10 + stride_dx * 0.35), int(hip_y + 148 - leg_lift * 0.85))
    r_knee = (int(r_hip[0] - 8), int(hip_y + 76))
    r_foot = (int(r_knee[0] - 12), int(hip_y + 150))

    pants_col = (224, 228, 232)
    jersey_col = (48, 56, 150)  # Deep navy/red baseball jersey (BGR)
    skin_col = (165, 198, 232)
    glove_col = (44, 78, 128)

    _draw_capsule(img, r_hip, r_knee, 13, pants_col)
    _draw_capsule(img, r_knee, r_foot, 11, pants_col)
    _draw_capsule(img, l_hip, l_knee, 13, pants_col)
    _draw_capsule(img, l_knee, l_foot, 11, pants_col)

    # Torso jersey
    torso_pts = np.array(
        [
            [r_sh[0] - 10, r_sh[1] - 4],
            [l_sh[0] + 10, l_sh[1] - 4],
            [l_hip[0] + 8, l_hip[1] + 8],
            [r_hip[0] - 8, r_hip[1] + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(img, torso_pts, jersey_col, cv2.LINE_AA)
    cv2.polylines(img, [torso_pts], True, (24, 28, 34), 2, cv2.LINE_AA)

    # Head & baseball cap
    head_c = (sh_cx, int(head_y + abs(torso_lean) * 0.15))
    cv2.circle(img, head_c, 24, skin_col, -1, cv2.LINE_AA)
    cv2.circle(img, head_c, 24, (24, 28, 34), 2, cv2.LINE_AA)
    cv2.ellipse(img, (head_c[0], head_c[1] - 10), (26, 14), 0, 180, 360, (42, 46, 168), -1, cv2.LINE_AA)
    cv2.line(img, (head_c[0] + 6, head_c[1] - 11), (head_c[0] + 34, head_c[1] - 9), (42, 46, 168), 6, cv2.LINE_AA)

    # Arms
    r_el = (int(r_sh[0] + r_el_off[0]), int(r_sh[1] + r_el_off[1]))
    r_wr = (int(r_sh[0] + r_wr_off[0]), int(r_sh[1] + r_wr_off[1]))
    l_el = (int(l_sh[0] + l_el_off[0]), int(l_sh[1] + l_el_off[1]))
    l_wr = (int(l_sh[0] + l_wr_off[0]), int(l_sh[1] + l_wr_off[1]))

    _draw_capsule(img, l_sh, l_el, 10, jersey_col)
    _draw_capsule(img, l_el, l_wr, 9, skin_col)
    cv2.circle(img, l_wr, 14, glove_col, -1, cv2.LINE_AA)

    _draw_capsule(img, r_sh, r_el, 10, jersey_col)
    _draw_capsule(img, r_el, r_wr, 9, skin_col)
    cv2.circle(img, r_wr, 9, skin_col, -1, cv2.LINE_AA)

    return ball_pos[0], ball_pos[1], ball_in_flight


def _draw_distractors(img: np.ndarray, t: float, w: int, h: int) -> None:
    """Draw moving background teammate (left) and crouching catcher (far right)."""
    # 1. Background teammate pacing steadily along left outfield fence
    phase = 0.5 + 0.5 * math.sin(t * 0.9)
    tx = int(w * (0.06 + 0.16 * phase))
    ty = int(h * 0.49)
    bob = int(4 * math.sin(t * 6.0))
    cv2.circle(img, (tx, ty - 28 + bob), 9, (175, 195, 220), -1, cv2.LINE_AA)
    cv2.rectangle(img, (tx - 9, ty - 18 + bob), (tx + 9, ty + 14 + bob), (120, 128, 136), -1)
    swing = int(12 * math.sin(t * 6.0))
    cv2.line(img, (tx, ty + 14 + bob), (tx - swing, ty + 42), (190, 196, 200), 5, cv2.LINE_AA)
    cv2.line(img, (tx, ty + 14 + bob), (tx + swing, ty + 42), (190, 196, 200), 5, cv2.LINE_AA)

    # 2. Catcher on far right crouching and shifting glove
    cx = int(w * 0.87)
    cy = int(h * 0.62)
    shift = int(8 * math.sin(t * 2.2))
    cv2.circle(img, (cx, cy - 30 + shift // 2), 16, (48, 52, 62), -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 18, cy - 14), (cx + 18, cy + 32), (62, 68, 78), -1)
    cv2.circle(img, (cx - 26, cy - 2 + shift), 15, (42, 74, 118), -1, cv2.LINE_AA)


def _generate_audio_wav(wav_path: Path, duration: float, sample_rate: int = 16000) -> None:
    n_samples = int(duration * sample_rate)
    rng = np.random.default_rng(42)
    # Subtle outdoor field ambient bed
    audio = rng.normal(0.0, 0.005, size=n_samples).astype(np.float32)

    def add_pop(t_sec: float, amp: float, decay_s: float, bright: bool = True) -> None:
        s0 = int(t_sec * sample_rate)
        length = int(decay_s * 4.0 * sample_rate)
        s1 = min(n_samples, s0 + length)
        if s0 >= n_samples or s1 <= s0:
            return
        k = np.arange(s1 - s0, dtype=np.float32) / float(sample_rate)
        env = np.exp(-k / decay_s)
        burst = rng.normal(0.0, 1.0, size=s1 - s0).astype(np.float32)
        if bright:
            # Crisp near-camera hand clap (high-frequency snap)
            burst[1:] = burst[1:] - 0.88 * burst[:-1]
        else:
            # Deeper distant catcher leather glove thump
            kernel = np.ones(7, dtype=np.float32) / 7.0
            burst = np.convolve(burst, kernel, mode="same") + 0.35 * np.sin(2.0 * np.pi * 240.0 * k)
        audio[s0:s1] += amp * env * burst

    # Catcher glove pops ~0.32s after each throw release (softer, deeper leather thump)
    for t_rel in THROW_TIMES:
        add_pop(t_rel + 0.32, amp=0.34, decay_s=0.024, bright=False)

    # Sharp double hand clap right after Throw #4 (at 21.12s and 21.30s)
    add_pop(21.12, amp=0.95, decay_s=0.012, bright=True)
    add_pop(21.30, amp=0.90, decay_s=0.012, bright=True)

    pcm = np.clip(audio, -0.98, 0.98)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def generate_test_session(output_path: str | Path, fps: float = 60.0, duration: float = 24.0) -> Path:
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    n_frames = int(round(duration * fps))
    bg = _build_background(w, h)
    ffmpeg = get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="throwtrim_synth_") as td:
        td_p = Path(td)
        wav_path = td_p / "audio.wav"
        _generate_audio_wav(wav_path, duration=duration)

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for f_idx in range(n_frames):
                t = f_idx / fps
                frame = bg.copy()
                _draw_distractors(frame, t, w, h)
                bx, by, in_flight = _draw_pitcher(frame, t, w, h)
                if in_flight:
                    cv2.circle(frame, (bx, by), 7, (245, 245, 248), -1, cv2.LINE_AA)
                    cv2.circle(frame, (bx, by), 7, (45, 45, 195), 1, cv2.LINE_AA)
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg failed generating test session: {stderr}")

    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic 60fps baseball throwing session MP4.")
    parser.add_argument(
        "--output",
        default=".throwtrim_cache/test_throwing_session_60fps.mp4",
        help="Destination MP4 file path",
    )
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--duration", type=float, default=24.0)
    args = parser.parse_args()
    out = generate_test_session(args.output, fps=args.fps, duration=args.duration)
    print(f"Generated synthetic 60fps baseball session: {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
