from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

TrackingMode = Literal["auto", "roi", "full_frame"]
DetectionBackend = Literal["hybrid", "pose_only", "motion_audio"]
TightnessPreset = Literal["full_motion", "tight_mechanics", "include_flight"]
GestureType = Literal[
    "cross_overhead",
    "clap",
    "hands_up",
    "one_hand_high",
    "audio_clap",
]
GestureFilterMode = Literal["all", "include_only", "exclude_marked"]
OutputMode = Literal["individual", "reel", "both"]
ClipScope = Literal["kept", "highlights_only"]
EncodeMode = Literal["accurate_gpu", "accurate_cpu", "stream_copy"]

GESTURE_LABELS: dict[str, str] = {
    "cross_overhead": "Hands Crossed Overhead (X)",
    "clap": "Clap / Glove Slap",
    "hands_up": "Both Hands Raised",
    "one_hand_high": "One Hand Raised High",
    "audio_clap": "Sharp Audio Clap",
}


class ROIBox(BaseModel):
    """Normalized [0..1] bounding box for the primary thrower zone."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    def clamped(self) -> "ROIBox":
        x = max(0.0, min(0.95, self.x))
        y = max(0.0, min(0.95, self.y))
        w = max(0.05, min(1.0 - x, self.w))
        h = max(0.05, min(1.0 - y, self.h))
        return ROIBox(x=x, y=y, w=w, h=h)


class VideoInfo(BaseModel):
    session_id: str
    path: str
    filename: str
    duration: float
    fps: float
    width: int
    height: int
    display_width: int
    display_height: int
    rotation: int = 0
    codec: str = ""
    has_audio: bool = False
    file_size_bytes: int = 0
    is_high_fps: bool = False
    is_hevc: bool = False
    preview_url: str = ""
    proxy_generated: bool = False
    proxy_error: Optional[str] = None
    preview_fps: float = 0.0
    video_stream_index: int = 0
    audio_stream_index: Optional[int] = None
    video_start_time: float = 0.0
    audio_start_time: float = 0.0
    transfer_characteristics: str = ""
    is_hdr: bool = False


class AnalyzeOptions(BaseModel):
    tracking_mode: TrackingMode = "auto"
    detection_backend: DetectionBackend = "hybrid"
    roi: Optional[ROIBox] = None
    use_audio: bool = True
    analysis_fps: float = Field(default=15.0, ge=6.0, le=30.0)
    max_width: int = Field(default=640, ge=240, le=1280)


class SliceOptions(BaseModel):
    sensitivity: float = Field(default=0.55, ge=0.1, le=0.95)
    min_throw_gap: float = Field(default=2.0, ge=0.5, le=15.0)
    tightness: TightnessPreset = "full_motion"
    pre_pad: float = Field(default=0.55, ge=0.0, le=5.0)
    post_pad: float = Field(default=0.7, ge=0.0, le=5.0)
    min_clip_duration: float = Field(default=0.7, ge=0.2, le=5.0)
    max_clip_duration: float = Field(default=16.0, ge=2.0, le=30.0)
    gesture_filter_mode: GestureFilterMode = "all"
    enabled_gestures: list[GestureType] = Field(
        default_factory=lambda: [
            "cross_overhead",
            "clap",
            "hands_up",
            "one_hand_high",
            "audio_clap",
        ]
    )
    gesture_threshold: float = Field(default=0.55, ge=0.2, le=0.95)
    gesture_window_start: float = Field(default=0.45, ge=0.1, le=3.0)
    gesture_window_end: float = Field(default=6.0, ge=1.0, le=15.0)
    exclude_gesture_from_clip: bool = True
    gesture_cut_buffer: float = Field(default=0.15, ge=0.0, le=1.5)

    @model_validator(mode="after")
    def _validate_duration_bounds(self) -> "SliceOptions":
        if self.min_clip_duration > self.max_clip_duration:
            self.max_clip_duration = self.min_clip_duration
        return self


class GestureEvent(BaseModel):
    gesture: GestureType
    label: str
    start_time: float
    peak_time: float
    end_time: float
    confidence: float


class ThrowClip(BaseModel):
    id: str
    index: int
    start_time: float
    peak_time: float
    end_time: float
    raw_start_time: float
    raw_end_time: float
    confidence: float
    pose_peak: float = 0.0
    motion_peak: float = 0.0
    audio_peak: float = 0.0
    gestures: list[GestureEvent] = Field(default_factory=list)
    is_highlight: bool = False
    gesture_trimmed: bool = False
    kept: bool = True
    filter_reason: str = "Kept"
    manual_override: bool = False


class TimelineSignals(BaseModel):
    """Per-frame signals cached from analysis so re-slicing and filtering are instant."""

    times: list[float]
    throw_score: list[float]
    activity_score: list[float] = Field(default_factory=list)
    pose_score: list[float]
    motion_score: list[float]
    audio_score: list[float]
    gesture_scores: dict[str, list[float]] = Field(default_factory=dict)
    pose_detected_ratio: float = 0.0
    effective_backend: str = "hybrid"
    model_version: str = ""
    effective_roi: Optional[ROIBox] = None
    analysis_fps: float = 15.0
    processing_seconds: float = 0.0


class AnalysisResult(BaseModel):
    session_id: str
    video: VideoInfo
    analyze_options: AnalyzeOptions
    slice_options: SliceOptions
    signals: TimelineSignals
    clips: list[ThrowClip]
    analysis_revision: int = 0
    slice_revision: int = 0


class ExportClipSpec(BaseModel):
    id: str
    index: int
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    kept: bool = True
    is_highlight: bool = False


class ExportOptions(BaseModel):
    output_mode: OutputMode = "both"
    clip_scope: ClipScope = "kept"
    encode_mode: EncodeMode = "accurate_gpu"
    playback_speed: float = Field(default=1.0, ge=0.1, le=2.0)
    burn_clip_numbers: bool = False
    output_dir: Optional[str] = None
    filename_prefix: Optional[str] = None
    clips: list[ExportClipSpec] = Field(default_factory=list)
    allow_overwrite_other_source: bool = False


class ExportFileRecord(BaseModel):
    kind: Literal["clip", "reel"]
    filename: str
    path: str
    duration: float
    size_bytes: int
    clip_index: Optional[int] = None
    mtime_ns: int = 0
    keyframe_adjusted: bool = False


class ExportJobStatus(BaseModel):
    job_id: str
    session_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float = 0.0
    message: str = ""
    output_dir: str = ""
    encoder_used: str = ""
    files: list[ExportFileRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class AnalyzeJobStatus(BaseModel):
    job_id: str
    session_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float = 0.0
    message: str = ""
    result: Optional[AnalysisResult] = None
    error: Optional[str] = None


class OpenPathRequest(BaseModel):
    path: str
    generate_proxy: bool = True


class AnalyzeRequest(BaseModel):
    analyze_options: AnalyzeOptions = Field(default_factory=AnalyzeOptions)
    slice_options: SliceOptions = Field(default_factory=SliceOptions)


class OpenJobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float = 0.0
    message: str = ""
    session_id: Optional[str] = None
    video: Optional[VideoInfo] = None
    analysis: Optional[AnalysisResult] = None
    error: Optional[str] = None
