from __future__ import annotations

import asyncio
import mimetypes
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .detector import analyze_video
from .exporter import export_session_clips
from .media import (
    UPLOAD_DIR,
    check_drawtext_available,
    check_nvenc_available,
    ensure_cache_dirs,
    ensure_preview_proxy,
    get_pose_model_path,
    probe_video,
)
from .models import (
    AnalysisResult,
    AnalyzeJobStatus,
    AnalyzeOptions,
    AnalyzeRequest,
    ExportJobStatus,
    ExportOptions,
    OpenJobStatus,
    OpenPathRequest,
    SliceOptions,
    TimelineSignals,
    VideoInfo,
)
from .slicer import slice_throws

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"}
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_UPLOAD_BYTES = int(os.environ.get("THROWTRIM_MAX_UPLOAD_BYTES", str(4 * 1024 * 1024 * 1024)))
MAX_STORED_JOBS = 50


@dataclass
class _SessionState:
    session_id: str
    video: VideoInfo
    preview_path: Path
    signals: Optional[TimelineSignals] = None
    analysis: Optional[AnalysisResult] = None


class _Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[str, _SessionState] = {}
        self.open_jobs: OrderedDict[str, OpenJobStatus] = OrderedDict()
        self.analyze_jobs: OrderedDict[str, AnalyzeJobStatus] = OrderedDict()
        self.export_jobs: OrderedDict[str, ExportJobStatus] = OrderedDict()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="throwtrim")

    def put_open_job(self, job: OpenJobStatus) -> None:
        self.open_jobs[job.job_id] = job
        while len(self.open_jobs) > MAX_STORED_JOBS:
            self.open_jobs.popitem(last=False)

    def put_analyze_job(self, job: AnalyzeJobStatus) -> None:
        self.analyze_jobs[job.job_id] = job
        while len(self.analyze_jobs) > MAX_STORED_JOBS:
            self.analyze_jobs.popitem(last=False)

    def put_export_job(self, job: ExportJobStatus) -> None:
        self.export_jobs[job.job_id] = job
        while len(self.export_jobs) > MAX_STORED_JOBS:
            self.export_jobs.popitem(last=False)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return cleaned or "video.mp4"


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse HTTP Range header into inclusive (start, end) byte offsets."""
    err_headers = {"Content-Range": f"bytes */{file_size}"}
    m = re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())
    if not m:
        raise HTTPException(status_code=416, detail="Invalid Range header", headers=err_headers)
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        raise HTTPException(status_code=416, detail="Empty Range header", headers=err_headers)

    if not start_s:
        # Suffix byte range: bytes=-N
        suffix = int(end_s)
        if suffix <= 0:
            raise HTTPException(status_code=416, detail="Invalid suffix range", headers=err_headers)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(
            status_code=416,
            detail="Requested range not satisfiable",
            headers=err_headers,
        )
    end = min(end, file_size - 1)
    return start, end


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 512 * 1024) -> Iterator[bytes]:
    remaining = end - start + 1
    with open(path, "rb") as f:
        f.seek(start)
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _clean_user_path(raw: str) -> str:
    """Clean matching outer quotes, whitespace, invisible Windows Unicode marks, and file:// URIs."""
    s = (raw or "").strip()
    s = re.sub(r"[\u200e\u200f\u202a-\u202e\ufeff]", "", s).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if s.lower().startswith("file://"):
        rest = unquote(s[7:])
        if os.name == "nt":
            if rest.startswith("/") and len(rest) > 2 and rest[2] == ":":
                # file:///E:/path -> E:\path
                s = rest[1:].replace("/", "\\")
            elif len(rest) > 1 and rest[1] == ":":
                # file://E:/path -> E:\path
                s = rest.replace("/", "\\")
            elif rest.lower().startswith("localhost/"):
                s = rest[10:].replace("/", "\\")
            else:
                # file://NAS/share/file -> \\NAS\share\file
                s = "\\\\" + rest.lstrip("/").replace("/", "\\")
        else:
            s = "/" + rest.lstrip("/")
    return s


def _register_video(
    store: _Store,
    path_str: str,
    generate_proxy: bool = True,
    progress_cb=None,
) -> _SessionState:
    ensure_cache_dirs()
    cleaned = _clean_user_path(path_str)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Empty video path.")
    candidate = Path(cleaned).expanduser()
    if candidate.exists() and candidate.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"That is a folder, not a video file. Use Browse folders to pick a video inside: {candidate}",
        )
    try:
        if progress_cb:
            progress_cb(0.05, f"Reading video metadata for {candidate.name}...")
        info = probe_video(cleaned)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read video: {exc}") from exc

    preview_path = Path(info.path)
    if generate_proxy:
        proxy = ensure_preview_proxy(info, progress_cb=progress_cb)
        if proxy != preview_path:
            preview_path = proxy
            info.proxy_generated = True

    with store.lock:
        existing = store.sessions.get(info.session_id)
        if existing is not None and existing.video.path == info.path:
            existing.video = info
            existing.preview_path = preview_path
            return existing
        state = _SessionState(
            session_id=info.session_id,
            video=info,
            preview_path=preview_path,
        )
        store.sessions[info.session_id] = state
        return state


def create_app() -> FastAPI:
    store = _Store()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            store.shutdown()

    app = FastAPI(title="ThrowTrim", version=__version__, lifespan=lifespan)

    # Localhost-only CORS prevents untrusted websites from calling local filesystem endpoints
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/system")
    def get_system() -> dict:
        model_path = get_pose_model_path(auto_download=False)
        env_default = os.environ.get("THROWTRIM_DEFAULT_DIR", "").strip()
        default_browse = env_default or str(Path.cwd())
        return {
            "version": __version__,
            "nvenc_available": check_nvenc_available(),
            "drawtext_available": check_drawtext_available(),
            "pose_model_ready": model_path is not None,
            "cwd": str(Path.cwd()),
            "default_browse_dir": default_browse,
        }

    @app.get("/favicon.ico")
    def favicon():
        return HTMLResponse(status_code=204, content="")

    @app.get("/api/browse")
    def browse_directory(dir: str = Query(default="")) -> dict:
        """Read-only folder browser for selecting local or NAS videos without duplicating files."""
        cleaned_dir = _clean_user_path(dir)
        raw_target = Path(cleaned_dir).expanduser() if cleaned_dir else Path.cwd()
        try:
            target = raw_target.resolve()
        except OSError:
            target = raw_target
        if target.exists() and target.is_file():
            target = target.parent
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {target}")

        dirs: list[dict] = []
        videos: list[dict] = []
        try:
            entries = list(target.iterdir())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=f"Permission denied: {target}") from exc
        except OSError as exc:
            raise HTTPException(status_code=503, detail=f"Directory unavailable: {target} ({exc})") from exc

        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir():
                    dirs.append({"name": entry.name, "path": str(entry)})
                elif entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS:
                    st = entry.stat()
                    videos.append(
                        {
                            "name": entry.name,
                            "path": str(entry),
                            "size_bytes": st.st_size,
                            "mtime": st.st_mtime,
                        }
                    )
            except OSError:
                continue

        dirs.sort(key=lambda d: d["name"].lower())
        videos.sort(key=lambda v: (v["mtime"], v["name"].lower()), reverse=True)

        parent = str(target.parent) if target.parent != target else None
        return {
            "dir": str(target),
            "parent": parent,
            "dirs": dirs[:300],
            "videos": videos[:2000],
        }

    @app.get("/api/sessions")
    def list_sessions() -> list[dict]:
        with store.lock:
            return [
                {
                    "session_id": s.session_id,
                    "video": s.video.model_dump(),
                    "analyzed": s.signals is not None,
                    "clip_count": len(s.analysis.clips) if s.analysis else 0,
                }
                for s in store.sessions.values()
            ]

    @app.post("/api/sessions/open-path")
    def open_local_path(req: OpenPathRequest) -> dict:
        state = _register_video(store, req.path, generate_proxy=req.generate_proxy)
        with store.lock:
            return {
                "session_id": state.session_id,
                "video": state.video.model_dump(),
                "analysis": state.analysis.model_dump() if state.analysis else None,
            }

    @app.post("/api/sessions/open-path-async")
    def open_local_path_async(req: OpenPathRequest) -> OpenJobStatus:
        cleaned = _clean_user_path(req.path)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Empty video path.")
        cand = Path(cleaned).expanduser()
        if cand.exists() and cand.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"That is a folder, not a video file. Use Browse folders to pick a video inside: {cand}",
            )
        if not cand.exists() or not cand.is_file():
            raise HTTPException(status_code=404, detail=f"Video file not found: {cand}")

        job_id = uuid.uuid4().hex[:12]
        job = OpenJobStatus(
            job_id=job_id,
            status="queued",
            progress=0.02,
            message=f"Opening {cand.name}...",
        )
        with store.lock:
            store.put_open_job(job)
            job_snap = job.model_copy(deep=True)

        def _worker() -> None:
            def _progress(pct: float, msg: str) -> None:
                with store.lock:
                    j = store.open_jobs.get(job_id)
                    if j:
                        j.status = "running"
                        j.progress = round(float(pct), 4)
                        j.message = msg

            try:
                _progress(0.03, f"Probing {cand.name}...")
                state = _register_video(
                    store,
                    cleaned,
                    generate_proxy=req.generate_proxy,
                    progress_cb=_progress,
                )
                with store.lock:
                    j = store.open_jobs.get(job_id)
                    if j:
                        j.status = "completed"
                        j.progress = 1.0
                        j.message = f"Loaded {state.video.filename}"
                        j.session_id = state.session_id
                        j.video = state.video.model_copy(deep=True)
                        j.analysis = state.analysis.model_copy(deep=True) if state.analysis else None
            except HTTPException as exc:
                with store.lock:
                    j = store.open_jobs.get(job_id)
                    if j:
                        j.status = "failed"
                        j.error = str(exc.detail)
                        j.message = str(exc.detail)
            except Exception as exc:
                with store.lock:
                    j = store.open_jobs.get(job_id)
                    if j:
                        j.status = "failed"
                        j.error = str(exc)
                        j.message = f"Failed to open video: {exc}"

        store.executor.submit(_worker)
        return job_snap

    @app.get("/api/open-jobs/{job_id}")
    def get_open_job(job_id: str) -> OpenJobStatus:
        with store.lock:
            job = store.open_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Open job not found")
            return job.model_copy(deep=True)

    @app.post("/api/sessions/upload")
    async def upload_video(
        file: UploadFile = File(...),
        generate_proxy: bool = Query(default=True),
        async_proxy: bool = Query(default=False),
    ) -> dict:
        ensure_cache_dirs()
        safe_name = _sanitize_filename(file.filename or "upload.mp4")
        dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:10]}_{safe_name}"
        written = 0
        handed_off = False
        try:
            with open(dest, "wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="Upload exceeds maximum size limit. Use Open local path for very large files.",
                        )
                    await asyncio.to_thread(out.write, chunk)

            if async_proxy:
                job_id = uuid.uuid4().hex[:12]
                job = OpenJobStatus(
                    job_id=job_id,
                    status="queued",
                    progress=0.04,
                    message=f"Preparing {safe_name}...",
                )
                with store.lock:
                    store.put_open_job(job)

                def _worker() -> None:
                    def _progress(pct: float, msg: str) -> None:
                        with store.lock:
                            j = store.open_jobs.get(job_id)
                            if j:
                                j.status = "running"
                                j.progress = round(float(pct), 4)
                                j.message = msg

                    try:
                        state = _register_video(
                            store,
                            str(dest),
                            generate_proxy=generate_proxy,
                            progress_cb=_progress,
                        )
                        with store.lock:
                            j = store.open_jobs.get(job_id)
                            if j:
                                j.status = "completed"
                                j.progress = 1.0
                                j.message = f"Loaded {state.video.filename}"
                                j.session_id = state.session_id
                                j.video = state.video.model_copy(deep=True)
                                j.analysis = None
                    except Exception as exc:
                        dest.unlink(missing_ok=True)
                        with store.lock:
                            j = store.open_jobs.get(job_id)
                            if j:
                                j.status = "failed"
                                j.error = str(getattr(exc, "detail", exc))
                                j.message = f"Failed to load upload: {j.error}"

                store.executor.submit(_worker)
                handed_off = True
                return {"job_id": job_id, "status": "queued"}

            state = await asyncio.to_thread(_register_video, store, str(dest), generate_proxy)
            handed_off = True
            with store.lock:
                return {
                    "session_id": state.session_id,
                    "video": state.video.model_dump(),
                    "analysis": None,
                }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc
        finally:
            await file.close()
            if not handed_off:
                dest.unlink(missing_ok=True)

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            return {
                "session_id": state.session_id,
                "video": state.video.model_dump(),
                "analysis": state.analysis.model_dump() if state.analysis else None,
            }

    @app.api_route("/api/sessions/{session_id}/video", methods=["GET", "HEAD"])
    def stream_session_video(session_id: str, request: Request):
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            video_path = state.preview_path
            fallback_path = Path(state.video.path)

        if not video_path.exists():
            video_path = fallback_path
        if not video_path.exists():
            raise HTTPException(status_code=404, detail="Video file missing on disk")

        file_size = video_path.stat().st_size
        mime_type = mimetypes.guess_type(str(video_path))[0] or "video/mp4"
        range_header = request.headers.get("range")

        if request.method == "HEAD":
            headers = {
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
                "Content-Type": mime_type,
            }
            return StreamingResponse(iter(()), status_code=200, headers=headers, media_type=mime_type)

        if range_header:
            start, end = _parse_range_header(range_header, file_size)
            content_len = end - start + 1
            headers = {
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(content_len),
                "Cache-Control": "no-cache",
            }
            return StreamingResponse(
                _iter_file_range(video_path, start, end),
                status_code=206,
                headers=headers,
                media_type=mime_type,
            )

        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(file_size),
            "Cache-Control": "no-cache",
        }
        return StreamingResponse(
            _iter_file_range(video_path, 0, file_size - 1),
            status_code=200,
            headers=headers,
            media_type=mime_type,
        )

    @app.post("/api/sessions/{session_id}/analyze")
    def start_analyze(session_id: str, req: AnalyzeRequest) -> AnalyzeJobStatus:
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            video_snapshot = state.video.model_copy(deep=True)
            job_id = uuid.uuid4().hex[:12]
            job = AnalyzeJobStatus(
                job_id=job_id,
                session_id=session_id,
                status="queued",
                progress=0.0,
                message="Queued for analysis...",
            )
            store.put_analyze_job(job)
            job_snap = job.model_copy(deep=True)

        def _worker() -> None:
            def _progress(pct: float, msg: str) -> None:
                with store.lock:
                    j = store.analyze_jobs.get(job_id)
                    if j:
                        j.status = "running"
                        j.progress = round(float(pct), 4)
                        j.message = msg

            try:
                _progress(0.01, "Starting video analysis...")
                signals = analyze_video(video_snapshot, req.analyze_options, progress_cb=_progress)
                clips = slice_throws(signals, video_snapshot.duration, req.slice_options)
                result = AnalysisResult(
                    session_id=session_id,
                    video=video_snapshot,
                    analyze_options=req.analyze_options,
                    slice_options=req.slice_options,
                    signals=signals,
                    clips=clips,
                )
                with store.lock:
                    st = store.sessions.get(session_id)
                    if st is not None:
                        st.signals = signals
                        st.analysis = result
                    j = store.analyze_jobs.get(job_id)
                    if j:
                        j.status = "completed"
                        j.progress = 1.0
                        j.message = f"Detected {len(clips)} throw(s) in {signals.processing_seconds:.1f}s"
                        j.result = result
            except Exception as exc:
                with store.lock:
                    j = store.analyze_jobs.get(job_id)
                    if j:
                        j.status = "failed"
                        j.error = str(exc)
                        j.message = f"Analysis failed: {exc}"

        store.executor.submit(_worker)
        return job_snap

    @app.post("/api/sessions/{session_id}/analyze-sync")
    def analyze_sync(session_id: str, req: AnalyzeRequest) -> AnalysisResult:
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            video_snapshot = state.video.model_copy(deep=True)
        signals = analyze_video(video_snapshot, req.analyze_options)
        clips = slice_throws(signals, video_snapshot.duration, req.slice_options)
        result = AnalysisResult(
            session_id=session_id,
            video=video_snapshot,
            analyze_options=req.analyze_options,
            slice_options=req.slice_options,
            signals=signals,
            clips=clips,
        )
        with store.lock:
            st = store.sessions.get(session_id)
            if st is not None:
                st.signals = signals
                st.analysis = result
        return result

    @app.get("/api/analyze-jobs/{job_id}")
    def get_analyze_job(job_id: str) -> AnalyzeJobStatus:
        with store.lock:
            job = store.analyze_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Analyze job not found")
            return job.model_copy(deep=True)

    @app.post("/api/sessions/{session_id}/slice")
    def reslice_session(session_id: str, options: SliceOptions) -> dict:
        t0 = time.perf_counter()
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            if state.signals is None:
                raise HTTPException(
                    status_code=400,
                    detail="Session has not been analyzed yet. Run /analyze first.",
                )
            signals = state.signals
            duration = state.video.duration

        clips = slice_throws(signals, duration, options)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        with store.lock:
            st = store.sessions.get(session_id)
            if st is not None and st.analysis is not None:
                st.analysis = st.analysis.model_copy(
                    update={"slice_options": options, "clips": clips}
                )

        return {
            "session_id": session_id,
            "slice_options": options.model_dump(),
            "clips": [c.model_dump() for c in clips],
            "elapsed_ms": elapsed_ms,
        }

    @app.post("/api/sessions/{session_id}/export")
    def start_export(session_id: str, options: ExportOptions) -> ExportJobStatus:
        with store.lock:
            state = store.sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Session not found")
            video_snapshot = state.video.model_copy(deep=True)
            job_id = uuid.uuid4().hex[:12]
            job = ExportJobStatus(
                job_id=job_id,
                session_id=session_id,
                status="queued",
                progress=0.0,
                message="Queued for export...",
            )
            store.put_export_job(job)
            job_snap = job.model_copy(deep=True)

        def _worker() -> None:
            def _progress(pct: float, msg: str) -> None:
                with store.lock:
                    j = store.export_jobs.get(job_id)
                    if j:
                        j.status = "running"
                        j.progress = round(float(pct), 4)
                        j.message = msg

            try:
                _progress(0.01, "Starting FFmpeg export...")
                out_dir, enc, files = export_session_clips(
                    video=video_snapshot,
                    options=options,
                    progress_cb=_progress,
                )
                with store.lock:
                    j = store.export_jobs.get(job_id)
                    if j:
                        j.status = "completed"
                        j.progress = 1.0
                        j.output_dir = str(out_dir)
                        j.encoder_used = enc
                        j.files = files
                        j.message = f"Exported {len(files)} file(s) using {enc}"
            except Exception as exc:
                with store.lock:
                    j = store.export_jobs.get(job_id)
                    if j:
                        j.status = "failed"
                        j.error = str(exc)
                        j.message = f"Export failed: {exc}"

        store.executor.submit(_worker)
        return job_snap

    @app.get("/api/export-jobs/{job_id}")
    def get_export_job(job_id: str) -> ExportJobStatus:
        with store.lock:
            job = store.export_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Export job not found")
            return job.model_copy(deep=True)

    @app.get("/api/export-jobs/{job_id}/files/{filename}")
    def download_exported_file(job_id: str, filename: str):
        with store.lock:
            job = store.export_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Export job not found")
            match = next((f for f in job.files if f.filename == filename), None)
        if match is None:
            raise HTTPException(status_code=404, detail="Exported file not found")
        file_path = Path(match.path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Exported file missing on disk")
        return FileResponse(
            path=str(file_path),
            filename=match.filename,
            media_type="video/mp4",
        )

    # Serve frontend assets
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", response_class=HTMLResponse)
        def serve_index():
            index_file = WEB_DIR / "index.html"
            if not index_file.exists():
                return HTMLResponse("<h1>ThrowTrim UI not built yet</h1>", status_code=200)
            return HTMLResponse(index_file.read_text(encoding="utf-8"))
    else:
        @app.get("/")
        def root_fallback():
            return JSONResponse({"app": "ThrowTrim", "version": __version__})

    return app


app = create_app()
