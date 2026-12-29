(() => {
  "use strict";

  const MAX_UNDO_STEPS = 30;
  const MAX_TIMELINE_ZOOM = 20;

  const state = {
    sessionId: null,
    video: null,
    signals: null,
    clips: [],
    undoStack: [],
    activeClipId: null,
    userRoi: null,
    drawingRoiMode: false,
    roiDragStart: null,
    roiDragCurrent: null,
    manualCounter: 1,
    sliceDebounceTimer: null,
    sliceSeq: 0,
    sliceDirtyDuringAnalyze: false,
    analyzing: false,
    activeAnalyzeJobId: null,
    exportActive: false,
    activeExportJobId: null,
    openPollTimer: null,
    openSeq: 0,
    activeUploadXhr: null,
    analyzePollTimer: null,
    exportPollTimer: null,
    clipPlaybackStopAt: null,
    rvfcHandle: null,
    dragDepth: 0,
    lastFocusEl: null,
    timelineDrag: null,
    dragSeekRaf: null,
    pendingDragSeekTime: null,
    timelineZoom: 1.0,
    timelineViewStart: 0.0,
    analyzeOptions: {
      tracking_mode: "auto",
      detection_backend: "hybrid",
      roi: null,
      use_audio: true,
      analysis_fps: 15,
      max_width: 640,
    },
    sliceOptions: {
      sensitivity: 0.55,
      min_throw_gap: 2.0,
      tightness: "full_motion",
      pre_pad: 0.55,
      post_pad: 0.7,
      min_clip_duration: 0.7,
      max_clip_duration: 16.0,
      gesture_filter_mode: "all",
      enabled_gestures: [
        "cross_overhead",
        "clap",
        "hands_up",
        "one_hand_high",
        "audio_clap",
      ],
      gesture_threshold: 0.55,
      gesture_window_start: 0.45,
      gesture_window_end: 6.0,
      exclude_gesture_from_clip: true,
      gesture_cut_buffer: 0.15,
    },
    exportOptions: {
      output_mode: "both",
      clip_scope: "kept",
      encode_mode: "accurate_gpu",
      playback_speed: 1.0,
      burn_clip_numbers: false,
      output_dir: "",
      filename_prefix: "",
    },
    browseParent: null,
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    sessionSummary: $("sessionSummary"),
    openModalBtn: $("openModalBtn"),
    analyzeTopBtn: $("analyzeTopBtn"),
    reanalyzeBtn: $("reanalyzeBtn"),
    emptyStage: $("emptyStage"),
    dropSurface: $("dropSurface"),
    quickPathInput: $("quickPathInput"),
    quickPathOpenBtn: $("quickPathOpenBtn"),
    fileUploadInput: $("fileUploadInput"),
    uploadEmptyBtn: $("uploadEmptyBtn"),
    browseEmptyBtn: $("browseEmptyBtn"),
    videoStage: $("videoStage"),
    videoFrameWrap: $("videoFrameWrap"),
    videoPlayer: $("videoPlayer"),
    roiCanvas: $("roiCanvas"),
    roiHint: $("roiHint"),
    mediaAlert: $("mediaAlert"),
    mediaAlertText: $("mediaAlertText"),
    retryMediaBtn: $("retryMediaBtn"),
    playPauseBtn: $("playPauseBtn"),
    playIcon: $("playIcon"),
    pauseIcon: $("pauseIcon"),
    stepBackBtn: $("stepBackBtn"),
    stepFwdBtn: $("stepFwdBtn"),
    timeReadout: $("timeReadout"),
    toggleDrawRoiBtn: $("toggleDrawRoiBtn"),
    clearRoiBtn: $("clearRoiBtn"),
    addManualClipBtn: $("addManualClipBtn"),
    timelineStats: $("timelineStats"),
    timelineWrap: $("timelineWrap"),
    timelineCanvas: $("timelineCanvas"),
    timelineTooltip: $("timelineTooltip"),
    zoomOutBtn: $("zoomOutBtn"),
    zoomInBtn: $("zoomInBtn"),
    zoomReadout: $("zoomReadout"),
    zoomResetBtn: $("zoomResetBtn"),
    timelinePanWrap: $("timelinePanWrap"),
    timelinePanSlider: $("timelinePanSlider"),
    analysisProgress: $("analysisProgress"),
    analysisProgressText: $("analysisProgressText"),
    analysisProgressPct: $("analysisProgressPct"),
    analysisProgressFill: $("analysisProgressFill"),
    cancelAnalysisBtn: $("cancelAnalysisBtn"),
    clipCountSummary: $("clipCountSummary"),
    clipList: $("clipList"),
    undoClipsBtn: $("undoClipsBtn"),
    keepAllBtn: $("keepAllBtn"),
    skipAllBtn: $("skipAllBtn"),
    activeClipBar: $("activeClipBar"),
    activeClipLabel: $("activeClipLabel"),
    clipStartInput: $("clipStartInput"),
    clipEndInput: $("clipEndInput"),
    setInNowBtn: $("setInNowBtn"),
    setOutNowBtn: $("setOutNowBtn"),
    resetTrimBtn: $("resetTrimBtn"),
    roiStatusText: $("roiStatusText"),
    sliceSpeedMeta: $("sliceSpeedMeta"),
    exportBtn: $("exportBtn"),
    exportProgress: $("exportProgress"),
    exportProgressText: $("exportProgressText"),
    exportProgressPct: $("exportProgressPct"),
    exportProgressFill: $("exportProgressFill"),
    cancelExportBtn: $("cancelExportBtn"),
    exportResults: $("exportResults"),
    exportSummaryTitle: $("exportSummaryTitle"),
    exportOutputDirText: $("exportOutputDirText"),
    exportWarningsList: $("exportWarningsList"),
    exportFileList: $("exportFileList"),
    openModalBackdrop: $("openModalBackdrop"),
    closeModalBtn: $("closeModalBtn"),
    modalPathInput: $("modalPathInput"),
    modalOpenPathBtn: $("modalOpenPathBtn"),
    browseDirInput: $("browseDirInput"),
    browseGoBtn: $("browseGoBtn"),
    browseUpBtn: $("browseUpBtn"),
    modalUploadTriggerBtn: $("modalUploadTriggerBtn"),
    browserList: $("browserList"),
    toastHost: $("toastHost"),
  };

  function getEffectiveDuration() {
    const vd =
      state.video && Number.isFinite(state.video.duration) && state.video.duration > 0
        ? state.video.duration
        : 0;
    const pd =
      Number.isFinite(els.videoPlayer.duration) && els.videoPlayer.duration > 0
        ? els.videoPlayer.duration
        : 0;
    const sd =
      state.signals && state.signals.times && state.signals.times.length
        ? Number(state.signals.times[state.signals.times.length - 1]) || 0
        : 0;
    const cd = state.clips.length
      ? Math.max(...state.clips.map((c) => Number(c.end_time) || 0))
      : 0;
    return Math.max(vd, pd, sd, cd, 0);
  }

  function getPreviewFrameStep() {
    if (!state.video) return 1 / 30;
    const previewFps =
      state.video.preview_fps && state.video.preview_fps > 0
        ? state.video.preview_fps
        : state.video.proxy_generated
          ? 30
          : state.video.fps || 30;
    return 1 / Math.max(1, Math.min(60, previewFps));
  }

  function cloneClips(clips) {
    return clips.map((c) => ({
      ...c,
      gestures: Array.isArray(c.gestures) ? c.gestures.map((g) => ({ ...g })) : [],
    }));
  }

  function pushUndoSnapshot() {
    if (!state.clips.length) return;
    state.undoStack.push({
      clips: cloneClips(state.clips),
      activeClipId: state.activeClipId,
    });
    if (state.undoStack.length > MAX_UNDO_STEPS) {
      state.undoStack.shift();
    }
    updateUndoUi();
  }

  function updateUndoUi() {
    if (els.undoClipsBtn) {
      els.undoClipsBtn.classList.toggle("hidden", state.undoStack.length === 0);
    }
  }

  function undoLastClipEdit() {
    const snap = state.undoStack.pop();
    if (!snap) return;
    state.clips = snap.clips;
    state.activeClipId = snap.activeClipId;
    updateUndoUi();
    updateTimelineStats();
    renderClips();
    drawTimeline();
    toast("Undid last clip edit");
  }

  /**
   * Reconcile newly sliced/scanned clips against prior user edits (manual_kept, manual_trim,
   * and manual-* clips) using global nearest 1-to-1 peak matching.
   */
  function reconcileClips(newClips, prevClips) {
    const manuals = cloneClips(prevClips.filter((c) => String(c.id).startsWith("manual-")));
    const prevEdited = prevClips.filter(
      (c) =>
        !String(c.id).startsWith("manual-") &&
        (c.manual_trim || c.manual_kept || c.manual_override)
    );

    const fresh = cloneClips(newClips).map((c) => ({
      ...c,
      manual_trim: false,
      manual_kept: false,
      manual_override: false,
    }));

    const pairs = [];
    for (let pi = 0; pi < prevEdited.length; pi++) {
      const prev = prevEdited[pi];
      const pPeak = Number.isFinite(prev.peak_time)
        ? prev.peak_time
        : (prev.start_time + prev.end_time) * 0.5;
      for (let ni = 0; ni < fresh.length; ni++) {
        const next = fresh[ni];
        const nPeak = Number.isFinite(next.peak_time)
          ? next.peak_time
          : (next.start_time + next.end_time) * 0.5;
        const dist = Math.abs(pPeak - nPeak);
        if (dist <= 0.65) {
          pairs.push({ pi, ni, dist });
        }
      }
    }
    pairs.sort((a, b) => a.dist - b.dist);

    const matchedPrev = new Set();
    const matchedNext = new Set();
    for (const { pi, ni } of pairs) {
      if (matchedPrev.has(pi) || matchedNext.has(ni)) continue;
      matchedPrev.add(pi);
      matchedNext.add(ni);
      const prev = prevEdited[pi];
      const target = fresh[ni];
      if (prev.manual_trim) {
        target.start_time = prev.start_time;
        target.end_time = prev.end_time;
        target.manual_trim = true;
        target.gesture_trimmed = false;
      }
      if (prev.manual_kept) {
        target.kept = prev.kept;
        target.manual_kept = true;
      }
      target.manual_override = Boolean(target.manual_trim || target.manual_kept);
    }

    const unmatchedEditCount = prevEdited.length - matchedPrev.size;
    const merged = [...fresh, ...manuals].sort((a, b) => a.start_time - b.start_time);
    merged.forEach((c, idx) => {
      c.index = idx + 1;
    });
    return { clips: merged, unmatchedEditCount };
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let i = 0;
    let v = bytes;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(i >= 2 ? 1 : 0)} ${units[i]}`;
  }

  function toast(message, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    els.toastHost.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(6px)";
      setTimeout(() => el.remove(), 200);
    }, 3400);
  }

  function showMediaAlert(message) {
    if (!message) {
      els.mediaAlert.classList.add("hidden");
      els.mediaAlertText.textContent = "";
      return;
    }
    els.mediaAlertText.textContent = message;
    els.mediaAlert.classList.remove("hidden");
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const j = await res.json();
        if (j && j.detail) detail = j.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function setupSegmented(containerId, onChange) {
    const root = $(containerId);
    if (!root) return;
    root.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      root.querySelectorAll(".seg-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        if (b.getAttribute("role") === "radio") {
          b.setAttribute("aria-checked", active ? "true" : "false");
        }
      });
      onChange(btn.dataset.value ?? btn.dataset.speed);
    });
  }

  function setSegmentedValue(containerId, value) {
    const root = $(containerId);
    if (!root) return;
    root.querySelectorAll(".seg-btn").forEach((b) => {
      const match = (b.dataset.value ?? b.dataset.speed) === String(value);
      b.classList.toggle("active", match);
      if (b.getAttribute("role") === "radio") {
        b.setAttribute("aria-checked", match ? "true" : "false");
      }
    });
  }

  function setSliderUi(sliderId, valId, value, suffix = "", digits = 2) {
    const sl = $(sliderId);
    const out = $(valId);
    if (sl) sl.value = String(value);
    if (out) out.textContent = `${Number(value).toFixed(digits)}${suffix}`;
  }

  function hydrateControlsFromAnalysis(analysis) {
    if (!analysis) return;
    if (analysis.analyze_options) {
      const ao = analysis.analyze_options;
      state.analyzeOptions = { ...state.analyzeOptions, ...ao };
      setSegmentedValue("trackingModeGroup", ao.tracking_mode || "auto");
      setSegmentedValue("backendGroup", ao.detection_backend || "hybrid");
      $("useAudioToggle").checked = Boolean(ao.use_audio);
      setSliderUi("analysisFpsSlider", "analysisFpsVal", ao.analysis_fps ?? 15, " fps", 0);
      state.userRoi = ao.tracking_mode === "roi" && ao.roi ? { ...ao.roi } : null;
    }
    if (analysis.slice_options) {
      const so = analysis.slice_options;
      state.sliceOptions = { ...state.sliceOptions, ...so };
      setSliderUi("sensitivitySlider", "sensitivityVal", so.sensitivity ?? 0.55, "", 2);
      setSliderUi("minGapSlider", "minGapVal", so.min_throw_gap ?? 2.0, " s", 1);
      setSegmentedValue("tightnessGroup", so.tightness || "full_motion");
      setSliderUi("prePadSlider", "prePadVal", so.pre_pad ?? 0.55, " s", 2);
      setSliderUi("postPadSlider", "postPadVal", so.post_pad ?? 0.7, " s", 2);
      setSliderUi("minDurSlider", "minDurVal", so.min_clip_duration ?? 0.7, " s", 1);
      setSliderUi("maxDurSlider", "maxDurVal", so.max_clip_duration ?? 16.0, " s", 1);
      setSegmentedValue("gestureFilterGroup", so.gesture_filter_mode || "all");
      $("excludeGestureToggle").checked = Boolean(so.exclude_gesture_from_clip);
      setSliderUi("gestureThresholdSlider", "gestureThresholdVal", so.gesture_threshold ?? 0.55, "", 2);
      setSliderUi("gestureBufferSlider", "gestureBufferVal", so.gesture_cut_buffer ?? 0.15, " s", 2);
      setSliderUi("winStartSlider", "winStartVal", so.gesture_window_start ?? 0.45, " s", 2);
      setSliderUi("winEndSlider", "winEndVal", so.gesture_window_end ?? 6.0, " s", 1);
      const enabledSet = new Set(so.enabled_gestures || []);
      $("gestureChecklist")
        .querySelectorAll('input[type="checkbox"]')
        .forEach((cb) => {
          cb.checked = enabledSet.has(cb.value);
        });
    }
  }

  async function loadSystemInfo() {
    try {
      const info = await api("/api/system");
      if (!info.nvenc_available) {
        state.exportOptions.encode_mode = "accurate_cpu";
        setSegmentedValue("encodeModeGroup", "accurate_cpu");
      }
      if (!info.drawtext_available) {
        const burnToggle = $("burnNumbersToggle");
        if (burnToggle) {
          burnToggle.checked = false;
          burnToggle.disabled = true;
          state.exportOptions.burn_clip_numbers = false;
        }
      }
      const dir = info.default_browse_dir || info.cwd;
      if (dir && !els.browseDirInput.value) {
        els.browseDirInput.value = dir;
      }
    } catch (_) {}
  }

  function applyLoadedSession(payload) {
    clearTimeout(state.openPollTimer);
    clearTimeout(state.analyzePollTimer);
    clearTimeout(state.exportPollTimer);
    clearTimeout(state.sliceDebounceTimer);
    cancelClipStopWatcher();
    state.clipPlaybackStopAt = null;
    state.analyzing = false;
    state.activeAnalyzeJobId = null;
    state.exportActive = false;
    state.activeExportJobId = null;
    state.sliceDirtyDuringAnalyze = false;
    state.undoStack = [];
    state.timelineZoom = 1.0;
    state.timelineViewStart = 0.0;

    state.sessionId = payload.session_id;
    state.video = payload.video;
    state.signals = payload.analysis ? payload.analysis.signals : null;
    state.clips = payload.analysis ? cloneClips(payload.analysis.clips) : [];
    state.activeClipId = state.clips.length ? state.clips[0].id : null;
    state.userRoi = null;
    state.analyzeOptions.roi = null;
    setDrawingRoi(false);

    if (payload.analysis) {
      hydrateControlsFromAnalysis(payload.analysis);
    }

    els.analysisProgress.classList.add("hidden");
    els.cancelAnalysisBtn.classList.add("hidden");
    els.exportProgress.classList.add("hidden");
    els.cancelExportBtn.classList.add("hidden");
    els.exportResults.classList.add("hidden");
    showMediaAlert(payload.video.proxy_error || "");

    const v = state.video;
    const durTxt = v.duration > 0 ? `${v.duration.toFixed(1)}s` : "unknown duration";
    els.sessionSummary.textContent = `${v.filename} · ${v.display_width}x${v.display_height} · ${Math.round(v.fps)} fps · ${durTxt}`;

    els.emptyStage.classList.add("hidden");
    els.videoStage.classList.remove("hidden");
    els.videoPlayer.src = v.preview_url;
    els.videoPlayer.playbackRate = 1.0;
    setSegmentedValue("previewSpeedGroup", "1");
    els.videoPlayer.load();

    els.analyzeTopBtn.disabled = false;
    const alreadyAnalyzed = Boolean(state.signals);
    els.analyzeTopBtn.className = alreadyAnalyzed ? "btn btn-secondary" : "btn btn-primary";
    els.analyzeTopBtn.textContent = alreadyAnalyzed ? "Re-scan" : "Find throws";
    els.reanalyzeBtn.disabled = false;

    updateUndoUi();
    updateZoomUi();
    updateTimelineStats();
    updateRoiUi();
    renderClips();
    drawTimeline();
    closeOpenModal();
    toast(`Loaded ${v.filename}`);
  }

  function showLoadProgress(message, pct = null) {
    els.analysisProgress.classList.remove("hidden");
    els.cancelAnalysisBtn.classList.add("hidden");
    els.analysisProgressText.textContent = message;
    if (pct === null) {
      els.analysisProgressPct.textContent = "";
      els.analysisProgressFill.style.width = "35%";
    } else {
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      els.analysisProgressPct.textContent = `${clamped}%`;
      els.analysisProgressFill.style.width = `${Math.max(4, clamped)}%`;
    }
  }

  function hideLoadProgress() {
    els.analysisProgress.classList.add("hidden");
    els.cancelAnalysisBtn.classList.add("hidden");
  }

  function cancelInFlightLoads() {
    clearTimeout(state.openPollTimer);
    if (state.activeUploadXhr) {
      try {
        state.activeUploadXhr.abort();
      } catch (_) {}
      state.activeUploadXhr = null;
    }
    els.quickPathOpenBtn.disabled = false;
    els.modalOpenPathBtn.disabled = false;
    if (state.sessionId && !state.analyzing) {
      els.analyzeTopBtn.disabled = false;
      els.reanalyzeBtn.disabled = false;
    }
  }

  function pollOpenJob(jobId, seq, onDone) {
    clearTimeout(state.openPollTimer);
    const poll = async () => {
      if (seq !== state.openSeq) {
        if (onDone) onDone();
        return;
      }
      try {
        const st = await api(`/api/open-jobs/${jobId}`);
        if (seq !== state.openSeq) {
          if (onDone) onDone();
          return;
        }
        const pct = Math.round((st.progress || 0) * 100);
        showLoadProgress(st.message || "Preparing video...", pct);

        if (st.status === "completed" && st.video) {
          hideLoadProgress();
          applyLoadedSession({
            session_id: st.session_id,
            video: st.video,
            analysis: st.analysis,
          });
          if (onDone) onDone();
        } else if (st.status === "failed" || st.status === "cancelled") {
          hideLoadProgress();
          if (st.status === "failed") toast(st.error || "Could not open video", "error");
          if (onDone) onDone();
        } else {
          state.openPollTimer = setTimeout(poll, 260);
        }
      } catch (err) {
        if (seq !== state.openSeq) {
          if (onDone) onDone();
          return;
        }
        hideLoadProgress();
        toast(err.message || "Lost connection while loading video", "error");
        if (onDone) onDone();
      }
    };
    state.openPollTimer = setTimeout(poll, 200);
  }

  async function openPath(pathStr) {
    const clean = (pathStr || "")
      .replace(/[\u200e\u200f\u202a-\u202e\ufeff]/g, "")
      .trim()
      .replace(/^["']|["']$/g, "");
    if (!clean) {
      toast("Enter a video path first.", "error");
      return;
    }
    const seq = ++state.openSeq;
    cancelInFlightLoads();
    els.quickPathOpenBtn.disabled = true;
    els.modalOpenPathBtn.disabled = true;
    closeOpenModal();
    const shortName = clean.split(/[\\/]/).pop() || clean;
    showLoadProgress(`Opening ${shortName}...`, 2);
    try {
      const job = await api("/api/sessions/open-path-async", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: clean, generate_proxy: true }),
      });
      if (seq !== state.openSeq) return;
      await new Promise((resolve) => {
        pollOpenJob(job.job_id, seq, resolve);
      });
    } catch (err) {
      if (seq !== state.openSeq) return;
      hideLoadProgress();
      const msg = err.message || "Could not open file";
      if (msg.toLowerCase().includes("that is a folder")) {
        els.browseDirInput.value = clean;
        openModal();
        toast("Opened folder in browser. Click a video to load it.");
      } else {
        toast(msg, "error");
      }
    } finally {
      if (seq === state.openSeq) {
        els.quickPathOpenBtn.disabled = false;
        els.modalOpenPathBtn.disabled = false;
      }
    }
  }

  function uploadFile(file) {
    if (!file) return;
    const seq = ++state.openSeq;
    cancelInFlightLoads();
    closeOpenModal();
    showLoadProgress(`Uploading ${file.name} (${formatBytes(file.size)})...`, 2);
    const form = new FormData();
    form.append("file", file);

    const xhr = new XMLHttpRequest();
    state.activeUploadXhr = xhr;
    xhr.open("POST", "/api/sessions/upload?async_proxy=true");
    xhr.upload.onprogress = (e) => {
      if (seq !== state.openSeq) return;
      if (e.lengthComputable && e.total > 0) {
        const pct = (e.loaded / e.total) * 100;
        if (pct >= 99) {
          showLoadProgress(`Upload complete. Starting GPU preview proxy for ${file.name}...`, 99);
        } else {
          showLoadProgress(
            `Uploading ${file.name} (${formatBytes(e.loaded)} / ${formatBytes(e.total)})`,
            pct
          );
        }
      }
    };
    xhr.onload = () => {
      if (state.activeUploadXhr === xhr) state.activeUploadXhr = null;
      if (seq !== state.openSeq) return;
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const payload = JSON.parse(xhr.responseText);
          if (payload.job_id) {
            pollOpenJob(payload.job_id, seq, null);
          } else {
            hideLoadProgress();
            applyLoadedSession(payload);
          }
        } catch (_) {
          hideLoadProgress();
          toast("Upload succeeded but response could not be parsed.", "error");
        }
      } else {
        hideLoadProgress();
        let detail = `Upload failed (${xhr.status})`;
        try {
          const j = JSON.parse(xhr.responseText);
          if (j && j.detail) detail = j.detail;
        } catch (_) {}
        toast(detail, "error");
      }
    };
    xhr.onerror = () => {
      if (state.activeUploadXhr === xhr) state.activeUploadXhr = null;
      if (seq !== state.openSeq) return;
      hideLoadProgress();
      toast("Network error while uploading video. For very large files, use Open path or Browse folders.", "error");
    };
    xhr.onabort = () => {
      if (state.activeUploadXhr === xhr) state.activeUploadXhr = null;
    };
    xhr.send(form);
  }

  async function runAnalysis() {
    if (!state.sessionId) return;
    const activeSid = state.sessionId;
    clearTimeout(state.analyzePollTimer);
    state.analyzing = true;
    state.sliceDirtyDuringAnalyze = false;
    els.analyzeTopBtn.disabled = true;
    els.reanalyzeBtn.disabled = true;
    els.analysisProgress.classList.remove("hidden");
    els.cancelAnalysisBtn.classList.remove("hidden");
    els.analysisProgressText.textContent = "Scanning throws...";
    els.analysisProgressPct.textContent = "0%";
    els.analysisProgressFill.style.width = "2%";

    const effectiveRoi = state.analyzeOptions.tracking_mode === "roi" ? state.userRoi : null;
    const reqBody = {
      analyze_options: { ...state.analyzeOptions, roi: effectiveRoi },
      slice_options: { ...state.sliceOptions },
    };

    try {
      const job = await api(`/api/sessions/${activeSid}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      state.activeAnalyzeJobId = job.job_id;

      const poll = async () => {
        if (state.sessionId !== activeSid || state.activeAnalyzeJobId !== job.job_id) return;
        try {
          const st = await api(`/api/analyze-jobs/${job.job_id}`);
          if (state.sessionId !== activeSid || state.activeAnalyzeJobId !== job.job_id) return;
          const pct = Math.round((st.progress || 0) * 100);
          els.analysisProgressText.textContent = st.message || "Scanning...";
          els.analysisProgressPct.textContent = `${pct}%`;
          els.analysisProgressFill.style.width = `${Math.max(3, pct)}%`;

          if (st.status === "completed" && st.result) {
            state.analyzing = false;
            state.activeAnalyzeJobId = null;
            if (st.result.video && st.result.video.duration > 0 && state.video && state.video.duration <= 0) {
              state.video.duration = st.result.video.duration;
            }
            const hadEdits = state.clips.some(
              (c) => String(c.id).startsWith("manual-") || c.manual_trim || c.manual_kept
            );
            state.signals = st.result.signals;
            const { clips: merged, unmatchedEditCount } = reconcileClips(st.result.clips, state.clips);
            state.clips = merged;
            if (!state.clips.some((c) => c.id === state.activeClipId)) {
              state.activeClipId = state.clips.length ? state.clips[0].id : null;
            }
            els.analysisProgress.classList.add("hidden");
            els.cancelAnalysisBtn.classList.add("hidden");
            els.analyzeTopBtn.disabled = false;
            els.analyzeTopBtn.className = "btn btn-secondary";
            els.analyzeTopBtn.textContent = "Re-scan";
            els.reanalyzeBtn.disabled = false;
            updateTimelineStats();
            updateRoiUi();
            renderClips();
            drawTimeline();
            drawRoiOverlay();
            if (state.clips.length && !hadEdits) {
              seekTo(state.clips[0].start_time);
            }
            if (unmatchedEditCount > 0) {
              toast(
                `Found ${st.result.clips.length} throw(s); ${unmatchedEditCount} prior edit(s) could not be matched to new peaks.`,
                "info"
              );
            } else {
              toast(`Found ${st.result.clips.length} throw(s)`, "success");
            }
            if (state.sliceDirtyDuringAnalyze) {
              state.sliceDirtyDuringAnalyze = false;
              scheduleReslice();
            }
          } else if (st.status === "failed" || st.status === "cancelled") {
            state.analyzing = false;
            state.activeAnalyzeJobId = null;
            els.analysisProgress.classList.add("hidden");
            els.cancelAnalysisBtn.classList.add("hidden");
            els.analyzeTopBtn.disabled = false;
            els.reanalyzeBtn.disabled = false;
            toast(
              st.status === "cancelled" ? "Analysis cancelled" : st.error || "Analysis failed",
              st.status === "cancelled" ? "info" : "error"
            );
          } else {
            state.analyzePollTimer = setTimeout(poll, 280);
          }
        } catch (err) {
          if (state.sessionId !== activeSid || state.activeAnalyzeJobId !== job.job_id) return;
          state.analyzing = false;
          state.activeAnalyzeJobId = null;
          els.analysisProgress.classList.add("hidden");
          els.cancelAnalysisBtn.classList.add("hidden");
          els.analyzeTopBtn.disabled = false;
          els.reanalyzeBtn.disabled = false;
          toast(err.message || "Lost connection while scanning", "error");
        }
      };
      state.analyzePollTimer = setTimeout(poll, 220);
    } catch (err) {
      state.analyzing = false;
      state.activeAnalyzeJobId = null;
      els.analysisProgress.classList.add("hidden");
      els.cancelAnalysisBtn.classList.add("hidden");
      els.analyzeTopBtn.disabled = false;
      els.reanalyzeBtn.disabled = false;
      toast(err.message || "Failed to start analysis", "error");
    }
  }

  function scheduleReslice() {
    if (state.analyzing) {
      state.sliceDirtyDuringAnalyze = true;
    }
    if (!state.sessionId || !state.signals) {
      drawTimeline();
      return;
    }
    clearTimeout(state.sliceDebounceTimer);
    const reqSeq = ++state.sliceSeq;
    const activeSid = state.sessionId;
    state.sliceDebounceTimer = setTimeout(async () => {
      try {
        const res = await api(`/api/sessions/${activeSid}/slice`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(state.sliceOptions),
        });
        if (reqSeq !== state.sliceSeq || state.sessionId !== activeSid) return;

        const { clips: merged } = reconcileClips(res.clips, state.clips);
        state.clips = merged;
        if (!state.clips.some((c) => c.id === state.activeClipId)) {
          state.activeClipId = state.clips.length ? state.clips[0].id : null;
        }
        els.sliceSpeedMeta.textContent = `${res.elapsed_ms.toFixed(1)} ms`;
        updateTimelineStats();
        renderClips();
        drawTimeline();
      } catch (err) {
        if (reqSeq === state.sliceSeq && state.sessionId === activeSid) {
          toast(err.message || "Update failed", "error");
        }
      }
    }, 55);
  }

  function updateTimelineStats() {
    if (!state.video) {
      els.timelineStats.textContent = "Open a video and click Find throws";
      return;
    }
    if (!state.signals) {
      els.timelineStats.textContent = "Ready to scan · click Find throws";
      return;
    }
    const kept = state.clips.filter((c) => c.kept).length;
    const hi = state.clips.filter((c) => c.is_highlight).length;
    const hiPart = hi > 0 ? ` · ${hi} marked` : "";
    els.timelineStats.textContent = `${kept} of ${state.clips.length} throws kept${hiPart}`;
  }

  function seekTo(sec) {
    if (!state.video) return;
    const dur = getEffectiveDuration();
    const clamped = dur > 0 ? Math.max(0, Math.min(dur, sec)) : Math.max(0, sec);
    els.videoPlayer.currentTime = clamped;
    updateTimeReadout();
    drawTimeline();
  }

  function cancelClipStopWatcher() {
    if (state.rvfcHandle !== null) {
      if (typeof els.videoPlayer.cancelVideoFrameCallback === "function") {
        try {
          els.videoPlayer.cancelVideoFrameCallback(state.rvfcHandle);
        } catch (_) {}
      } else {
        cancelAnimationFrame(state.rvfcHandle);
      }
      state.rvfcHandle = null;
    }
  }

  function startClipStopWatcher() {
    cancelClipStopWatcher();
    if (state.clipPlaybackStopAt === null) return;
    const check = (_now, metadata) => {
      state.rvfcHandle = null;
      if (state.clipPlaybackStopAt === null || els.videoPlayer.paused) return;
      const cur = metadata && Number.isFinite(metadata.mediaTime)
        ? metadata.mediaTime
        : els.videoPlayer.currentTime;
      if (cur >= state.clipPlaybackStopAt - 0.008) {
        els.videoPlayer.pause();
        state.clipPlaybackStopAt = null;
        updateTimeReadout();
        drawTimeline();
        return;
      }
      if (typeof els.videoPlayer.requestVideoFrameCallback === "function") {
        state.rvfcHandle = els.videoPlayer.requestVideoFrameCallback(check);
      } else {
        state.rvfcHandle = requestAnimationFrame(() => check(0, null));
      }
    };
    if (typeof els.videoPlayer.requestVideoFrameCallback === "function") {
      state.rvfcHandle = els.videoPlayer.requestVideoFrameCallback(check);
    } else {
      state.rvfcHandle = requestAnimationFrame(() => check(0, null));
    }
  }

  function togglePlay() {
    if (!state.video) return;
    if (els.videoPlayer.paused) {
      els.videoPlayer.play().catch((err) => {
        showMediaAlert(`Playback failed: ${err && err.message ? err.message : "Unsupported media format."}`);
      });
    } else {
      els.videoPlayer.pause();
    }
  }

  function updatePlayButton() {
    const playing = !els.videoPlayer.paused && !els.videoPlayer.ended;
    els.playIcon.classList.toggle("hidden", playing);
    els.pauseIcon.classList.toggle("hidden", !playing);
  }

  function updateTimeReadout() {
    const cur = els.videoPlayer.currentTime || 0;
    const dur = getEffectiveDuration();
    els.timeReadout.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  }

  els.videoPlayer.addEventListener("play", () => {
    updatePlayButton();
    if (state.clipPlaybackStopAt !== null) startClipStopWatcher();
  });
  els.videoPlayer.addEventListener("pause", () => {
    state.clipPlaybackStopAt = null;
    cancelClipStopWatcher();
    updatePlayButton();
  });
  els.videoPlayer.addEventListener("timeupdate", () => {
    if (state.clipPlaybackStopAt !== null && els.videoPlayer.currentTime >= state.clipPlaybackStopAt) {
      els.videoPlayer.pause();
      state.clipPlaybackStopAt = null;
      cancelClipStopWatcher();
    }
    updateTimeReadout();
    drawTimeline();
  });
  els.videoPlayer.addEventListener("loadedmetadata", () => {
    updateTimeReadout();
    updateZoomUi();
    resizeCanvases();
  });
  els.videoPlayer.addEventListener("error", () => {
    const code = els.videoPlayer.error ? els.videoPlayer.error.code : 0;
    const extra = state.video && state.video.proxy_error ? ` ${state.video.proxy_error}` : "";
    showMediaAlert(
      `Browser could not decode this video (error code ${code}).${extra || " Try reopening to rebuild the H.264 preview proxy."}`
    );
  });
  els.retryMediaBtn.addEventListener("click", () => {
    if (!state.video) return;
    showMediaAlert("");
    if (state.video.path) {
      openPath(state.video.path);
    } else {
      els.videoPlayer.load();
    }
  });

  els.cancelAnalysisBtn.addEventListener("click", async () => {
    if (!state.activeAnalyzeJobId) return;
    try {
      await api(`/api/jobs/${state.activeAnalyzeJobId}/cancel`, { method: "POST" });
    } catch (_) {}
  });
  els.cancelExportBtn.addEventListener("click", async () => {
    if (!state.activeExportJobId) return;
    try {
      await api(`/api/jobs/${state.activeExportJobId}/cancel`, { method: "POST" });
    } catch (_) {}
  });

  els.playPauseBtn.addEventListener("click", togglePlay);
  els.stepBackBtn.addEventListener("click", () => {
    if (!state.video) return;
    els.videoPlayer.pause();
    seekTo((els.videoPlayer.currentTime || 0) - getPreviewFrameStep());
  });
  els.stepFwdBtn.addEventListener("click", () => {
    if (!state.video) return;
    els.videoPlayer.pause();
    seekTo((els.videoPlayer.currentTime || 0) + getPreviewFrameStep());
  });

  setupSegmented("previewSpeedGroup", (val) => {
    els.videoPlayer.playbackRate = parseFloat(val) || 1.0;
  });

  // ROI overlay
  function getVideoRenderRect() {
    const wrap = els.videoFrameWrap.getBoundingClientRect();
    const vw = els.videoPlayer.videoWidth || (state.video ? state.video.display_width : 16);
    const vh = els.videoPlayer.videoHeight || (state.video ? state.video.display_height : 9);
    const wrapRatio = wrap.width / Math.max(1, wrap.height);
    const vidRatio = vw / Math.max(1, vh);
    let rw, rh, rx, ry;
    if (vidRatio > wrapRatio) {
      rw = wrap.width;
      rh = wrap.width / vidRatio;
      rx = 0;
      ry = (wrap.height - rh) / 2;
    } else {
      rh = wrap.height;
      rw = wrap.height * vidRatio;
      rx = (wrap.width - rw) / 2;
      ry = 0;
    }
    return { rx, ry, rw, rh };
  }

  function setDrawingRoi(active) {
    state.drawingRoiMode = active;
    els.roiCanvas.classList.toggle("drawing", active);
    els.toggleDrawRoiBtn.classList.toggle("active-toggle", active);
    els.toggleDrawRoiBtn.textContent = active ? "Done" : "Focus zone";
    els.roiHint.classList.toggle("hidden", !active);
  }

  function updateRoiUi() {
    const isRoiMode = state.analyzeOptions.tracking_mode === "roi";
    const hasUser = Boolean(state.userRoi) && isRoiMode;
    const autoRoi = !hasUser && state.analyzeOptions.tracking_mode === "auto" && state.signals
      ? state.signals.effective_roi
      : null;
    els.clearRoiBtn.classList.toggle("hidden", !state.userRoi);
    if (hasUser) {
      els.roiStatusText.textContent = "Custom Thrower Zone active. Click Re-scan to apply.";
    } else if (state.analyzeOptions.tracking_mode === "full_frame") {
      els.roiStatusText.textContent = "Full-frame tracking active (focus zone ignored).";
    } else if (autoRoi) {
      els.roiStatusText.textContent = "Auto-isolated thrower zone active.";
    } else {
      els.roiStatusText.textContent = "Auto locks onto the primary thrower.";
    }
    drawRoiOverlay();
  }

  function drawRoiOverlay() {
    const canvas = els.roiCanvas;
    const rect = els.videoFrameWrap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const vr = getVideoRenderRect();
    let box = state.analyzeOptions.tracking_mode === "roi" ? state.userRoi : null;
    let isAuto = false;

    if (state.roiDragStart && state.roiDragCurrent) {
      const x0 = Math.min(state.roiDragStart.x, state.roiDragCurrent.x);
      const y0 = Math.min(state.roiDragStart.y, state.roiDragCurrent.y);
      const x1 = Math.max(state.roiDragStart.x, state.roiDragCurrent.x);
      const y1 = Math.max(state.roiDragStart.y, state.roiDragCurrent.y);
      box = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    } else if (!box && state.analyzeOptions.tracking_mode === "auto" && state.signals && state.signals.effective_roi) {
      box = state.signals.effective_roi;
      isAuto = true;
    }

    if (!box || box.w < 0.02 || box.h < 0.02) return;

    const px = vr.rx + box.x * vr.rw;
    const py = vr.ry + box.y * vr.rh;
    const pw = box.w * vr.rw;
    const ph = box.h * vr.rh;

    ctx.save();
    ctx.strokeStyle = isAuto ? "rgba(60, 168, 107, 0.72)" : "#d89a44";
    ctx.lineWidth = 1.6;
    if (isAuto) ctx.setLineDash([6, 4]);
    ctx.strokeRect(px, py, pw, ph);
    ctx.setLineDash([]);
    ctx.restore();
  }

  function pointerToNormVideo(e) {
    const rect = els.roiCanvas.getBoundingClientRect();
    const vr = getVideoRenderRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left - vr.rx) / Math.max(1, vr.rw))),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top - vr.ry) / Math.max(1, vr.rh))),
    };
  }

  els.toggleDrawRoiBtn.addEventListener("click", () => setDrawingRoi(!state.drawingRoiMode));
  els.clearRoiBtn.addEventListener("click", () => {
    state.userRoi = null;
    state.analyzeOptions.roi = null;
    if (state.analyzeOptions.tracking_mode === "roi") {
      state.analyzeOptions.tracking_mode = "auto";
      setSegmentedValue("trackingModeGroup", "auto");
    }
    setDrawingRoi(false);
    updateRoiUi();
    toast("Cleared focus zone (switched back to Auto tracking)");
  });

  els.roiCanvas.addEventListener("pointerdown", (e) => {
    if (!state.drawingRoiMode) return;
    els.roiCanvas.setPointerCapture(e.pointerId);
    state.roiDragStart = pointerToNormVideo(e);
    state.roiDragCurrent = state.roiDragStart;
    drawRoiOverlay();
  });
  els.roiCanvas.addEventListener("pointermove", (e) => {
    if (!state.roiDragStart) return;
    state.roiDragCurrent = pointerToNormVideo(e);
    drawRoiOverlay();
  });
  els.roiCanvas.addEventListener("pointerup", () => {
    if (!state.roiDragStart || !state.roiDragCurrent) return;
    const x0 = Math.min(state.roiDragStart.x, state.roiDragCurrent.x);
    const y0 = Math.min(state.roiDragStart.y, state.roiDragCurrent.y);
    const w = Math.abs(state.roiDragCurrent.x - state.roiDragStart.x);
    const h = Math.abs(state.roiDragCurrent.y - state.roiDragStart.y);
    state.roiDragStart = null;
    state.roiDragCurrent = null;
    if (w >= 0.06 && h >= 0.06) {
      state.userRoi = { x: +x0.toFixed(4), y: +y0.toFixed(4), w: +w.toFixed(4), h: +h.toFixed(4) };
      state.analyzeOptions.roi = state.userRoi;
      state.analyzeOptions.tracking_mode = "roi";
      setSegmentedValue("trackingModeGroup", "roi");
      setDrawingRoi(false);
      updateRoiUi();
      toast("Focus zone saved. Click Re-scan to apply.");
    } else {
      drawRoiOverlay();
    }
  });
  els.roiCanvas.addEventListener("pointercancel", () => {
    state.roiDragStart = null;
    state.roiDragCurrent = null;
    drawRoiOverlay();
  });

  // Timeline canvas with zoom & pan
  const TL_PAD_X = 8;
  const TL_TOP_H = 82;
  const TL_BOT_Y = 88;
  const TL_BOT_H = 24;

  function getTimelineWindow() {
    const dur = Math.max(0.1, getEffectiveDuration());
    const zoom = Math.max(1.0, Math.min(MAX_TIMELINE_ZOOM, state.timelineZoom));
    const span = dur / zoom;
    const maxStart = Math.max(0, dur - span);
    const start = Math.max(0, Math.min(maxStart, state.timelineViewStart));
    state.timelineViewStart = start;
    return { dur, zoom, start, span, end: start + span, maxStart };
  }

  function timeToX(t, width) {
    const { start, span } = getTimelineWindow();
    return TL_PAD_X + ((t - start) / Math.max(0.05, span)) * (width - TL_PAD_X * 2);
  }

  function xToTime(x, width) {
    const { dur, start, span } = getTimelineWindow();
    const t = start + ((x - TL_PAD_X) / Math.max(1, width - TL_PAD_X * 2)) * span;
    return Math.max(0, Math.min(dur, t));
  }

  function updateZoomUi() {
    const { zoom, start, maxStart } = getTimelineWindow();
    els.zoomReadout.textContent = `${zoom.toFixed(1)}x`;
    els.zoomResetBtn.classList.toggle("hidden", zoom <= 1.01);
    els.timelinePanWrap.classList.toggle("hidden", zoom <= 1.01);
    els.zoomOutBtn.disabled = zoom <= 1.01;
    els.zoomInBtn.disabled = zoom >= MAX_TIMELINE_ZOOM - 0.01;
    if (zoom > 1.01 && maxStart > 0) {
      els.timelinePanSlider.value = String(Math.round((start / maxStart) * 1000));
    } else {
      els.timelinePanSlider.value = "0";
    }
  }

  function setTimelineZoom(newZoom, anchorTime = null) {
    const dur = getEffectiveDuration();
    if (dur <= 0) return;
    const prev = getTimelineWindow();
    const clampedZoom = Math.max(1.0, Math.min(MAX_TIMELINE_ZOOM, newZoom));
    const focusT = anchorTime !== null ? anchorTime : els.videoPlayer.currentTime || (prev.start + prev.span * 0.5);
    const frac = prev.span > 0 ? Math.max(0, Math.min(1, (focusT - prev.start) / prev.span)) : 0.5;
    const nextSpan = dur / clampedZoom;
    state.timelineZoom = clampedZoom;
    state.timelineViewStart = Math.max(0, Math.min(Math.max(0, dur - nextSpan), focusT - frac * nextSpan));
    updateZoomUi();
    drawTimeline();
  }

  els.zoomInBtn.addEventListener("click", () => setTimelineZoom(state.timelineZoom * 1.6));
  els.zoomOutBtn.addEventListener("click", () => setTimelineZoom(state.timelineZoom / 1.6));
  els.zoomResetBtn.addEventListener("click", () => {
    state.timelineZoom = 1.0;
    state.timelineViewStart = 0.0;
    updateZoomUi();
    drawTimeline();
  });
  els.timelinePanSlider.addEventListener("input", () => {
    const { maxStart } = getTimelineWindow();
    state.timelineViewStart = (parseFloat(els.timelinePanSlider.value) / 1000) * maxStart;
    drawTimeline();
  });
  els.timelineCanvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.video || getEffectiveDuration() <= 0) return;
      e.preventDefault();
      const rect = els.timelineCanvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const anchorT = xToTime(x, rect.width);
      if (e.shiftKey && state.timelineZoom > 1.01) {
        const { span, maxStart } = getTimelineWindow();
        const delta = (e.deltaY > 0 ? 1 : -1) * span * 0.15;
        state.timelineViewStart = Math.max(0, Math.min(maxStart, state.timelineViewStart + delta));
        updateZoomUi();
        drawTimeline();
      } else {
        const factor = e.deltaY < 0 ? 1.25 : 0.8;
        setTimelineZoom(state.timelineZoom * factor, anchorT);
      }
    },
    { passive: false }
  );

  function drawTimeline() {
    const canvas = els.timelineCanvas;
    const rect = els.timelineWrap.getBoundingClientRect();
    if (!rect.width) return;
    const dpr = window.devicePixelRatio || 1;
    const W = rect.width;
    const H = 118;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0a0d10";
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "rgba(238, 242, 245, 0.07)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, TL_TOP_H + 3);
    ctx.lineTo(W, TL_TOP_H + 3);
    ctx.stroke();

    const dur = getEffectiveDuration();
    if (!dur) return;
    const { start: viewStart, end: viewEnd } = getTimelineWindow();

    for (const clip of state.clips) {
      const clipMaxEnd = Math.max(clip.end_time, clip.raw_end_time || clip.end_time);
      if (clipMaxEnd < viewStart - 0.1 || clip.start_time > viewEnd + 0.1) continue;

      const x1 = timeToX(clip.start_time, W);
      const x2 = timeToX(clip.end_time, W);
      const rawX2 = timeToX(clip.raw_end_time || clip.end_time, W);
      const isActive = clip.id === state.activeClipId;

      if (clip.gesture_trimmed && rawX2 > x2 + 2) {
        ctx.fillStyle = "rgba(216, 154, 68, 0.14)";
        ctx.fillRect(x2, 8, rawX2 - x2, TL_TOP_H - 10);
      }

      ctx.fillStyle = clip.kept
        ? isActive ? "rgba(60, 168, 107, 0.30)" : "rgba(60, 168, 107, 0.16)"
        : isActive ? "rgba(124, 139, 151, 0.22)" : "rgba(124, 139, 151, 0.08)";
      ctx.fillRect(x1, 8, Math.max(3, x2 - x1), TL_TOP_H - 10);

      ctx.fillStyle = clip.kept ? "#3ca86b" : "#55626d";
      ctx.fillRect(x1, 8, Math.max(3, x2 - x1), isActive ? 3 : 2);
      ctx.fillRect(x1, 8, 3, TL_TOP_H - 10);
      ctx.fillRect(Math.max(x1 + 2, x2 - 3), 8, 3, TL_TOP_H - 10);

      if (x2 - x1 > 18) {
        ctx.fillStyle = isActive ? "#eef2f5" : "rgba(238, 242, 245, 0.78)";
        ctx.font = '600 11px "Space Grotesk", sans-serif';
        ctx.fillText(`#${clip.index}`, x1 + 6, 22);
      }

      for (const g of clip.gestures || []) {
        const gx1 = timeToX(g.start_time, W);
        const gx2 = Math.max(gx1 + 6, timeToX(g.end_time, W));
        ctx.fillStyle = "rgba(216, 154, 68, 0.35)";
        ctx.fillRect(gx1, TL_BOT_Y + 4, gx2 - gx1, 14);
        ctx.fillStyle = "#d89a44";
        ctx.fillRect(gx1, TL_BOT_Y + 4, gx2 - gx1, 2);
      }
    }

    if (state.signals && state.signals.times && state.signals.times.length > 1) {
      const times = state.signals.times;
      const scores = state.signals.throw_score;
      const baseY = TL_TOP_H - 3;
      const plotH = TL_TOP_H - 18;

      const thresh = Math.max(0.1, Math.min(0.85, 0.78 - 0.68 * state.sliceOptions.sensitivity));
      const threshY = baseY - thresh * plotH;
      ctx.save();
      ctx.strokeStyle = "rgba(238, 242, 245, 0.20)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(TL_PAD_X, threshY);
      ctx.lineTo(W - TL_PAD_X, threshY);
      ctx.stroke();
      ctx.restore();

      let firstIdx = 0;
      while (firstIdx < times.length - 1 && times[firstIdx] < viewStart) firstIdx++;
      if (firstIdx > 0) firstIdx--;
      let lastIdx = times.length - 1;
      while (lastIdx > firstIdx && times[lastIdx] > viewEnd) lastIdx--;
      if (lastIdx < times.length - 1) lastIdx++;

      ctx.beginPath();
      ctx.moveTo(timeToX(times[firstIdx], W), baseY);
      for (let i = firstIdx; i <= lastIdx; i++) {
        ctx.lineTo(timeToX(times[i], W), baseY - (scores[i] || 0) * plotH);
      }
      ctx.lineTo(timeToX(times[lastIdx], W), baseY);
      ctx.closePath();
      ctx.fillStyle = "rgba(217, 72, 59, 0.20)";
      ctx.fill();

      ctx.beginPath();
      for (let i = firstIdx; i <= lastIdx; i++) {
        const x = timeToX(times[i], W);
        const y = baseY - (scores[i] || 0) * plotH;
        if (i === firstIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = "#d9483b";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      const enabled = state.sliceOptions.enabled_gestures || [];
      if (enabled.length && state.signals.gesture_scores) {
        const gBase = TL_BOT_Y + TL_BOT_H - 2;
        ctx.beginPath();
        for (let i = firstIdx; i <= lastIdx; i++) {
          let mv = 0;
          for (const g of enabled) {
            const arr = state.signals.gesture_scores[g];
            if (arr && arr[i] > mv) mv = arr[i];
          }
          const x = timeToX(times[i], W);
          const y = gBase - mv * 16;
          if (i === firstIdx) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = "rgba(216, 154, 68, 0.78)";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }

    const playX = timeToX(els.videoPlayer.currentTime || 0, W);
    if (playX >= TL_PAD_X - 2 && playX <= W - TL_PAD_X + 2) {
      ctx.strokeStyle = "#eef2f5";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(playX, 0);
      ctx.lineTo(playX, H);
      ctx.stroke();

      ctx.fillStyle = "#d9483b";
      ctx.beginPath();
      ctx.moveTo(playX - 4.5, 0);
      ctx.lineTo(playX + 4.5, 0);
      ctx.lineTo(playX, 6);
      ctx.closePath();
      ctx.fill();
    }
  }

  /**
   * Nearest-edge hit test prioritizing the active clip and choosing the closest eligible edge.
   */
  function findTimelineHit(x, width) {
    const HIT_PX = 9;
    let best = null;
    const ordered = [...state.clips].sort((a, b) =>
      a.id === state.activeClipId ? -1 : b.id === state.activeClipId ? 1 : 0
    );

    for (const clip of ordered) {
      const x1 = timeToX(clip.start_time, width);
      const x2 = timeToX(clip.end_time, width);
      const dStart = Math.abs(x - x1);
      const dEnd = Math.abs(x - x2);
      const activeBonus = clip.id === state.activeClipId ? -2.5 : 0;

      if (dStart <= HIT_PX) {
        // If both edges are packed closely, prefer end when pointer is right of midpoint
        const score = dStart + activeBonus + (dStart === dEnd && x > (x1 + x2) * 0.5 ? 0.5 : 0);
        if (!best || score < best.score) {
          best = { type: "start", clipId: clip.id, score };
        }
      }
      if (dEnd <= HIT_PX) {
        const score = dEnd + activeBonus + (dStart === dEnd && x <= (x1 + x2) * 0.5 ? 0.5 : 0);
        if (!best || score < best.score) {
          best = { type: "end", clipId: clip.id, score };
        }
      }
    }
    return best ? { type: best.type, clipId: best.clipId } : { type: "scrub", clipId: null };
  }

  function scheduleDragSeek(targetSec) {
    state.pendingDragSeekTime = targetSec;
    if (state.dragSeekRaf !== null) return;
    state.dragSeekRaf = requestAnimationFrame(() => {
      state.dragSeekRaf = null;
      if (state.pendingDragSeekTime !== null) {
        const t = state.pendingDragSeekTime;
        state.pendingDragSeekTime = null;
        seekTo(t);
      }
    });
  }

  function updateActiveClipRowInPlace(clip) {
    const row = els.clipList.querySelector(`[data-clip-id="${CSS.escape(clip.id)}"]`);
    if (row) {
      const timesEl = row.querySelector(".clip-times");
      const durEl = row.querySelector(".clip-meta");
      if (timesEl) timesEl.textContent = `${formatTime(clip.start_time)} to ${formatTime(clip.end_time)}`;
      if (durEl) durEl.textContent = `${Math.max(0, clip.end_time - clip.start_time).toFixed(1)}s`;
    }
    syncActiveClipBar();
  }

  els.timelineCanvas.addEventListener("pointerdown", (e) => {
    if (!state.video) return;
    els.timelineCanvas.setPointerCapture(e.pointerId);
    const rect = els.timelineCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const hit = findTimelineHit(x, rect.width);
    state.timelineDrag = { ...hit, pushedUndo: false };

    if (hit.type === "scrub") {
      const t = xToTime(x, rect.width);
      const inside = state.clips.find((c) => t >= c.start_time && t <= c.end_time);
      if (inside) {
        state.activeClipId = inside.id;
        renderClips();
      }
      seekTo(t);
    } else {
      state.activeClipId = hit.clipId;
      renderClips();
    }
  });

  els.timelineCanvas.addEventListener("pointermove", (e) => {
    if (!state.video) return;
    const rect = els.timelineCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const t = xToTime(x, rect.width);

    if (state.timelineDrag) {
      if (state.timelineDrag.type === "scrub") {
        scheduleDragSeek(t);
      } else {
        const clip = state.clips.find((c) => c.id === state.timelineDrag.clipId);
        if (clip) {
          if (!state.timelineDrag.pushedUndo) {
            pushUndoSnapshot();
            state.timelineDrag.pushedUndo = true;
          }
          const maxDur = getEffectiveDuration();
          if (state.timelineDrag.type === "start") {
            clip.start_time = +Math.min(clip.end_time - 0.2, Math.max(0, t)).toFixed(3);
          } else {
            const hi = maxDur > 0 ? Math.min(maxDur, t) : t;
            clip.end_time = +Math.max(clip.start_time + 0.2, hi).toFixed(3);
            clip.gesture_trimmed = false;
          }
          clip.manual_trim = true;
          clip.manual_override = true;
          updateActiveClipRowInPlace(clip);
          scheduleDragSeek(state.timelineDrag.type === "start" ? clip.start_time : clip.end_time);
        }
      }
      return;
    }

    const hit = findTimelineHit(x, rect.width);
    els.timelineCanvas.style.cursor = hit.type === "scrub" ? "pointer" : "ew-resize";

    let tip = formatTime(t);
    for (const clip of state.clips) {
      for (const g of clip.gestures || []) {
        if (t >= g.start_time - 0.15 && t <= g.end_time + 0.15) {
          tip += ` · ${g.label}`;
        }
      }
    }
    els.timelineTooltip.textContent = tip;
    els.timelineTooltip.classList.remove("hidden");
    const tipW = els.timelineTooltip.offsetWidth || 120;
    els.timelineTooltip.style.left = `${Math.max(8, Math.min(rect.width - tipW - 8, x + 10))}px`;
  });

  function finishTimelineDrag() {
    if (!state.timelineDrag) return;
    const wasEdge = state.timelineDrag.type !== "scrub";
    state.timelineDrag = null;
    if (wasEdge) {
      renderClips();
      drawTimeline();
    }
  }
  els.timelineCanvas.addEventListener("pointerup", finishTimelineDrag);
  els.timelineCanvas.addEventListener("pointercancel", finishTimelineDrag);
  els.timelineCanvas.addEventListener("pointerleave", () => {
    if (!state.timelineDrag) els.timelineTooltip.classList.add("hidden");
  });

  function updateExportButtonState() {
    if (!state.sessionId) {
      els.exportBtn.disabled = true;
      els.exportBtn.textContent = "Export clips";
      return;
    }
    const count =
      state.exportOptions.clip_scope === "highlights_only"
        ? state.clips.filter((c) => c.is_highlight && c.kept).length
        : state.clips.filter((c) => c.kept).length;
    if (state.exportActive) {
      els.exportBtn.disabled = true;
      els.exportBtn.textContent = "Exporting...";
      return;
    }
    els.exportBtn.disabled = count === 0;
    els.exportBtn.textContent = count > 0 ? `Export (${count} clip${count === 1 ? "" : "s"})` : "Export clips";
  }

  function syncActiveClipBar() {
    const active = state.clips.find((c) => c.id === state.activeClipId);
    if (!active) {
      els.activeClipBar.classList.add("hidden");
      return;
    }
    els.activeClipBar.classList.remove("hidden");
    els.activeClipLabel.textContent = `Throw #${active.index}`;
    if (document.activeElement !== els.clipStartInput) {
      els.clipStartInput.value = active.start_time.toFixed(2);
    }
    if (document.activeElement !== els.clipEndInput) {
      els.clipEndInput.value = active.end_time.toFixed(2);
    }
    const canReset = Boolean(active.manual_trim && !String(active.id).startsWith("manual-"));
    els.resetTrimBtn.classList.toggle("hidden", !canReset);
  }

  function applyNumericTrim(side, rawVal) {
    const active = state.clips.find((c) => c.id === state.activeClipId);
    if (!active) return;
    const parsed = parseFloat(rawVal);
    if (!Number.isFinite(parsed)) {
      syncActiveClipBar();
      return;
    }
    const maxDur = getEffectiveDuration();
    pushUndoSnapshot();
    if (side === "start") {
      active.start_time = +Math.max(0, Math.min(active.end_time - 0.15, parsed)).toFixed(3);
    } else {
      const upper = maxDur > 0 ? Math.min(maxDur, parsed) : parsed;
      active.end_time = +Math.max(active.start_time + 0.15, upper).toFixed(3);
      active.gesture_trimmed = false;
    }
    active.manual_trim = true;
    active.manual_override = true;
    seekTo(side === "start" ? active.start_time : active.end_time);
    renderClips();
    drawTimeline();
  }

  els.clipStartInput.addEventListener("change", (e) => applyNumericTrim("start", e.target.value));
  els.clipEndInput.addEventListener("change", (e) => applyNumericTrim("end", e.target.value));
  els.setInNowBtn.addEventListener("click", () => {
    if (!state.video) return;
    applyNumericTrim("start", els.videoPlayer.currentTime || 0);
  });
  els.setOutNowBtn.addEventListener("click", () => {
    if (!state.video) return;
    applyNumericTrim("end", els.videoPlayer.currentTime || 0);
  });
  els.resetTrimBtn.addEventListener("click", () => {
    const active = state.clips.find((c) => c.id === state.activeClipId);
    if (!active) return;
    pushUndoSnapshot();
    active.start_time = active.raw_start_time ?? active.start_time;
    active.end_time = active.raw_end_time ?? active.end_time;
    active.manual_trim = false;
    active.manual_override = Boolean(active.manual_kept);
    renderClips();
    drawTimeline();
    scheduleReslice();
  });

  function renderClips() {
    const kept = state.clips.filter((c) => c.kept).length;
    els.clipCountSummary.textContent = state.clips.length ? `${kept}/${state.clips.length}` : "0";
    updateExportButtonState();
    syncActiveClipBar();

    els.clipList.textContent = "";
    if (!state.clips.length) {
      const empty = document.createElement("div");
      empty.className = "clip-empty";
      empty.textContent = state.signals
        ? "No throws matched. Raise sensitivity or click + Clip."
        : "Detected throws appear here. Click any row to preview, or drag clip edges on the timeline to trim.";
      els.clipList.appendChild(empty);
      return;
    }

    for (const clip of state.clips) {
      const row = document.createElement("div");
      row.dataset.clipId = clip.id;
      row.className = `clip-row ${clip.kept ? "kept" : "skipped"} ${clip.id === state.activeClipId ? "active" : ""}`;

      const idxEl = document.createElement("div");
      idxEl.className = "clip-index";
      idxEl.textContent = `#${clip.index}`;

      const mainEl = document.createElement("div");
      mainEl.className = "clip-main";

      const timesEl = document.createElement("span");
      timesEl.className = "clip-times";
      timesEl.textContent = `${formatTime(clip.start_time)} to ${formatTime(clip.end_time)}`;

      const durEl = document.createElement("span");
      durEl.className = "clip-meta";
      durEl.textContent = `${Math.max(0, clip.end_time - clip.start_time).toFixed(1)}s`;
      mainEl.append(timesEl, durEl);

      if (clip.gestures && clip.gestures.length) {
        const markEl = document.createElement("span");
        markEl.className = "clip-marker";
        markEl.textContent = clip.gestures[0].label;
        mainEl.appendChild(markEl);
      }

      const ctrlsEl = document.createElement("div");
      ctrlsEl.className = "clip-controls";

      const keepBtn = document.createElement("button");
      keepBtn.type = "button";
      keepBtn.className = "btn btn-subtle";
      keepBtn.title = "Toggle keep or skip (K)";
      keepBtn.textContent = clip.kept ? "Keep" : "Skip";
      keepBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        pushUndoSnapshot();
        clip.kept = !clip.kept;
        clip.manual_kept = true;
        clip.manual_override = true;
        updateTimelineStats();
        renderClips();
        drawTimeline();
      });
      ctrlsEl.appendChild(keepBtn);

      if (String(clip.id).startsWith("manual-")) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-subtle";
        delBtn.textContent = "Remove";
        delBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          pushUndoSnapshot();
          state.clips = state.clips.filter((c) => c.id !== clip.id);
          state.clips.forEach((c, i) => (c.index = i + 1));
          if (state.activeClipId === clip.id) {
            state.activeClipId = state.clips.length ? state.clips[0].id : null;
          }
          updateTimelineStats();
          renderClips();
          drawTimeline();
        });
        ctrlsEl.appendChild(delBtn);
      }

      row.append(idxEl, mainEl, ctrlsEl);
      row.tabIndex = 0;
      const playRow = () => {
        state.activeClipId = clip.id;
        state.clipPlaybackStopAt = clip.end_time;
        seekTo(clip.start_time);
        els.videoPlayer.play().catch((err) => {
          showMediaAlert(`Playback failed: ${err && err.message ? err.message : "Unsupported media format."}`);
        });
        renderClips();
        drawTimeline();
      };
      row.addEventListener("click", playRow);
      row.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && e.target === row) {
          e.preventDefault();
          playRow();
        }
      });

      els.clipList.appendChild(row);
    }
  }

  els.addManualClipBtn.addEventListener("click", () => {
    if (!state.video) return;
    pushUndoSnapshot();
    const t = els.videoPlayer.currentTime || 0;
    const dur = getEffectiveDuration();
    const start = +Math.max(0, t - 1.2).toFixed(3);
    const end = dur > 0 ? +Math.min(dur, Math.max(start + 0.4, t + 1.2)).toFixed(3) : +(t + 1.2).toFixed(3);
    const clip = {
      id: `manual-${state.manualCounter++}`,
      index: state.clips.length + 1,
      start_time: start,
      peak_time: +t.toFixed(3),
      end_time: end,
      raw_start_time: start,
      raw_end_time: end,
      confidence: 1.0,
      gestures: [],
      is_highlight: false,
      gesture_trimmed: false,
      kept: true,
      manual_trim: true,
      manual_kept: true,
      manual_override: true,
    };
    state.clips.push(clip);
    state.clips.sort((a, b) => a.start_time - b.start_time);
    state.clips.forEach((c, i) => (c.index = i + 1));
    state.activeClipId = clip.id;
    updateTimelineStats();
    renderClips();
    drawTimeline();
  });

  els.undoClipsBtn.addEventListener("click", undoLastClipEdit);
  els.keepAllBtn.addEventListener("click", () => {
    if (!state.clips.length) return;
    pushUndoSnapshot();
    state.clips.forEach((c) => {
      c.kept = true;
      c.manual_kept = true;
      c.manual_override = true;
    });
    updateTimelineStats();
    renderClips();
    drawTimeline();
  });
  els.skipAllBtn.addEventListener("click", () => {
    if (!state.clips.length) return;
    pushUndoSnapshot();
    state.clips.forEach((c) => {
      c.kept = false;
      c.manual_kept = true;
      c.manual_override = true;
    });
    updateTimelineStats();
    renderClips();
    drawTimeline();
  });

  // Rail bindings
  setupSegmented("trackingModeGroup", (v) => {
    state.analyzeOptions.tracking_mode = v;
    if (v === "roi") {
      state.analyzeOptions.roi = state.userRoi;
      if (!state.userRoi && state.video) {
        setDrawingRoi(true);
      }
    } else {
      state.analyzeOptions.roi = null;
      setDrawingRoi(false);
    }
    updateRoiUi();
  });
  setupSegmented("backendGroup", (v) => (state.analyzeOptions.detection_backend = v));
  $("useAudioToggle").addEventListener("change", (e) => (state.analyzeOptions.use_audio = e.target.checked));
  $("analysisFpsSlider").addEventListener("input", (e) => {
    const v = parseInt(e.target.value, 10);
    state.analyzeOptions.analysis_fps = v;
    $("analysisFpsVal").textContent = `${v} fps`;
  });

  setupSegmented("tightnessGroup", (v) => {
    state.sliceOptions.tightness = v;
    scheduleReslice();
  });

  function bindSliceSlider(sliderId, valId, key, suffix = "", digits = 2) {
    const sl = $(sliderId);
    const out = $(valId);
    sl.addEventListener("input", () => {
      const num = parseFloat(sl.value);
      state.sliceOptions[key] = num;
      out.textContent = `${num.toFixed(digits)}${suffix}`;
      scheduleReslice();
    });
  }

  bindSliceSlider("sensitivitySlider", "sensitivityVal", "sensitivity", "", 2);
  bindSliceSlider("minGapSlider", "minGapVal", "min_throw_gap", " s", 1);
  bindSliceSlider("prePadSlider", "prePadVal", "pre_pad", " s", 2);
  bindSliceSlider("postPadSlider", "postPadVal", "post_pad", " s", 2);
  bindSliceSlider("minDurSlider", "minDurVal", "min_clip_duration", " s", 1);
  bindSliceSlider("maxDurSlider", "maxDurVal", "max_clip_duration", " s", 1);

  setupSegmented("gestureFilterGroup", (v) => {
    state.sliceOptions.gesture_filter_mode = v;
    scheduleReslice();
  });
  $("gestureChecklist").addEventListener("change", () => {
    state.sliceOptions.enabled_gestures = Array.from(
      $("gestureChecklist").querySelectorAll('input[type="checkbox"]:checked')
    ).map((el) => el.value);
    scheduleReslice();
  });
  $("excludeGestureToggle").addEventListener("change", (e) => {
    state.sliceOptions.exclude_gesture_from_clip = e.target.checked;
    scheduleReslice();
  });
  bindSliceSlider("gestureThresholdSlider", "gestureThresholdVal", "gesture_threshold", "", 2);
  bindSliceSlider("gestureBufferSlider", "gestureBufferVal", "gesture_cut_buffer", " s", 2);
  bindSliceSlider("winStartSlider", "winStartVal", "gesture_window_start", " s", 2);
  bindSliceSlider("winEndSlider", "winEndVal", "gesture_window_end", " s", 1);

  setupSegmented("outputModeGroup", (v) => (state.exportOptions.output_mode = v));
  setupSegmented("clipScopeGroup", (v) => {
    state.exportOptions.clip_scope = v;
    updateExportButtonState();
  });
  setupSegmented("encodeModeGroup", (v) => (state.exportOptions.encode_mode = v));
  setupSegmented("exportSpeedGroup", (v) => (state.exportOptions.playback_speed = parseFloat(v) || 1.0));
  $("burnNumbersToggle").addEventListener("change", (e) => (state.exportOptions.burn_clip_numbers = e.target.checked));
  $("outputDirInput").addEventListener("input", (e) => (state.exportOptions.output_dir = e.target.value));
  $("filenamePrefixInput").addEventListener("input", (e) => (state.exportOptions.filename_prefix = e.target.value));

  els.exportBtn.addEventListener("click", async () => {
    if (!state.sessionId || state.exportActive) return;
    const activeSid = state.sessionId;
    clearTimeout(state.exportPollTimer);
    const body = {
      output_mode: state.exportOptions.output_mode,
      clip_scope: state.exportOptions.clip_scope,
      encode_mode: state.exportOptions.encode_mode,
      playback_speed: state.exportOptions.playback_speed,
      burn_clip_numbers: state.exportOptions.burn_clip_numbers,
      output_dir: state.exportOptions.output_dir.trim() || null,
      filename_prefix: state.exportOptions.filename_prefix.trim() || null,
      clips: state.clips.map((c) => ({
        id: c.id,
        index: c.index,
        start_time: c.start_time,
        end_time: c.end_time,
        kept: c.kept,
        is_highlight: c.is_highlight,
      })),
    };

    state.exportActive = true;
    updateExportButtonState();
    els.exportResults.classList.add("hidden");
    els.exportProgress.classList.remove("hidden");
    els.cancelExportBtn.classList.remove("hidden");
    els.exportProgressText.textContent = "Exporting...";
    els.exportProgressPct.textContent = "0%";
    els.exportProgressFill.style.width = "4%";

    try {
      const job = await api(`/api/sessions/${activeSid}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      state.activeExportJobId = job.job_id;

      const poll = async () => {
        if (state.sessionId !== activeSid || state.activeExportJobId !== job.job_id) return;
        try {
          const st = await api(`/api/export-jobs/${job.job_id}`);
          if (state.sessionId !== activeSid || state.activeExportJobId !== job.job_id) return;
          const pct = Math.round((st.progress || 0) * 100);
          els.exportProgressText.textContent = st.message || "Exporting...";
          els.exportProgressPct.textContent = `${pct}%`;
          els.exportProgressFill.style.width = `${Math.max(4, pct)}%`;

          if (st.status === "completed") {
            state.exportActive = false;
            state.activeExportJobId = null;
            els.exportProgress.classList.add("hidden");
            els.cancelExportBtn.classList.add("hidden");
            updateExportButtonState();
            els.exportResults.classList.remove("hidden");
            els.exportSummaryTitle.textContent = `Exported ${st.files.length} file(s) (${st.encoder_used})`;
            els.exportOutputDirText.textContent = st.output_dir;

            els.exportWarningsList.textContent = "";
            if (Array.isArray(st.warnings) && st.warnings.length) {
              for (const w of st.warnings) {
                const li = document.createElement("li");
                li.textContent = w;
                els.exportWarningsList.appendChild(li);
              }
              els.exportWarningsList.classList.remove("hidden");
            } else {
              els.exportWarningsList.classList.add("hidden");
            }

            els.exportFileList.textContent = "";
            for (const f of st.files) {
              const li = document.createElement("li");
              const a = document.createElement("a");
              a.href = `/api/export-jobs/${job.job_id}/files/${encodeURIComponent(f.filename)}`;
              a.download = f.filename;
              a.textContent = f.filename;
              const meta = document.createElement("span");
              meta.className = "section-meta";
              const kfNote = f.keyframe_adjusted ? " · keyframe" : "";
              meta.textContent = `${f.duration.toFixed(1)}s · ${formatBytes(f.size_bytes)}${kfNote}`;
              li.append(a, meta);
              els.exportFileList.appendChild(li);
            }
            toast(`Exported ${st.files.length} file(s)`, "success");
          } else if (st.status === "failed" || st.status === "cancelled") {
            state.exportActive = false;
            state.activeExportJobId = null;
            els.exportProgress.classList.add("hidden");
            els.cancelExportBtn.classList.add("hidden");
            updateExportButtonState();
            toast(
              st.status === "cancelled" ? "Export cancelled" : st.error || "Export failed",
              st.status === "cancelled" ? "info" : "error"
            );
          } else {
            state.exportPollTimer = setTimeout(poll, 300);
          }
        } catch (err) {
          if (state.sessionId !== activeSid || state.activeExportJobId !== job.job_id) return;
          state.exportActive = false;
          state.activeExportJobId = null;
          els.exportProgress.classList.add("hidden");
          els.cancelExportBtn.classList.add("hidden");
          updateExportButtonState();
          toast(err.message || "Lost connection while exporting", "error");
        }
      };
      state.exportPollTimer = setTimeout(poll, 250);
    } catch (err) {
      state.exportActive = false;
      state.activeExportJobId = null;
      els.exportProgress.classList.add("hidden");
      els.cancelExportBtn.classList.add("hidden");
      updateExportButtonState();
      toast(err.message || "Export failed", "error");
    }
  });

  els.analyzeTopBtn.addEventListener("click", runAnalysis);
  els.reanalyzeBtn.addEventListener("click", runAnalysis);

  // Open modal & folder browser
  function openModal() {
    state.lastFocusEl = document.activeElement;
    els.openModalBackdrop.classList.remove("hidden");
    loadBrowser(els.browseDirInput.value);
    els.modalPathInput.focus();
  }

  function closeOpenModal() {
    els.openModalBackdrop.classList.add("hidden");
    if (state.lastFocusEl && typeof state.lastFocusEl.focus === "function") {
      state.lastFocusEl.focus();
      state.lastFocusEl = null;
    }
  }

  async function loadBrowser(dirPath) {
    els.browserList.textContent = "";
    const loading = document.createElement("div");
    loading.className = "clip-empty";
    loading.textContent = "Loading folder...";
    els.browserList.appendChild(loading);
    try {
      const data = await api(`/api/browse?dir=${encodeURIComponent(dirPath || "")}`);
      els.browseDirInput.value = data.dir;
      state.browseParent = data.parent;
      els.browseUpBtn.disabled = !data.parent;

      els.browserList.textContent = "";
      if (!data.dirs.length && !data.videos.length) {
        const empty = document.createElement("div");
        empty.className = "clip-empty";
        empty.textContent = "No folders or videos here.";
        els.browserList.appendChild(empty);
        return;
      }

      for (const d of data.dirs) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "browser-item";
        const n = document.createElement("span");
        n.textContent = `${d.name}/`;
        const m = document.createElement("span");
        m.className = "browser-item-meta";
        m.textContent = "Folder";
        btn.append(n, m);
        btn.addEventListener("click", () => loadBrowser(d.path));
        els.browserList.appendChild(btn);
      }
      for (const v of data.videos) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "browser-item";
        const n = document.createElement("span");
        n.textContent = v.name;
        const m = document.createElement("span");
        m.className = "browser-item-meta";
        m.textContent = formatBytes(v.size_bytes);
        btn.append(n, m);
        btn.addEventListener("click", () => openPath(v.path));
        els.browserList.appendChild(btn);
      }
    } catch (err) {
      els.browserList.textContent = "";
      const errEl = document.createElement("div");
      errEl.className = "clip-empty";
      errEl.textContent = err.message || "Could not list folder.";
      els.browserList.appendChild(errEl);
    }
  }

  els.openModalBtn.addEventListener("click", openModal);
  els.uploadEmptyBtn.addEventListener("click", () => els.fileUploadInput.click());
  els.browseEmptyBtn.addEventListener("click", openModal);
  els.closeModalBtn.addEventListener("click", closeOpenModal);
  els.openModalBackdrop.addEventListener("click", (e) => {
    if (e.target === els.openModalBackdrop) closeOpenModal();
  });
  els.quickPathOpenBtn.addEventListener("click", () => openPath(els.quickPathInput.value));
  els.quickPathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") openPath(els.quickPathInput.value);
  });
  els.modalOpenPathBtn.addEventListener("click", () => openPath(els.modalPathInput.value));
  els.modalPathInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") openPath(els.modalPathInput.value);
  });
  els.browseGoBtn.addEventListener("click", () => loadBrowser(els.browseDirInput.value));
  els.browseDirInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadBrowser(els.browseDirInput.value);
  });
  els.browseUpBtn.addEventListener("click", () => {
    if (state.browseParent) loadBrowser(state.browseParent);
  });
  els.modalUploadTriggerBtn.addEventListener("click", () => els.fileUploadInput.click());
  els.fileUploadInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) uploadFile(file);
    e.target.value = "";
  });

  document.addEventListener("dragenter", (e) => {
    e.preventDefault();
    state.dragDepth += 1;
    els.dropSurface.classList.add("drag-active");
  });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("dragleave", (e) => {
    e.preventDefault();
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (state.dragDepth === 0) els.dropSurface.classList.remove("drag-active");
  });
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    state.dragDepth = 0;
    els.dropSurface.classList.remove("drag-active");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  document.addEventListener("keydown", (e) => {
    if (!els.openModalBackdrop.classList.contains("hidden")) {
      if (e.key === "Escape") closeOpenModal();
      return;
    }
    const tag = e.target ? e.target.tagName : "";
    if (["INPUT", "TEXTAREA", "SELECT"].includes(tag)) return;
    if (!state.video) return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      undoLastClipEdit();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.code === "Space") {
      if (["BUTTON", "SUMMARY", "A"].includes(tag)) return;
      e.preventDefault();
      togglePlay();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      seekTo((els.videoPlayer.currentTime || 0) - (e.shiftKey ? 1.0 : getPreviewFrameStep()));
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      seekTo((els.videoPlayer.currentTime || 0) + (e.shiftKey ? 1.0 : getPreviewFrameStep()));
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      if (!state.clips.length) return;
      e.preventDefault();
      const idx = state.clips.findIndex((c) => c.id === state.activeClipId);
      const next = e.key === "ArrowDown" ? (idx + 1) % state.clips.length : (idx - 1 + state.clips.length) % state.clips.length;
      state.activeClipId = state.clips[next].id;
      seekTo(state.clips[next].start_time);
      renderClips();
      drawTimeline();
    } else if (e.key.toLowerCase() === "k") {
      const active = state.clips.find((c) => c.id === state.activeClipId);
      if (active) {
        pushUndoSnapshot();
        active.kept = !active.kept;
        active.manual_kept = true;
        active.manual_override = true;
        updateTimelineStats();
        renderClips();
        drawTimeline();
      }
    } else if (e.key.toLowerCase() === "i") {
      applyNumericTrim("start", els.videoPlayer.currentTime || 0);
    } else if (e.key.toLowerCase() === "o") {
      applyNumericTrim("end", els.videoPlayer.currentTime || 0);
    }
  });

  function resizeCanvases() {
    drawTimeline();
    drawRoiOverlay();
  }
  window.addEventListener("resize", resizeCanvases);

  async function init() {
    await loadSystemInfo();
    drawTimeline();
    const params = new URLSearchParams(window.location.search);
    const initialPath = params.get("path");
    if (initialPath) {
      await openPath(initialPath);
      if (params.get("autoAnalyze") === "1") runAnalysis();
    }
  }

  // Pure helper exports for automated unit verification
  window.__throwtrimHelpers = { reconcileClips };

  init();
})();
