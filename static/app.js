/* SiteNotes frontend: plain JS, no build step.
 *
 * Flow: record or upload -> POST transcribe -> POST extract -> render.
 * The two calls are made separately (not /process) so the UI can show
 * "Transcribing..." and "Extracting..." as real stages, and so Re-extract can
 * rerun stage 2 on an edited transcript without re-transcribing.
 * All API paths are relative, so the page works behind a tunnel URL.
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ constants
  const TYPES = [
    { key: "safety",           label: "Safety",   group: "Safety",            emoji: "⚠️" },
    { key: "issue",            label: "Issue",    group: "Issues",            emoji: "❗" },
    { key: "task",             label: "Task",     group: "Tasks",             emoji: "📋" },
    { key: "material_request", label: "Material", group: "Material requests", emoji: "📦" },
    { key: "progress_update",  label: "Progress", group: "Progress updates",  emoji: "✅" },
  ];
  const PRIORITY_RANK = { high: 0, medium: 1, low: 2 };
  const MAX_RECORD_SECONDS = 10 * 60;
  const SLOW_AFTER_MS = 20000;
  const ICONS = {
    pin: '<svg viewBox="0 0 24 24" class="icon"><path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11z"/><circle cx="12" cy="10" r="2.3"/></svg>',
    user: '<svg viewBox="0 0 24 24" class="icon"><circle cx="12" cy="8" r="3.6"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg>',
    cal: '<svg viewBox="0 0 24 24" class="icon"><rect x="4" y="5.5" width="16" height="14.5" rx="2.5"/><path d="M4 10h16M8.5 3.5v4M15.5 3.5v4"/></svg>',
    box: '<svg viewBox="0 0 24 24" class="icon"><path d="M4 8l8-4 8 4v8l-8 4-8-4z"/><path d="M4 8l8 4 8-4M12 12v8"/></svg>',
    q: '<svg viewBox="0 0 24 24" class="icon"><circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2.2-2.4 3.6M12 17v.01"/></svg>',
  };

  // ------------------------------------------------------------------ state
  const state = {
    info: null,              // configured models, from GET info
    lang: localStorage.getItem("sitenotes.lang") || "english",
    asr: null,               // last /transcribe response
    extraction: null,        // last /extract response
    extractedFrom: "",       // transcript text the extraction was made from
    extractedLang: null,
    busy: false,
    activeKey: null,
  };

  // ------------------------------------------------------------------ dom
  const $ = (id) => document.getElementById(id);
  const els = {
    captureView: $("captureView"), processingView: $("processingView"), resultsView: $("resultsView"),
    newNoteBtn: $("newNoteBtn"),
    recordBtn: $("recordBtn"), recTimer: $("recTimer"), recHint: $("recHint"), levelMeter: $("levelMeter"),
    dropzone: $("dropzone"), fileInput: $("fileInput"),
    optionsCard: $("optionsCard"), optionsHome: $("optionsHome"), optionsResults: $("optionsResults"),
    recDate: $("recDate"), contextBox: $("contextBox"), contextInput: $("contextInput"), contextBadge: $("contextBadge"),
    stepTranscribe: $("stepTranscribe"), stepExtract: $("stepExtract"), slowHint: $("slowHint"),
    transcript: $("transcriptInput"), backdrop: $("hlBackdrop"), dirtyHint: $("dirtyHint"), fixList: $("fixList"),
    reextractBtn: $("reextractBtn"), asrMeta: $("asrMeta"),
    summaryText: $("summaryText"), statChips: $("statChips"), groups: $("groups"),
    extractMeta: $("extractMeta"), extractOverlay: $("extractOverlay"),
    copyBtn: $("copyBtn"), downloadBtn: $("downloadBtn"),
    errorBanner: $("errorBanner"), errorText: $("errorText"), errorClose: $("errorClose"),
    toast: $("toast"),
  };

  // ------------------------------------------------------------------ utils
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const todayLocal = () => {
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  };
  const parseISO = (s) => { const [y, m, d] = s.split("-").map(Number); return new Date(y, m - 1, d); };
  const fmtShort = (s) => parseISO(s).toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
  const fmtLong = (s) => parseISO(s).toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  const fmtSecs = (s) => (s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);

  function showError(msg) {
    els.errorText.textContent = msg;
    els.errorBanner.hidden = false;
    els.errorBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  function hideError() { els.errorBanner.hidden = true; }

  let toastTimer;
  function toast(msg) {
    els.toast.textContent = msg;
    els.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (els.toast.hidden = true), 2400);
  }

  async function api(path, options) {
    let res;
    try {
      res = await fetch(path, options);
    } catch {
      throw new Error("Can't reach the SiteNotes server. Check that it's still running (if you're on the shared link, refresh the page).");
    }
    if (res.status === 401) {               // access cookie missing or expired: back to the code screen
      window.location.href = "login";
      return new Promise(() => {});
    }
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON, e.g. an expired access session */ }
    if (!res.ok || data === null) {
      if (data === null) throw new Error("Unexpected response from the server. Refresh the page and try again.");
      throw new Error(data.detail || `Server error (${res.status}).`);
    }
    return data;
  }

  function showView(name) {
    els.captureView.hidden = name !== "capture";
    els.processingView.hidden = name !== "processing";
    els.resultsView.hidden = name !== "results";
    els.newNoteBtn.hidden = name === "capture";
    // one options card, moved to wherever it's needed
    if (name === "capture") els.optionsHome.appendChild(els.optionsCard);
    if (name === "results") els.optionsResults.appendChild(els.optionsCard);
    els.optionsCard.hidden = name === "processing";
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ------------------------------------------------------------------ options
  function setLang(lang) {
    state.lang = lang;
    localStorage.setItem("sitenotes.lang", lang);
    els.optionsCard.querySelectorAll("[data-lang]").forEach((b) =>
      b.setAttribute("aria-checked", String(b.dataset.lang === lang)));
    updateDirty();
  }
  els.optionsCard.querySelectorAll("[data-lang]").forEach((b) =>
    b.addEventListener("click", () => {
      const changed = state.lang !== b.dataset.lang;
      setLang(b.dataset.lang);
      if (changed) autoReextract();
    }));

  // On the results screen, switching language re-runs extraction right away (no button press).
  // If an extraction is already running, it runs again once that one finishes.
  function autoReextract() {
    if (els.resultsView.hidden || !state.asr || !els.transcript.value.trim()) return;
    if (state.busy) { state.pendingReextract = true; return; }
    reextract();
  }

  function updateContextBadge() { els.contextBadge.hidden = !els.contextInput.value.trim(); }
  els.contextInput.value = localStorage.getItem("sitenotes.context") || "";
  els.contextInput.addEventListener("input", () => {
    localStorage.setItem("sitenotes.context", els.contextInput.value);
    updateContextBadge();
    updateDirty();
  });
  els.recDate.addEventListener("change", updateDirty);

  // ------------------------------------------------------------------ recording
  const BAR_COUNT = 36;
  for (let i = 0; i < BAR_COUNT; i++) els.levelMeter.appendChild(document.createElement("span"));
  const bars = [...els.levelMeter.children];

  const rec = { recorder: null, stream: null, chunks: [], ctx: null, analyser: null, raf: 0, timer: 0, start: 0, history: [] };

  function pickMime() {
    if (!window.MediaRecorder) return null;
    return ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"]
      .find((t) => MediaRecorder.isTypeSupported(t)) || "";
  }

  async function startRecording() {
    hideError();
    if (!navigator.mediaDevices?.getUserMedia || pickMime() === null) {
      showError("This browser can't record audio. Try Chrome, Edge or Safari, or upload a file instead.");
      return;
    }
    try {
      rec.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (e) {
      showError(e.name === "NotAllowedError"
        ? "Microphone access was blocked. Allow it in your browser's site settings, then try again."
        : "Couldn't find a microphone on this device. You can upload an audio file instead.");
      return;
    }
    const mime = pickMime();
    rec.recorder = new MediaRecorder(rec.stream, mime ? { mimeType: mime } : undefined);
    rec.chunks = [];
    rec.recorder.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
    rec.recorder.onstop = onRecordingStopped;
    rec.recorder.start(1000);

    // live level meter
    rec.ctx = new (window.AudioContext || window.webkitAudioContext)();
    rec.analyser = rec.ctx.createAnalyser();
    rec.analyser.fftSize = 1024;
    rec.ctx.createMediaStreamSource(rec.stream).connect(rec.analyser);
    rec.history = new Array(BAR_COUNT).fill(0);
    const buf = new Uint8Array(rec.analyser.fftSize);
    let frame = 0;
    const draw = () => {
      rec.analyser.getByteTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; sum += v * v; }
      const level = Math.min(1, Math.sqrt(sum / buf.length) * 4.5);
      els.recordBtn.style.setProperty("--level", level.toFixed(3));
      if (frame++ % 3 === 0) {         // scroll the bars ~20 times a second
        rec.history.push(level); rec.history.shift();
        bars.forEach((b, i) => (b.style.height = `${4 + rec.history[i] * 32}px`));
      }
      rec.raf = requestAnimationFrame(draw);
    };
    draw();

    rec.start = Date.now();
    rec.timer = setInterval(tickTimer, 250);
    tickTimer();
    els.recordBtn.classList.add("recording");
    els.recordBtn.setAttribute("aria-label", "Stop recording");
    els.captureView.classList.add("recording-active");
    els.recHint.textContent = "Recording… tap to stop";
  }

  function tickTimer() {
    const secs = Math.floor((Date.now() - rec.start) / 1000);
    els.recTimer.textContent = `${String(Math.floor(secs / 60)).padStart(2, "0")}:${String(secs % 60).padStart(2, "0")}`;
    if (secs >= MAX_RECORD_SECONDS) { stopRecording(); toast("Stopped at the 10 minute limit"); }
  }

  function stopRecording() {
    if (!rec.recorder || rec.recorder.state === "inactive") return;
    rec.recorder.stop();
    rec.stream.getTracks().forEach((t) => t.stop());
    cancelAnimationFrame(rec.raf);
    clearInterval(rec.timer);
    rec.ctx?.close();
    els.recordBtn.classList.remove("recording");
    els.recordBtn.style.setProperty("--level", 0);
    els.recordBtn.setAttribute("aria-label", "Start recording");
    els.captureView.classList.remove("recording-active");
    bars.forEach((b) => (b.style.height = "4px"));
    els.recHint.textContent = "Tap to start recording";
  }

  function onRecordingStopped() {
    const seconds = (Date.now() - rec.start) / 1000;
    els.recTimer.textContent = "00:00";
    if (seconds < 1.2 || !rec.chunks.length) { showError("That recording was too short. Hold on a little longer and try again."); return; }
    const type = rec.recorder.mimeType || "audio/webm";
    const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
    processAudio(new Blob(rec.chunks, { type }), `recording.${ext}`);
  }

  els.recordBtn.addEventListener("click", () => {
    if (state.busy) return;
    rec.recorder && rec.recorder.state === "recording" ? stopRecording() : startRecording();
  });

  // ------------------------------------------------------------------ upload
  function handleFile(file) {
    if (!file) return;
    hideError();
    const maxMb = state.info?.max_upload_mb || 50;
    if (file.size > maxMb * 1024 * 1024) { showError(`That file is too large (limit ${maxMb} MB).`); return; }
    const okType = file.type.startsWith("audio/") || file.type.startsWith("video/") ||
      /\.(opus|ogg|oga|m4a|mp3|webm|wav|aac|amr|flac|mp4)$/i.test(file.name);
    if (!okType) { showError("That doesn't look like an audio file. Supported: .opus, .ogg, .m4a, .mp3, .webm, .wav"); return; }
    processAudio(file, file.name);
  }
  els.fileInput.addEventListener("change", () => { handleFile(els.fileInput.files[0]); els.fileInput.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((ev) => els.dropzone.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("dragover"); }));
  els.dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  // dropping anywhere on the capture page works too
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    if (!els.captureView.hidden && !els.dropzone.contains(e.target)) handleFile(e.dataTransfer.files[0]);
  });

  // ------------------------------------------------------------------ processing
  let stepTimer = 0, slowTimer = 0;

  function setStep(el, status) {
    el.classList.remove("active", "done", "error");
    if (status) el.classList.add(status);
    const t = el.querySelector("[data-time]");
    clearInterval(stepTimer);
    if (status === "active") {
      const start = Date.now();
      t.textContent = "";
      stepTimer = setInterval(() => (t.textContent = `${Math.floor((Date.now() - start) / 1000)}s`), 1000);
      clearTimeout(slowTimer);
      els.slowHint.hidden = true;
      slowTimer = setTimeout(() => (els.slowHint.hidden = false), SLOW_AFTER_MS);
    }
  }
  function stopTimers() { clearInterval(stepTimer); clearTimeout(slowTimer); els.slowHint.hidden = true; }

  async function processAudio(blob, filename) {
    if (state.busy) return;
    state.busy = true;
    hideError();
    setStep(els.stepExtract, null);
    els.stepTranscribe.querySelector("[data-time]").textContent = "";
    els.stepExtract.querySelector("[data-time]").textContent = "";
    showView("processing");
    setStep(els.stepTranscribe, "active");

    try {
      const form = new FormData();
      form.append("audio", blob, filename);
      form.append("context", els.contextInput.value);   // names help the cleanup step
      state.asr = await api("transcribe", { method: "POST", body: form });
    } catch (e) {
      stopTimers(); state.busy = false;
      showView("capture");
      showError(e.message);
      return;
    }
    if (!state.asr.transcript.trim()) {
      stopTimers(); state.busy = false;
      showView("capture");
      showError("No speech was detected in that recording. Try again a bit closer to the phone.");
      return;
    }
    setStep(els.stepTranscribe, "done");
    setStep(els.stepExtract, "active");

    setTranscript(state.asr.transcript, state.asr.corrections || []);
    renderAsrMeta();
    state.extraction = null;
    let extractError = null;
    try {
      await runExtract();
    } catch (e) {
      extractError = e.message;
    }
    stopTimers();
    state.busy = false;
    showView("results");
    autosize();            // needs the view visible to measure
    clearHighlight();
    if (extractError) renderExtractError(extractError);
  }

  function extractPayload() {
    return {
      transcript: els.transcript.value,
      context: els.contextInput.value,
      language: state.lang,
      recording_date: els.recDate.value || null,
    };
  }

  async function runExtract() {
    const payload = extractPayload();
    const data = await api("extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.extraction = data;
    state.extractedFrom = payload.transcript;
    state.extractedLang = payload.language;
    state.extractedContext = payload.context;
    state.extractedDate = payload.recording_date;
    renderExtraction();
    updateDirty();
  }

  async function reextract() {
    if (state.busy) return;
    if (!els.transcript.value.trim()) { showError("The transcript is empty. Type or paste something first."); return; }
    state.busy = true;
    hideError();
    els.extractOverlay.hidden = false;
    els.reextractBtn.disabled = true;
    try {
      await runExtract();
      toast("Action points updated");
    } catch (e) {
      if (state.extraction) showError(e.message); else renderExtractError(e.message);
    } finally {
      state.busy = false;
      els.extractOverlay.hidden = true;
      els.reextractBtn.disabled = false;
      if (state.pendingReextract) {
        state.pendingReextract = false;
        if (state.lang !== state.extractedLang) reextract();
      }
    }
  }
  els.reextractBtn.addEventListener("click", reextract);

  function updateDirty() {
    if (els.resultsView.hidden || !state.asr) return;
    const dirty = !state.extraction ||
      els.transcript.value !== state.extractedFrom ||
      state.lang !== state.extractedLang ||
      els.contextInput.value !== state.extractedContext ||
      (els.recDate.value || null) !== state.extractedDate;
    els.dirtyHint.hidden = !dirty || !state.extraction;
    els.reextractBtn.classList.toggle("attention", dirty);
  }

  // ------------------------------------------------------------------ rendering
  // "groq:openai/gpt-oss-120b" -> "openai/gpt-oss-120b (Groq)"
  const PROVIDER_NAMES = { groq: "Groq", gemini: "Gemini", ollama: "Ollama", local_hf: "local" };
  function prettyModel(full) {
    const [provider, ...rest] = String(full || "").split(":");
    return rest.length ? `${rest.join(":")} (${PROVIDER_NAMES[provider] || provider})` : provider;
  }

  // `used` may be "a+b" when different chunks were answered by different models.
  function modelLine(prefix, used, primary, extra) {
    const parts = String(used || "").split("+").filter(Boolean);
    const isFallback = primary && parts.length && !parts.includes(primary);
    let html = `${prefix} <b>${esc(parts.map(prettyModel).join(" + "))}</b>`;
    if (isFallback) {
      const [p, ...m] = primary.split(":");
      html += ` <span class="fallback">· backup model: ${esc(PROVIDER_NAMES[p] || p)} ${esc(m.join(":"))} was unavailable</span>`;
    }
    return html + (extra ? ` · ${extra}` : "");
  }

  function renderAsrMeta() {
    const a = state.asr;
    const n = (a.corrections || []).length;
    els.asrMeta.innerHTML = modelLine("Transcribed by", a.model_used, state.info?.asr_primary,
      `${fmtSecs(a.duration)} of audio · took ${fmtSecs(a.time_taken)}`) +
      (n ? ` · <span class="fix-count">${n} misheard word${n === 1 ? "" : "s"} auto-corrected</span>` : "");
  }

  // Dates are computed server-side (dates.py); here we only format them.
  const fmtDay = (s) => parseISO(s).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
  function dueText(due) {
    if (!due) return "";
    let when = "";
    if (due.resolved_date) when = fmtShort(due.resolved_date);
    else if (due.resolved_range) when = `${fmtDay(due.resolved_range[0])} – ${fmtDay(due.resolved_range[1])}`;
    if (due.raw && when) return `${due.raw} → ${when}`;
    return due.raw || when;
  }

  function itemCard(item, key) {
    const t = TYPES.find((x) => x.key === item.type) || TYPES[2];
    const chips = [];
    if (item.location) {
      const unclear = /\(unclear\)\s*$/i.test(item.location);   // vague place, not yet pinned to a room
      chips.push(`<span class="chip${unclear ? " tentative" : ""}">${ICONS.pin}${esc(item.location)}</span>`);
    }
    if (item.assignee_or_trade) chips.push(`<span class="chip">${ICONS.user}${esc(item.assignee_or_trade)}</span>`);
    const due = dueText(item.due);
    if (due) chips.push(`<span class="chip">${ICONS.cal}${esc(due)}</span>`);
    if (item.due?.certainty === "tentative") chips.push(`<span class="chip tentative">tentative</span>`);
    if (item.quantity) chips.push(`<span class="chip">${ICONS.box}${esc(item.quantity)}</span>`);
    return `
      <article class="item t-${esc(t.key)}${item.needs_clarification ? " needs-clar" : ""}" data-key="${key}" tabindex="0">
        <div class="item-top">
          <span class="badge prio-${esc(item.priority)}">${esc(item.priority)}</span>
          ${item.needs_clarification ? `<span class="clar-flag">${ICONS.q}Needs clarification</span>` : ""}
        </div>
        <p class="item-desc">${esc(item.description)}</p>
        ${chips.length ? `<div class="chips">${chips.join("")}</div>` : ""}
        ${item.needs_clarification && item.clarification_question
          ? `<div class="clar-box">${ICONS.q}<span><b>Ask:</b> ${esc(item.clarification_question)}</span></div>` : ""}
        <div class="quote">“${esc(item.source_quote)}”</div>
      </article>`;
  }

  function unclearCard(seg, key) {
    return `
      <article class="item t-unclear needs-clar" data-key="${key}" tabindex="0">
        <p class="unclear-quote">“${esc(seg.quote)}”</p>
        <p class="unclear-why">${esc(seg.why_unclear)}</p>
        <div class="clar-box">${ICONS.q}<span><b>Ask:</b> ${esc(seg.question)}</span></div>
      </article>`;
  }

  function renderExtraction() {
    const d = state.extraction;
    state.activeKey = null;
    clearHighlight();
    els.summaryText.textContent = d.summary;

    const items = d.items.map((it, i) => ({ ...it, _key: `i${i}`, _idx: i }));
    const clarCount = items.filter((i) => i.needs_clarification).length + d.unclear_segments.length;
    const safetyCount = items.filter((i) => i.type === "safety").length;
    const stats = [`<span class="stat">${items.length} point${items.length === 1 ? "" : "s"}</span>`];
    if (clarCount) stats.push(`<span class="stat warn">${clarCount} need${clarCount === 1 ? "s" : ""} clarification</span>`);
    if (safetyCount) stats.push(`<span class="stat danger">${safetyCount} safety</span>`);
    els.statChips.innerHTML = stats.join("");

    let html = "";
    for (const t of TYPES) {
      const group = items.filter((i) => i.type === t.key)
        .sort((a, b) => (PRIORITY_RANK[a.priority] - PRIORITY_RANK[b.priority]) || (a._idx - b._idx));
      if (!group.length) continue;
      html += `<section class="group t-${t.key}">
        <div class="group-head"><span class="group-dot"></span>${t.group}<span class="group-count">${group.length}</span></div>
        <div class="group-items">${group.map((i) => itemCard(i, i._key)).join("")}</div></section>`;
    }
    if (d.unclear_segments.length) {
      html += `<section class="group t-unclear">
        <div class="group-head"><span class="group-dot"></span>Unclear parts<span class="group-count">${d.unclear_segments.length}</span></div>
        <div class="group-items">${d.unclear_segments.map((s, i) => unclearCard(s, `u${i}`)).join("")}</div></section>`;
    }
    if (!html) html = `<div class="card empty-state">No action points found in this note.</div>`;
    els.groups.innerHTML = html;

    const m = d.meta || {};
    const fixes = m.grounding_fixes || [];
    const fixNote = fixes.length
      ? ` · <span class="grounding" title="${esc(fixes.join("\n"))}">grounding check removed ${fixes.length} unsupported detail${fixes.length === 1 ? "" : "s"}</span>`
      : "";
    els.extractMeta.innerHTML = modelLine("Extracted by", m.model_used, state.info?.extract_primary,
      `took ${fmtSecs(m.time_taken || 0)}`) + fixNote;
  }

  function renderExtractError(message) {
    els.summaryText.textContent = "";
    els.statChips.innerHTML = "";
    els.extractMeta.innerHTML = "";
    els.groups.innerHTML = `<div class="card error-state"><p>${esc(message)}</p>
      <button class="btn btn-secondary attention" type="button" data-retry>Try extracting again</button></div>`;
    els.groups.querySelector("[data-retry]").addEventListener("click", reextract);
    updateDirty();
  }

  // ------------------------------------------------------------------ quote highlighting
  // A <div> behind the transparent textarea mirrors its text; we wrap the quote in <mark>.
  const SEP = "[^\\p{L}\\p{N}\\p{M}_]+";   // anything but letters, digits, Devanagari vowel signs

  function locate(text, quote) {
    if (!quote) return null;
    const i = text.indexOf(quote);
    if (i >= 0) return [i, i + quote.length];
    const tokens = quote.split(new RegExp(SEP, "u")).filter(Boolean)
      .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    if (!tokens.length) return null;
    const m = new RegExp(tokens.join(SEP), "iu").exec(text);
    return m ? [m.index, m.index + m[0].length] : null;
  }

  // Two kinds of marks share this layer: words fixed by the cleanup step (green underline,
  // original shown on hover) and the quote of the card you clicked (accent highlight).
  state.fixes = [];        // [{original, corrected, reason, start, end}] in the CURRENT text
  state.quoteSpan = null;

  function renderBackdrop() {
    const text = els.transcript.value;
    const ranges = state.fixes.map((f, i) => ({ s: f.start, e: f.end, cls: "fix", i }));
    if (state.quoteSpan) ranges.push({ s: state.quoteSpan[0], e: state.quoteSpan[1], cls: "q" });
    const cuts = new Set([0, text.length]);
    ranges.forEach((r) => { cuts.add(r.s); cuts.add(r.e); });
    const points = [...cuts].filter((x) => x >= 0 && x <= text.length).sort((a, b) => a - b);
    let html = "";
    for (let k = 0; k < points.length - 1; k++) {
      const a = points[k], b = points[k + 1];
      const seg = esc(text.slice(a, b));
      const hit = ranges.filter((r) => r.s <= a && b <= r.e);
      if (!hit.length) { html += seg; continue; }
      const fix = hit.find((r) => r.cls === "fix");
      html += `<mark class="${hit.map((r) => r.cls).join(" ")}"${fix ? ` data-fix="${fix.i}"` : ""}>${seg}</mark>`;
    }
    els.backdrop.innerHTML = html + "\n";
    els.backdrop.scrollTop = els.transcript.scrollTop;
  }
  function clearHighlight() { state.quoteSpan = null; renderBackdrop(); }

  let lastText = "";
  function setTranscript(text, fixes) {
    els.transcript.value = text;
    lastText = text;
    state.fixes = fixes.map((f) => ({ ...f }));
    state.quoteSpan = null;
    renderFixList();
  }

  // Keep correction marks on the right words while the user edits: marks before or after
  // the edited stretch move with the text, a mark inside it is dropped (the user took over).
  function shiftFixes(oldText, newText) {
    let p = 0;
    while (p < oldText.length && p < newText.length && oldText[p] === newText[p]) p++;
    let s = 0;
    while (s < oldText.length - p && s < newText.length - p &&
           oldText[oldText.length - 1 - s] === newText[newText.length - 1 - s]) s++;
    const editEnd = oldText.length - s, delta = newText.length - oldText.length;
    state.fixes = state.fixes
      .filter((f) => f.end <= p || f.start >= editEnd)
      .map((f) => (f.start >= editEnd ? { ...f, start: f.start + delta, end: f.end + delta } : f));
  }

  function renderFixList() {
    els.fixList.hidden = !state.fixes.length;
    els.fixList.innerHTML = state.fixes.length
      ? `<span class="fix-label">Auto-corrected</span>` + state.fixes.map((f) =>
          `<span class="fix-chip" title="${esc(f.reason)}"><s>${esc(f.original)}</s> → ${esc(f.corrected)}</span>`).join("")
      : "";
  }

  // Hover a corrected word: show what speech recognition originally heard.
  const fixTip = Object.assign(document.createElement("div"), { className: "fix-tip", hidden: true });
  document.body.appendChild(fixTip);
  els.transcript.addEventListener("mousemove", (e) => {
    for (const m of els.backdrop.querySelectorAll("mark.fix")) {
      for (const r of m.getClientRects()) {
        if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom) {
          const f = state.fixes[+m.dataset.fix];
          fixTip.innerHTML = `Heard <b>“${esc(f.original)}”</b>, corrected to <b>“${esc(f.corrected)}”</b>` +
            (f.reason ? `<span>${esc(f.reason)}</span>` : "");
          fixTip.style.left = `${Math.min(e.clientX + 12, window.innerWidth - 300)}px`;
          fixTip.style.top = `${e.clientY + 18}px`;
          fixTip.hidden = false;
          return;
        }
      }
    }
    fixTip.hidden = true;
  });
  els.transcript.addEventListener("mouseleave", () => (fixTip.hidden = true));

  function highlight(quote, serverSpan) {
    const unchanged = els.transcript.value === state.extractedFrom;
    const span = (unchanged && serverSpan) || locate(els.transcript.value, quote);
    state.quoteSpan = span;
    renderBackdrop();
    if (!span) { toast("That quote isn't in the transcript any more"); return; }
    const mark = els.backdrop.querySelector("mark.q");
    const target = Math.max(0, mark.offsetTop - els.transcript.clientHeight / 3);
    els.transcript.scrollTo({ top: target, behavior: "smooth" });
  }

  // Grow the transcript box to fit its text (within limits), so short notes don't sit in a tall empty box.
  function autosize() {
    const ta = els.transcript;
    const max = window.innerWidth <= 960 ? 360 : 560;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(max, Math.max(150, ta.scrollHeight + 2))}px`;
  }

  els.transcript.addEventListener("scroll", () => (els.backdrop.scrollTop = els.transcript.scrollTop));
  els.transcript.addEventListener("input", () => {
    shiftFixes(lastText, els.transcript.value);
    lastText = els.transcript.value;
    renderFixList();
    autosize(); clearHighlight(); updateDirty();
  });
  new ResizeObserver(() => (els.backdrop.scrollTop = els.transcript.scrollTop)).observe(els.transcript);

  function activate(card) {
    const key = card.dataset.key;
    els.groups.querySelectorAll(".item.active").forEach((c) => c.classList.remove("active"));
    if (state.activeKey === key) { state.activeKey = null; clearHighlight(); return; }
    state.activeKey = key;
    card.classList.add("active");
    const d = state.extraction;
    const src = key[0] === "i" ? d.items[+key.slice(1)] : d.unclear_segments[+key.slice(1)];
    highlight(src.source_quote ?? src.quote, src.source_span);
  }
  els.groups.addEventListener("click", (e) => { const c = e.target.closest(".item"); if (c) activate(c); });
  els.groups.addEventListener("keydown", (e) => {
    const c = e.target.closest(".item");
    if (c && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); activate(c); }
  });

  // ------------------------------------------------------------------ export
  function whatsappText() {
    const d = state.extraction;
    const date = d.meta?.recording_date ? fmtLong(d.meta.recording_date) : "";
    const lines = [`*Site update${date ? ` · ${date}` : ""}*`, "", d.summary];
    for (const t of TYPES) {
      const group = d.items.filter((i) => i.type === t.key)
        .sort((a, b) => PRIORITY_RANK[a.priority] - PRIORITY_RANK[b.priority]);
      if (!group.length) continue;
      lines.push("", `*${t.emoji} ${t.group}*`);
      for (const i of group) {
        const details = [
          i.location && `📍 ${i.location}`,
          i.assignee_or_trade && `👷 ${i.assignee_or_trade}`,
          dueText(i.due) && `📅 ${dueText(i.due)}${i.due.certainty === "tentative" ? " (tentative)" : ""}`,
          i.quantity && `📦 ${i.quantity}`,
        ].filter(Boolean);
        const flag = i.priority === "high" && !["safety", "issue"].includes(i.type) ? "*[HIGH]* " : "";
        lines.push(`• ${flag}${i.description}`);
        if (details.length) lines.push(`   ${details.join(" · ")}`);
      }
    }
    const questions = [
      ...d.items.filter((i) => i.needs_clarification && i.clarification_question).map((i) => i.clarification_question),
      ...d.unclear_segments.map((s) => s.question),
    ];
    if (questions.length) {
      lines.push("", "*❓ Questions for site*");
      questions.forEach((q, n) => lines.push(`${n + 1}. ${q}`));
    }
    return lines.join("\n");
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch { /* fall back below */ }
    const ta = Object.assign(document.createElement("textarea"), { value: text });
    ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }

  els.copyBtn.addEventListener("click", async () => {
    if (!state.extraction) return;
    toast((await copyText(whatsappText())) ? "Copied. Paste it into WhatsApp" : "Couldn't copy on this browser");
  });

  els.downloadBtn.addEventListener("click", () => {
    if (!state.extraction) return;
    const payload = {
      transcript: els.transcript.value,
      transcription: state.asr && { ...state.asr, transcript: undefined },
      context: els.contextInput.value || null,
      ...state.extraction,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(blob),
      download: `sitenotes-${state.extraction.meta?.recording_date || todayLocal()}.json`,
    });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  // ------------------------------------------------------------------ misc
  els.errorClose.addEventListener("click", hideError);
  els.newNoteBtn.addEventListener("click", () => {
    if (state.busy) return;
    hideError();
    state.asr = null; state.extraction = null; state.fixes = [];
    els.recDate.value = todayLocal();
    showView("capture");
  });

  // ------------------------------------------------------------------ init
  els.recDate.value = todayLocal();
  setLang(state.lang);
  updateContextBadge();
  if (els.contextInput.value.trim()) els.contextBox.open = true;
  showView("capture");
  api("info").then((info) => (state.info = info)).catch(() => {});
})();
