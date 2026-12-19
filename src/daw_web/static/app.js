(() => {
  "use strict";

  const ROLE_COLORS = {
    lead_vocal: "#f472b6",
    backing_vocal: "#e879f9",
    guitar: "#fb923c",
    bass: "#60a5fa",
    drums: "#facc15",
    keys: "#34d399",
    synth: "#a78bfa",
    strings: "#2dd4bf",
    brass: "#fb7185",
    other: "#94a3b8",
  };

  const state = {
    project: null,
    peaksByTrack: {},
    selectedTrackId: null,
    compTargetId: null,
    selStart: 1,
    selStartBeat: 1.0,
    selEnd: 5,
    selEndBeat: 1.0,
    snapMode: "bar", // "bar" | "beat" | "half"
    dragAnchorUnits: null,
    zoom: 1.0,
    scrollLeft: 0,
    // Piano roll state for selected track
    symbolic: { notes: [], lyrics: [], abc: "" },
    symbolicLoadedKey: null,
    symbolicDirty: false,
    symbolicDirtyTrackId: null,
    symbolicSaveTimer: null,
    symbolicSavingPromise: null,
    prMinPitch: 36, // C2
    prMaxPitch: 84, // C6
    prZoomX: 2.5,   // horizontal zoom multiplier (1..10)
    prRowH: 18,     // vertical semitone row height in CSS px (10..30)
    prClipboard: null, // { spanBars, notes: [{ relTick, duration_ticks, pitch, velocity }] }
    prDrag: null,   // { mode: 'move' | 'resize', note, origStartTick, origDurTicks, origPitch, startX, startY }
    lyricGenSeed: 0,
    audioClipboard: null, // { trackId, trackName, startBar, endBar }
    // WebAudio playback engine
    audioCtx: null,
    buffers: new Map(), // trackId -> { key, buffer }
    activeNodes: new Map(), // trackId -> { source, gain, panner }
    isPlaying: false,
    playbackGen: 0,
    activeLoop: { enabled: false, start: 0, end: 0 },
    playheadSec: 0,
    playStartedAtCtx: 0,
    playStartOffsetSec: 0,
    rafId: null,
  };

  // DOM refs
  const elName = document.getElementById("project-name");
  const elMeta = document.getElementById("meta-pills");
  const elSyncDot = document.getElementById("sync-dot");
  const elConflicts = document.getElementById("conflicts-banner");
  const elTracks = document.getElementById("tracks-container");
  const elRuler = document.getElementById("ruler-canvas");
  const elRulerScroll = document.getElementById("ruler-scroll");
  const elRulerInner = document.getElementById("ruler-inner");
  const elZoomSlider = document.getElementById("zoom-slider");
  const elZoomLabel = document.getElementById("zoom-label");
  const elBounceDownload = document.getElementById("bounce-download");
  const elDropzone = document.getElementById("arrange-dropzone");
  const elDropOverlay = document.getElementById("drop-overlay");
  const elFileIngest = document.getElementById("file-ingest");
  const elClockBB = document.getElementById("clock-barbeat");
  const elClockSec = document.getElementById("clock-sec");
  const elSelStart = document.getElementById("sel-start");
  const elSelEnd = document.getElementById("sel-end");
  const elSnapSelect = document.getElementById("snap-select");
  const elSelReadout = document.getElementById("sel-readout");
  const elLoop = document.getElementById("chk-loop");
  const elActiveLabel = document.getElementById("active-track-label");
  const elCompTarget = document.getElementById("comp-target");
  const elCompXfade = document.getElementById("comp-xfade");
  const elCompGain = document.getElementById("comp-gain");
  const elCompPin = document.getElementById("comp-pin");
  const elAiMode = document.getElementById("ai-mode");
  const elAiModel = document.getElementById("ai-model");
  const elAiLang = document.getElementById("ai-lang");
  const elAiStrengthWrap = document.getElementById("ai-strength-wrap");
  const elAiStrength = document.getElementById("ai-strength");
  const elAiStemWrap = document.getElementById("ai-stem-wrap");
  const elAiStem = document.getElementById("ai-stem");
  const elAiSeed = document.getElementById("ai-seed");
  const elAiPrompt = document.getElementById("ai-prompt");
  const elAiLyrics = document.getElementById("ai-lyrics");
  const elAiRunBtn = document.getElementById("btn-ai-run");
  const elAiStatus = document.getElementById("ai-status");
  const elPRCanvas = document.getElementById("piano-roll-canvas");
  const elPRDur = document.getElementById("pr-dur");
  const elSiPreset = document.getElementById("si-preset");
  const elSiCaption = document.getElementById("si-caption");
  const elSiRef = document.getElementById("si-ref");
  const elSiLora = document.getElementById("si-lora");
  const elSiCfg = document.getElementById("si-cfg");
  const elSiRenderBtn = document.getElementById("btn-render-super");
  const elChordsInput = document.getElementById("chords-input");
  const elAbcInput = document.getElementById("abc-input");
  const elToast = document.getElementById("toast");

  let toastTimer = null;
  function showToast(msg, isError = false) {
    elToast.textContent = msg;
    elToast.classList.toggle("error", isError);
    elToast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => elToast.classList.add("hidden"), isError ? 5000 : 3000);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data.error ? `${data.type || "Error"}: ${data.error}` : `HTTP ${res.status}`;
      showToast(msg, true);
      throw new Error(msg);
    }
    return data;
  }

  function totalBarsCount() {
    if (!state.project) return 4;
    return Math.max(1, (state.project.end_bar || 2) - 1);
  }

  function barDurationSec() {
    if (!state.project) return 2.0;
    const bpm = state.project.bpm || 120.0;
    const ts = (state.project.time_signatures && state.project.time_signatures[0]) || { numerator: 4, denominator: 4 };
    const quartersPerBar = ts.numerator * (4 / ts.denominator);
    return quartersPerBar * (60.0 / bpm);
  }

  function beatsPerBar() {
    const ts = (state.project && state.project.time_signatures && state.project.time_signatures[0]) || { numerator: 4, denominator: 4 };
    return ts.numerator || 4;
  }

  function barBeatToFloatBar(bar, beat) {
    return (bar - 1) + ((beat - 1) / beatsPerBar());
  }

  function barBeatToSec(bar, beat) {
    return barBeatToFloatBar(bar, beat) * barDurationSec();
  }

  function barToSec(bar) {
    return (bar - 1) * barDurationSec();
  }

  function selBoundsFloatBars() {
    const a = barBeatToFloatBar(state.selStart, state.selStartBeat);
    const b = barBeatToFloatBar(state.selEnd, state.selEndBeat);
    return { startBarF: a, endBarF: Math.max(a + 0.125, b) };
  }

  function selBoundsSec() {
    const { startBarF, endBarF } = selBoundsFloatBars();
    return { startSec: startBarF * barDurationSec(), endSec: endBarF * barDurationSec() };
  }

  function secToBarBeat(sec) {
    const bpm = (state.project && state.project.bpm) || 120.0;
    const ts = (state.project && state.project.time_signatures && state.project.time_signatures[0]) || { numerator: 4, denominator: 4 };
    const beatSec = (60.0 / bpm) * (4 / ts.denominator);
    const totalBeats = Math.max(0, sec / beatSec);
    const bar = Math.floor(totalBeats / ts.numerator) + 1;
    const beat = (totalBeats % ts.numerator) + 1;
    return { bar, beat };
  }

  function formatSec(sec) {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const rem = (s % 60).toFixed(1).padStart(4, "0");
    return `${String(m).padStart(2, "0")}:${rem}`;
  }

  function updateClockDisplay() {
    const { bar, beat } = secToBarBeat(state.playheadSec);
    elClockBB.textContent = `${bar}:${beat.toFixed(1)}`;
    elClockSec.textContent = formatSec(state.playheadSec);
  }

  // ── WebAudio Multitrack Engine ──────────────────────────────────────

  function ensureAudioCtx() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new Ctx();
    }
    return state.audioCtx;
  }

  function dbToGain(db) {
    return Math.pow(10, db / 20);
  }

  function trackEffectiveGain(track) {
    const anySolo = state.project.tracks.some((t) => t.mix.solo);
    if (track.mix.mute || (anySolo && !track.mix.solo)) return 0.0;
    return dbToGain(track.mix.gain_db || 0);
  }

  function applyLiveMixToNodes() {
    if (!state.project) return;
    for (const track of state.project.tracks) {
      const node = state.activeNodes.get(track.id);
      if (!node) continue;
      node.gain.gain.setTargetAtTime(trackEffectiveGain(track), state.audioCtx.currentTime, 0.015);
      if (node.panner) {
        node.panner.pan.setTargetAtTime(track.mix.pan || 0, state.audioCtx.currentTime, 0.015);
      }
    }
  }

  async function loadTrackBuffer(track) {
    const ctx = ensureAudioCtx();
    const key = `${state.project.revision}:${track.clips.map((c) => c.active_take_id).join(",")}`;
    const cached = state.buffers.get(track.id);
    if (cached && cached.key === key) return cached.buffer;
    if (!track.clips || track.clips.length === 0) return null;
    const res = await fetch(`/api/tracks/${encodeURIComponent(track.id)}/audio`);
    if (!res.ok) return null;
    const arrBuf = await res.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrBuf);
    state.buffers.set(track.id, { key, buffer: audioBuf });
    return audioBuf;
  }

  function stopAudioNodes() {
    for (const { source } of state.activeNodes.values()) {
      try { source.stop(); } catch (_) {}
      try { source.disconnect(); } catch (_) {}
    }
    state.activeNodes.clear();
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  async function startPlayback(fromSec = state.playheadSec) {
    if (!state.project) return;
    const myGen = ++state.playbackGen;
    stopAudioNodes();

    const ctx = ensureAudioCtx();
    if (ctx.state === "suspended") await ctx.resume();
    if (myGen !== state.playbackGen) return;

    const loaded = await Promise.all(
      state.project.tracks.map(async (t) => [t, await loadTrackBuffer(t)])
    );
    // Abort cleanly if Play/Pause/Stop/Seek was clicked while decoding buffers
    if (myGen !== state.playbackGen) return;

    // Belt-and-suspenders: ensure zero prior nodes remain active before starting new ones
    stopAudioNodes();

    const totalDur = state.project.duration_sec || totalBarsCount() * barDurationSec();
    const loopOn = elLoop.checked;
    const { startSec: rawLoopStart, endSec: rawLoopEnd } = selBoundsSec();
    const loopStart = Math.max(0, Math.min(rawLoopStart, Math.max(0, totalDur - 0.2)));
    const loopEnd = Math.min(totalDur, Math.max(loopStart + 0.2, rawLoopEnd));
    let offset = Math.max(0, Math.min(fromSec, Math.max(0, totalDur - 0.05)));
    if (loopOn && (offset < loopStart || offset >= loopEnd)) offset = loopStart;

    state.activeLoop = { enabled: loopOn, start: loopStart, end: loopEnd };
    const now = ctx.currentTime + 0.04;
    for (const [track, buffer] of loaded) {
      if (!buffer) continue;
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      if (loopOn) {
        src.loop = true;
        src.loopStart = Math.min(loopStart, Math.max(0, buffer.duration - 0.05));
        src.loopEnd = Math.min(loopEnd, buffer.duration);
      }
      const gain = ctx.createGain();
      gain.gain.value = trackEffectiveGain(track);
      let panner = null;
      if (typeof ctx.createStereoPanner === "function") {
        panner = ctx.createStereoPanner();
        panner.pan.value = track.mix.pan || 0;
        src.connect(gain).connect(panner).connect(ctx.destination);
      } else {
        src.connect(gain).connect(ctx.destination);
      }
      src.start(now, Math.min(offset, Math.max(0, buffer.duration - 0.01)));
      state.activeNodes.set(track.id, { source: src, gain, panner });
    }

    state.isPlaying = true;
    state.playheadSec = offset;
    state.playStartedAtCtx = now;
    state.playStartOffsetSec = offset;

    const tick = () => {
      if (!state.isPlaying || myGen !== state.playbackGen) return;
      const elapsed = Math.max(0, ctx.currentTime - state.playStartedAtCtx);
      let cur = state.playStartOffsetSec + elapsed;
      if (state.activeLoop.enabled) {
        const ls = state.activeLoop.start;
        const le = state.activeLoop.end;
        const span = Math.max(0.05, le - ls);
        if (cur >= le) cur = ls + ((cur - ls) % span);
      } else if (cur >= totalDur) {
        stopPlayback(true);
        return;
      }
      state.playheadSec = cur;
      updateClockDisplay();
      drawRuler();
      drawAllTrackCanvases();
      drawPianoRoll();
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function pausePlayback() {
    state.playbackGen += 1;
    if (state.isPlaying && state.audioCtx) {
      const elapsed = Math.max(0, state.audioCtx.currentTime - state.playStartedAtCtx);
      let cur = state.playStartOffsetSec + elapsed;
      if (state.activeLoop.enabled) {
        const span = Math.max(0.05, state.activeLoop.end - state.activeLoop.start);
        if (cur >= state.activeLoop.end) cur = state.activeLoop.start + ((cur - state.activeLoop.start) % span);
      }
      state.playheadSec = cur;
    }
    state.isPlaying = false;
    stopAudioNodes();
    updateClockDisplay();
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  }

  function stopPlayback(resetToStart = true) {
    state.playbackGen += 1;
    state.isPlaying = false;
    stopAudioNodes();
    if (resetToStart) state.playheadSec = 0;
    updateClockDisplay();
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  }

  function previewPitch(midi) {
    try {
      const ctx = ensureAudioCtx();
      if (ctx.state === "suspended") ctx.resume();
      const now = ctx.currentTime;
      const freq = 440 * Math.pow(2, (midi - 69) / 12);
      const oscMain = ctx.createOscillator();
      const oscBody = ctx.createOscillator();
      const lpf = ctx.createBiquadFilter();
      const g = ctx.createGain();
      oscMain.type = "sawtooth";
      oscBody.type = "triangle";
      oscMain.frequency.setValueAtTime(freq, now);
      oscBody.frequency.setValueAtTime(freq, now);
      lpf.type = "lowpass";
      lpf.frequency.setValueAtTime(Math.min(4800, freq * 5.0 + 800), now);
      lpf.Q.setValueAtTime(0.8, now);
      g.gain.setValueAtTime(0.001, now);
      g.gain.linearRampToValueAtTime(0.36, now + 0.012);
      g.gain.setValueAtTime(0.32, now + 0.12);
      g.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
      oscMain.connect(lpf);
      oscBody.connect(lpf);
      lpf.connect(g).connect(ctx.destination);
      oscMain.start(now);
      oscBody.start(now);
      oscMain.stop(now + 0.36);
      oscBody.stop(now + 0.36);
    } catch (_) {}
  }

  // ── Canvas Rendering ────────────────────────────────────────────────

  function resizeCanvasToDisplay(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width * dpr));
    const h = Math.max(20, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h, dpr };
  }

  function drawRuler() {
    if (!state.project) return;
    const { w, h, dpr } = resizeCanvasToDisplay(elRuler);
    const ctx = elRuler.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const nBars = totalBarsCount();
    const barW = w / nBars;

    // Selection highlight
    const { startBarF, endBarF } = selBoundsFloatBars();
    const sx = startBarF * barW;
    const sw = (endBarF - startBarF) * barW;
    ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
    ctx.fillRect(sx, 0, sw, h);

    // Sections band (top 18px)
    ctx.font = `${11 * dpr}px Inter, sans-serif`;
    for (const sec of state.project.sections || []) {
      const x = (sec.start_bar - 1) * barW;
      const bw = (sec.end_bar - sec.start_bar) * barW;
      ctx.fillStyle = "rgba(99, 102, 241, 0.25)";
      ctx.fillRect(x + 1, 2 * dpr, bw - 2, 16 * dpr);
      ctx.fillStyle = "#c7d2fe";
      ctx.fillText(sec.name, x + 6 * dpr, 13 * dpr);
    }

    // Bar ticks & numbers (middle band)
    for (let b = 1; b <= nBars; b++) {
      const x = (b - 1) * barW;
      ctx.strokeStyle = "#2b364a";
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(x, 18 * dpr);
      ctx.lineTo(x, h);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.font = `${11 * dpr}px ui-monospace, monospace`;
      ctx.fillText(String(b), x + 4 * dpr, 31 * dpr);
    }

    // Chords band (bottom)
    ctx.font = `600 ${11 * dpr}px ui-monospace, monospace`;
    for (const c of state.project.chords || []) {
      const x = ((c.bar - 1) + (c.beat - 1) / 4) * barW;
      ctx.fillStyle = "#fbbf24";
      ctx.fillText(c.symbol, x + 4 * dpr, 48 * dpr);
    }

    // Playhead
    const px = (state.playheadSec / Math.max(0.01, totalBarsCount() * barDurationSec())) * w;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }

  function drawTrackCanvas(track, canvas) {
    const { w, h, dpr } = resizeCanvasToDisplay(canvas);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const nBars = totalBarsCount();
    const barW = w / nBars;
    const color = ROLE_COLORS[track.role] || ROLE_COLORS.other;

    // Bar grid lines
    ctx.strokeStyle = "#1c2432";
    ctx.lineWidth = 1 * dpr;
    for (let b = 1; b <= nBars; b++) {
      const x = (b - 1) * barW;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Clip backgrounds
    for (const clip of track.clips || []) {
      const x = (clip.start_bar - 1) * barW;
      const cw = (clip.end_bar - clip.start_bar) * barW;
      ctx.fillStyle = clip.stale ? "rgba(239, 68, 68, 0.12)" : "rgba(30, 41, 59, 0.55)";
      ctx.fillRect(x + 1, 4 * dpr, cw - 2, h - 8 * dpr);
      ctx.strokeStyle = clip.stale ? "rgba(239, 68, 68, 0.65)" : color + "66";
      ctx.lineWidth = 1 * dpr;
      ctx.strokeRect(x + 1, 4 * dpr, cw - 2, h - 8 * dpr);
    }

    // Waveform peaks
    const peaks = state.peaksByTrack[track.id];
    if (peaks && peaks.length > 0) {
      const midY = h * 0.5;
      const amp = h * 0.42;
      ctx.strokeStyle = track.mix.mute ? "#475569" : color;
      ctx.lineWidth = Math.max(1, (w / peaks.length) * 0.9);
      ctx.beginPath();
      for (let i = 0; i < peaks.length; i++) {
        const [mn, mx] = peaks[i];
        const x = (i / peaks.length) * w;
        ctx.moveTo(x, midY - mx * amp);
        ctx.lineTo(x, midY - mn * amp);
      }
      ctx.stroke();
    }

    // Pin overlays (amber diagonal hatch)
    for (const pin of track.pins || []) {
      const x = (pin.start_bar - 1) * barW;
      const pw = (pin.end_bar - pin.start_bar) * barW;
      ctx.save();
      ctx.beginPath();
      ctx.rect(x, 0, pw, h);
      ctx.clip();
      ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
      ctx.fillRect(x, 0, pw, h);
      ctx.strokeStyle = "rgba(245, 158, 11, 0.35)";
      ctx.lineWidth = 1.2 * dpr;
      const step = 10 * dpr;
      for (let hx = x - h; hx < x + pw + h; hx += step) {
        ctx.beginPath();
        ctx.moveTo(hx, h);
        ctx.lineTo(hx + h, 0);
        ctx.stroke();
      }
      ctx.restore();
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.5 * dpr;
      ctx.strokeRect(x + 1, 1, pw - 2, h - 2);
      const label = [pin.lock_audio ? "AUDIO" : "", pin.lock_symbolic ? "SYM" : ""].filter(Boolean).join("+");
      ctx.fillStyle = "#fcd34d";
      ctx.font = `700 ${10 * dpr}px Inter, sans-serif`;
      ctx.fillText(`PIN ${label}`, x + 5 * dpr, 14 * dpr);
    }

    // Selection overlay
    const { startBarF, endBarF } = selBoundsFloatBars();
    const sx = startBarF * barW;
    const sw = (endBarF - startBarF) * barW;
    ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fillRect(sx, 0, sw, h);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    ctx.lineWidth = 1 * dpr;
    ctx.strokeRect(sx, 0, sw, h);

    // Playhead
    const px = (state.playheadSec / Math.max(0.01, nBars * barDurationSec())) * w;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }

  function drawAllTrackCanvases() {
    if (!state.project) return;
    for (const track of state.project.tracks) {
      const canvas = document.querySelector(`canvas.track-canvas[data-track="${CSS.escape(track.id)}"]`);
      if (canvas) drawTrackCanvas(track, canvas);
    }
  }

  // ── Piano Roll ──────────────────────────────────────────────────────

  const BLACK_KEYS = new Set([1, 3, 6, 8, 10]);
  const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const PR_KEY_W = 46;
  const PR_RULER_H = 18;

  function prMetricsCss() {
    const wrap = document.getElementById("piano-roll-wrap");
    const wrapW = (wrap && wrap.clientWidth) ? wrap.clientWidth : 900;
    const nBars = totalBarsCount();
    const rows = state.prMaxPitch - state.prMinPitch + 1;
    const barPx = Math.max(24, 44 * (state.prZoomX || 2.5));
    const cssW = Math.max(wrapW - 2, Math.round(PR_KEY_W + nBars * barPx));
    const gridCssW = Math.max(10, cssW - PR_KEY_W);
    const effBarPx = gridCssW / nBars;
    const rowH = Math.max(8, state.prRowH || 18);
    const cssH = Math.round(PR_RULER_H + rows * rowH);
    return { wrap, wrapW, nBars, rows, cssW, cssH, gridCssW, effBarPx, rowH };
  }

  function centerPianoRollView(focusSelection = true) {
    const wrap = document.getElementById("piano-roll-wrap");
    if (!wrap || !state.project) return;
    const m = prMetricsCss();
    // Scroll vertically to median note pitch (or C4..G4 for empty vocal/melody tracks)
    const notes = state.symbolic.notes || [];
    let targetPitch = 65; // F4 default
    if (notes.length > 0) {
      const sorted = notes.map((n) => n.pitch).sort((a, b) => a - b);
      targetPitch = sorted[Math.floor(sorted.length / 2)];
    }
    const targetY = PR_RULER_H + (state.prMaxPitch - targetPitch) * m.rowH;
    wrap.scrollTop = Math.max(0, targetY - wrap.clientHeight * 0.45);
    if (focusSelection) {
      const selX = PR_KEY_W + (state.selStart - 1) * m.effBarPx;
      wrap.scrollLeft = Math.max(0, selX - 60);
    }
  }

  function drawPianoRoll() {
    if (!state.project) return;
    const m = prMetricsCss();
    const dpr = window.devicePixelRatio || 1;
    elPRCanvas.style.width = `${m.cssW}px`;
    elPRCanvas.style.height = `${m.cssH}px`;
    const w = Math.max(1, Math.round(m.cssW * dpr));
    const h = Math.max(1, Math.round(m.cssH * dpr));
    if (elPRCanvas.width !== w || elPRCanvas.height !== h) {
      elPRCanvas.width = w;
      elPRCanvas.height = h;
    }
    const ctx = elPRCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const keyW = PR_KEY_W * dpr;
    const rulerH = PR_RULER_H * dpr;
    const gridW = Math.max(10, w - keyW);
    const rowH = m.rowH * dpr;
    const nBars = m.nBars;
    const barW = gridW / nBars;

    // Top bar-number ruler
    ctx.fillStyle = "#121721";
    ctx.fillRect(0, 0, w, rulerH);
    ctx.strokeStyle = "#293548";
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, rulerH);
    ctx.lineTo(w, rulerH);
    ctx.stroke();

    // Horizontal pitch rows + piano key strip
    for (let p = state.prMinPitch; p <= state.prMaxPitch; p++) {
      const y = rulerH + (state.prMaxPitch - p) * rowH;
      const isBlack = BLACK_KEYS.has(p % 12);
      ctx.fillStyle = isBlack ? "#0d1119" : "#121824";
      ctx.fillRect(keyW, y, gridW, rowH);

      // Subtle horizontal grid divider between rows
      ctx.strokeStyle = p % 12 === 0 ? "#243044" : "#161e2c";
      ctx.lineWidth = (p % 12 === 0 ? 1.1 : 0.6) * dpr;
      ctx.beginPath();
      ctx.moveTo(keyW, y + rowH);
      ctx.lineTo(w, y + rowH);
      ctx.stroke();

      ctx.fillStyle = isBlack ? "#1e293b" : "#cbd5e1";
      ctx.fillRect(0, y, keyW - 1, Math.max(1, rowH - 0.5));
      if (p % 12 === 0 || (!isBlack && m.rowH >= 15)) {
        ctx.fillStyle = p % 12 === 0 ? "#020617" : "#475569";
        const fontPx = Math.max(8, Math.min(11, m.rowH * 0.68)) * dpr;
        ctx.font = `${p % 12 === 0 ? "700" : "500"} ${fontPx}px ui-monospace, monospace`;
        const lbl = `${NOTE_NAMES[p % 12]}${Math.floor(p / 12) - 1}`;
        ctx.fillText(lbl, 4 * dpr, y + rowH - 3 * dpr);
      }
    }

    // Selection shading
    const sx = keyW + (state.selStart - 1) * barW;
    const sw = (state.selEnd - state.selStart) * barW;
    ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fillRect(sx, rulerH, sw, h - rulerH);
    ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
    ctx.fillRect(sx, 0, sw, rulerH);

    // Vertical bar/beat/sub-beat lines + bar numbers
    for (let b = 0; b < nBars; b++) {
      const bx = keyW + b * barW;
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(bx, 0);
      ctx.lineTo(bx, h);
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.font = `600 ${10 * dpr}px ui-monospace, monospace`;
      ctx.fillText(String(b + 1), bx + 4 * dpr, rulerH - 4 * dpr);

      for (let beat = 1; beat < 4; beat++) {
        const x = bx + (beat / 4) * barW;
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 0.8 * dpr;
        ctx.beginPath();
        ctx.moveTo(x, rulerH);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      if (m.effBarPx >= 110) {
        ctx.strokeStyle = "#141b28";
        ctx.lineWidth = 0.5 * dpr;
        for (let sub = 1; sub < 16; sub++) {
          if (sub % 4 === 0) continue;
          const x = bx + (sub / 16) * barW;
          ctx.beginPath();
          ctx.moveTo(x, rulerH);
          ctx.lineTo(x, h);
          ctx.stroke();
        }
      }
    }

    // Draw notes (with optional syllable label from note._syllable or state.symbolic.lyrics)
    const track = state.project.tracks.find((t) => t.id === state.selectedTrackId);
    const color = (track && ROLE_COLORS[track.role]) || "#38bdf8";
    const ppq = state.project.ppq || 960;
    const ticksPerBar = ppq * 4;
    const lyricAtTick = new Map();
    for (const l of state.symbolic.lyrics || []) {
      const tk = l.start_tick !== undefined ? l.start_tick : l.tick;
      if (tk !== undefined && l.text) lyricAtTick.set(tk, l.text);
    }
    for (const n of state.symbolic.notes || []) {
      if (n.pitch < state.prMinPitch || n.pitch > state.prMaxPitch) continue;
      const x = keyW + (n.start_tick / ticksPerBar) * barW;
      const nw = Math.max(6 * dpr, (n.duration_ticks / ticksPerBar) * barW);
      const y = rulerH + (state.prMaxPitch - n.pitch) * rowH;
      ctx.fillStyle = color;
      ctx.fillRect(x + 1, y + 1, nw - 2, Math.max(3, rowH - 2));
      ctx.strokeStyle = "#0b0e14";
      ctx.lineWidth = 1 * dpr;
      ctx.strokeRect(x + 1, y + 1, nw - 2, Math.max(3, rowH - 2));
      const syl = n._syllable || lyricAtTick.get(n.start_tick) || "";
      if (m.rowH >= 13 && nw >= 18 * dpr) {
        ctx.fillStyle = "#0b0e14";
        ctx.font = `700 ${Math.min(10, m.rowH * 0.58) * dpr}px ui-monospace, monospace`;
        const pitchLbl = `${NOTE_NAMES[n.pitch % 12]}${Math.floor(n.pitch / 12) - 1}`;
        ctx.fillText(syl || pitchLbl, x + 3 * dpr, y + rowH - 3 * dpr);
      }
    }

    // Playhead
    const px = keyW + (state.playheadSec / Math.max(0.01, nBars * barDurationSec())) * gridW;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }

  // ── UI Rendering & Interactions ─────────────────────────────────────

  function applyZoomLayout() {
    const pct = `${Math.round(state.zoom * 100)}%`;
    elZoomLabel.textContent = pct;
    elRulerInner.style.width = pct;
    for (const inner of document.querySelectorAll(".track-lane-inner")) {
      inner.style.width = pct;
    }
    syncHorizontalScroll(state.scrollLeft, null);
    drawRuler();
    drawAllTrackCanvases();
  }

  function syncHorizontalScroll(left, sourceEl) {
    state.scrollLeft = left;
    if (sourceEl !== elRulerScroll) elRulerScroll.scrollLeft = left;
    for (const wrap of document.querySelectorAll(".track-lane-wrap")) {
      if (wrap !== sourceEl) wrap.scrollLeft = left;
    }
  }

  function openDrawerTab(tabName) {
    for (const b of document.querySelectorAll(".tab")) {
      b.classList.toggle("active", b.dataset.tab === tabName);
    }
    for (const p of document.querySelectorAll(".tab-panel")) {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    }
    if (tabName === "piano-roll") {
      requestAnimationFrame(() => {
        drawPianoRoll();
        centerPianoRollView(true);
      });
    }
  }

  async function uploadIngestFile(file) {
    if (!file) return;
    const role = window.prompt(
      `Ingest "${file.name}" at bar ${state.selStart} — Track role (guitar, lead_vocal, bass, drums, keys, synth, other):`,
      "guitar"
    );
    if (role === null) return;
    const qs = new URLSearchParams({
      filename: file.name,
      role: role.trim() || "guitar",
      start_bar: String(state.selStart),
      pin: "1",
      transcribe: "1",
      transcriber_backend: "dsp",
    });
    showToast(`Ingesting ${file.name} at bar ${state.selStart}…`);
    const res = await fetch(`/api/ingest?${qs.toString()}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.error || `Ingest failed (HTTP ${res.status})`, true);
      return;
    }
    showToast(`Ingested ${file.name} -> track "${data.track_id}" (pinned bars ${data.clip.start_bar}..${data.clip.end_bar})`);
    state.selectedTrackId = data.track_id;
    await refreshProject(true);
  }

  function syncSelectionInputs() {
    const maxEnd = totalBarsCount() + 1;
    state.selStart = Math.max(1, Math.min(state.selStart, maxEnd - 1));
    state.selEnd = Math.max(state.selStart, Math.min(state.selEnd, maxEnd));
    if (state.selEnd === state.selStart && state.selEndBeat <= state.selStartBeat) {
      state.selEnd = Math.min(maxEnd, state.selStart + 1);
      state.selEndBeat = 1.0;
    }
    elSelStart.value = String(state.selStart);
    elSelEnd.value = String(state.selEnd);
    if (elSelReadout) {
      const { startSec, endSec } = selBoundsSec();
      const sLbl = state.selStartBeat === 1 ? `${state.selStart}` : `${state.selStart}:${state.selStartBeat.toFixed(1)}`;
      const eLbl = state.selEndBeat === 1 ? `${state.selEnd}` : `${state.selEnd}:${state.selEndBeat.toFixed(1)}`;
      elSelReadout.textContent = `Sel ${sLbl}..${eLbl} (${startSec.toFixed(1)}s–${endSec.toFixed(1)}s) •`;
    }
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  }

  async function doCompFromTrack(sourceTrackId) {
    const targetId = state.compTargetId || (elCompTarget && elCompTarget.value);
    if (!targetId) {
      showToast("Pick or create a Comp Target track first", true);
      return;
    }
    if (targetId === sourceTrackId) {
      showToast("Source and Comp Target track are the same", true);
      return;
    }
    const xfade = parseFloat(elCompXfade.value) || 25.0;
    const gainDb = parseFloat(elCompGain.value) || 0.0;
    const pin = Boolean(elCompPin.checked);
    await api(`/api/tracks/${encodeURIComponent(targetId)}/comp`, {
      method: "POST",
      body: JSON.stringify({
        source_track_id: sourceTrackId,
        start_bar: state.selStart,
        end_bar: state.selEnd,
        start_beat: state.selStartBeat,
        end_beat: state.selEndBeat,
        crossfade_ms: xfade,
        gain_db: gainDb,
        pin,
      }),
    });
    const srcTrack = state.project.tracks.find((t) => t.id === sourceTrackId);
    const dstTrack = state.project.tracks.find((t) => t.id === targetId);
    showToast(`Comped ${srcTrack ? srcTrack.name : sourceTrackId} → ${dstTrack ? dstTrack.name : targetId} (${xfade}ms xfade)`);
    await refreshProject(true);
    if (state.isPlaying) startPlayback(state.playheadSec);
  }

  function setSaveNotesLabel(mode) {
    const btn = document.getElementById("btn-save-notes");
    if (!btn) return;
    if (mode === "dirty") btn.textContent = "Save Notes •";
    else if (mode === "saving") btn.textContent = "Saving…";
    else if (mode === "saved") btn.textContent = "✓ Saved";
    else btn.textContent = "Save Notes";
  }

  function _symbolicEndBar() {
    const ppq = (state.project && state.project.ppq) || 960;
    const ticksPerBar = ppq * (beatsPerBar() || 4);
    let maxBar = totalBarsCount() + 1;
    for (const n of state.symbolic.notes || []) {
      const endBar = Math.ceil(((n.start_tick || 0) + (n.duration_ticks || 1)) / ticksPerBar) + 1;
      if (endBar > maxBar) maxBar = endBar;
    }
    for (const l of state.symbolic.lyrics || []) {
      const tk = l.start_tick !== undefined ? l.start_tick : (l.tick || 0);
      const endBar = Math.floor(tk / ticksPerBar) + 2;
      if (endBar > maxBar) maxBar = endBar;
    }
    return maxBar;
  }

  async function saveSymbolicFull(trackIdOverride) {
    const tid = trackIdOverride || state.symbolicDirtyTrackId || state.selectedTrackId;
    if (!tid || !state.project) return;
    if (state.symbolicSaveTimer) {
      clearTimeout(state.symbolicSaveTimer);
      state.symbolicSaveTimer = null;
    }
    const endBar = _symbolicEndBar();
    const notesSnapshot = (state.symbolic.notes || []).slice();
    const lyricsSnapshot = (state.symbolic.lyrics || []).slice();
    state.symbolicDirty = false;
    state.symbolicDirtyTrackId = null;
    setSaveNotesLabel("saving");
    const p = api(`/api/tracks/${encodeURIComponent(tid)}/symbolic`, {
      method: "POST",
      body: JSON.stringify({
        start_bar: 1,
        end_bar: endBar,
        notes: notesSnapshot,
        lyrics: lyricsSnapshot,
      }),
    })
      .then(() => {
        if (!state.symbolicDirty) setSaveNotesLabel("saved");
      })
      .catch((err) => {
        state.symbolicDirty = true;
        state.symbolicDirtyTrackId = tid;
        setSaveNotesLabel("dirty");
        showToast(`Auto-save failed: ${err.message || err}`, true);
      })
      .finally(() => {
        if (state.symbolicSavingPromise === p) state.symbolicSavingPromise = null;
      });
    state.symbolicSavingPromise = p;
    return p;
  }

  function markSymbolicDirty() {
    if (!state.selectedTrackId || !state.project) return;
    state.symbolicDirty = true;
    state.symbolicDirtyTrackId = state.selectedTrackId;
    setSaveNotesLabel("dirty");
    if (state.symbolicSaveTimer) clearTimeout(state.symbolicSaveTimer);
    state.symbolicSaveTimer = setTimeout(() => {
      state.symbolicSaveTimer = null;
      if (state.symbolicDirty) saveSymbolicFull();
    }, 450);
  }

  async function flushSymbolicSave() {
    if (state.symbolicSaveTimer) {
      clearTimeout(state.symbolicSaveTimer);
      state.symbolicSaveTimer = null;
    }
    if (state.symbolicDirty) {
      await saveSymbolicFull();
    } else if (state.symbolicSavingPromise) {
      await state.symbolicSavingPromise;
    }
  }

  function syncTrackControlsFromMetadata(track, sym) {
    if (!track) return;
    const clips = track.clips || [];
    const lastClip = clips.length ? clips[clips.length - 1] : null;
    const provParams = (lastClip && lastClip.provenance && lastClip.provenance.params) || {};
    const takeParams = (lastClip && lastClip.params) || {};

    // Restore track caption into Super-Instrument input
    const trackCaption =
      (track.identity && track.identity.prompt) ||
      provParams.caption ||
      takeParams.caption ||
      "";
    if (elSiCaption && trackCaption) {
      elSiCaption.value = trackCaption;
    }

    // Restore lyrics into #si-lyrics (prefer symbolic.lyrics, fallback to active take provenance)
    const siLyricsEl = document.getElementById("si-lyrics");
    if (siLyricsEl) {
      const symLyrs = (sym && sym.lyrics) || [];
      let restored = "";
      if (symLyrs.length) {
        restored = symLyrs
          .map((l) => String(l.text || "").trim())
          .filter(Boolean)
          .join(" / ")
          .replace(/\n+/g, " / ");
      } else if (provParams.lyrics && String(provParams.lyrics).trim() !== "[Instrumental]") {
        restored = String(provParams.lyrics)
          .trim()
          .replace(/\n+/g, " / ");
      }
      siLyricsEl.value = restored;
    }
  }

  async function selectTrack(trackId, opts = {}) {
    const projId = (state.project && state.project.id) || "";
    const loadKey = `${projId}:${trackId}`;
    const alreadyLoaded = state.symbolicLoadedKey === loadKey;

    // Never lose unsaved piano-roll edits when clicking track rows!
    if (state.symbolicDirty) {
      await flushSymbolicSave();
    } else if (state.symbolicSavingPromise) {
      await state.symbolicSavingPromise;
    }

    state.selectedTrackId = trackId;
    const track = state.project.tracks.find((t) => t.id === trackId);
    elActiveLabel.textContent = track ? `Track: ${track.name} (${track.role}, ${track.renderer})` : "No track selected";
    for (const row of document.querySelectorAll(".track-row")) {
      row.classList.toggle("selected", row.dataset.track === trackId);
    }
    if (!track) return;
    renderProvenancePanel(track);

    // If clicking the already-loaded track in the same project, keep current piano roll intact!
    if (alreadyLoaded && !opts.forceReload && state.symbolic && Array.isArray(state.symbolic.notes)) {
      drawPianoRoll();
      return;
    }
    try {
      const sym = await api(`/api/tracks/${encodeURIComponent(trackId)}/symbolic`);
      state.symbolic = sym;
      state.symbolicLoadedKey = loadKey;
      state.symbolicDirty = false;
      state.symbolicDirtyTrackId = null;
      setSaveNotesLabel("default");
      elAbcInput.value = sym.abc || "";
      syncTrackControlsFromMetadata(track, sym);
      drawPianoRoll();
      centerPianoRollView(false);
    } catch (_) {}
  }

  function renderProvenancePanel(track) {
    const elProv = document.getElementById("provenance-body");
    if (!elProv) return;
    if (!track) {
      elProv.textContent = "Select a track to inspect provenance.";
      return;
    }
    const fmtProv = (pr) => {
      if (!pr) return "  (none)";
      const head = [
        `op=${pr.operation}`,
        pr.producer ? `producer=${pr.producer}` : "",
        pr.model ? `model=${pr.model}` : "",
        pr.lora ? `lora=${pr.lora}` : "",
        pr.seed !== null && pr.seed !== undefined ? `seed=${pr.seed}` : "",
      ].filter(Boolean).join(" | ");
      const ins = (pr.inputs || []).map((i) => `    ← [${i.kind}${i.role ? ":" + i.role : ""}] ${i.ref}${i.range_bars ? ` bars ${i.range_bars[0]}..${i.range_bars[1]}` : ""}`).join("\n");
      const paramsStr = pr.params && Object.keys(pr.params).length ? `    params: ${JSON.stringify(pr.params)}` : "";
      return [`  ${head}`, ins, paramsStr].filter(Boolean).join("\n");
    };
    const lines = [`=== Track: ${track.name} (${track.id}, role=${track.role}) ===`];
    lines.push("Identity provenance:");
    lines.push(fmtProv(track.identity && track.identity.provenance));
    lines.push("Symbolic provenance:");
    lines.push(fmtProv(track.symbolic_provenance));
    lines.push(`Clips (${(track.clips || []).length}):`);
    for (const c of track.clips || []) {
      const tk = (c.takes_meta || []).find((t) => t.id === c.active_take_id);
      lines.push(`\n• ${c.id} [bars ${c.start_bar}..${c.end_bar}] active=${c.active_take_id}`);
      lines.push(fmtProv(tk && tk.provenance));
    }
    elProv.textContent = lines.join("\n");
  }

  function renderProjectUI() {
    const p = state.project;
    if (!p) return;
    elName.textContent = p.name;
    const btnUndo = document.getElementById("btn-undo");
    const btnRedo = document.getElementById("btn-redo");
    if (btnUndo) btnUndo.disabled = !p.can_undo;
    if (btnRedo) btnRedo.disabled = !p.can_redo;
    elMeta.innerHTML = [
      `<span class="pill">${p.bpm} BPM</span>`,
      `<span class="pill">Key ${p.key}</span>`,
      `<span class="pill">${totalBarsCount()} bars</span>`,
      `<span class="pill">rev ${p.revision}</span>`,
    ].join("");

    if (p.pinned_conflicts && p.pinned_conflicts.length > 0) {
      elConflicts.classList.remove("hidden");
      elConflicts.textContent =
        "Pinned conflicts: " +
        p.pinned_conflicts.map((c) => `${c.track_id}[${c.bars[0]}..${c.bars[1]}) (${c.reasons.join(", ")})`).join(" | ");
    } else {
      elConflicts.classList.add("hidden");
    }

    // Update chords editor text
    elChordsInput.value = (p.chords || [])
      .map((c) => (Math.abs(c.beat - 1) < 0.01 ? `${c.bar}:${c.symbol}` : `${c.bar}.${c.beat}:${c.symbol}`))
      .join(" ");
    const elProjBars = document.getElementById("proj-bars");
    if (elProjBars) elProjBars.value = String(totalBarsCount());

    if (!state.selectedTrackId || !p.tracks.some((t) => t.id === state.selectedTrackId)) {
      state.selectedTrackId = p.tracks.length ? p.tracks[0].id : null;
    }
    if (!state.compTargetId || !p.tracks.some((t) => t.id === state.compTargetId)) {
      const compTrack = p.tracks.find((t) => t.id === "comp" || t.id.startsWith("comp"));
      state.compTargetId = compTrack ? compTrack.id : (p.tracks.length ? p.tracks[0].id : null);
    }
    if (elCompTarget) {
      elCompTarget.innerHTML = p.tracks
        .map((t) => `<option value="${t.id}" ${t.id === state.compTargetId ? "selected" : ""}>${t.name}</option>`)
        .join("");
    }

    elTracks.innerHTML = "";
    for (const track of p.tracks) {
      const color = ROLE_COLORS[track.role] || ROLE_COLORS.other;
      const hasStale = track.clips.some((c) => c.stale);
      const staleTip = track.clips
        .flatMap((c) => c.stale_reasons || [])
        .join("; ");
      const hasPinInSel = (track.pins || []).some(
        (pin) => pin.start_bar < state.selEnd && state.selStart < pin.end_bar
      );

      const row = document.createElement("div");
      row.className = "track-row" + (track.id === state.selectedTrackId ? " selected" : "");
      row.dataset.track = track.id;

      // Build Take A/B selector for first clip with multiple takes (or first clip)
      const multiClip = track.clips.find((c) => (c.takes || []).length > 1) || track.clips[0];
      let takeSelectHtml = "";
      if (multiClip && (multiClip.takes || []).length > 0) {
        const opts = multiClip.takes
          .map((tid, idx) => {
            const sel = tid === multiClip.active_take_id ? "selected" : "";
            return `<option value="${tid}" ${sel}>Take ${idx + 1} (${tid.slice(-4)})</option>`;
          })
          .join("");
        takeSelectHtml = `<select class="take-select" data-clip="${multiClip.id}" title="Switch active take (A/B)">${opts}</select>`;
      }

      row.innerHTML = `
        <div class="track-header" style="border-left-color:${color}">
          <div class="track-title-row">
            <span class="track-name" title="${track.id}">${track.name}</span>
            <span class="role-tag">${track.role}</span>
            ${hasStale ? `<span class="stale-badge" title="${staleTip}">STALE</span>` : ""}
          </div>
          <div class="track-controls-row">
            <button class="btn btn-xs btn-toggle ${track.mix.mute ? "active-m" : ""}" data-act="mute" title="Mute">M</button>
            <button class="btn btn-xs btn-toggle ${track.mix.solo ? "active-s" : ""}" data-act="solo" title="Solo">S</button>
            <input class="slider-mini" type="range" min="-24" max="6" step="0.5" value="${track.mix.gain_db}" data-act="gain" title="Gain ${track.mix.gain_db} dB" />
            <input class="slider-mini" type="range" min="-1" max="1" step="0.05" value="${track.mix.pan}" data-act="pan" title="Pan ${track.mix.pan}" />
            <button class="btn btn-xs btn-toggle ${hasPinInSel ? "active-pin" : ""}" data-act="pin" title="Pin/Unpin selected bars">${hasPinInSel ? "Unpin" : "Pin"}</button>
          </div>
          <div class="track-controls-row">
            ${takeSelectHtml}
            ${track.id !== state.compTargetId
              ? `<button class="btn btn-xs btn-comp" data-act="comp-from" title="Copy selected range from this track into Comp Target">✂ → Comp</button>`
              : `<span class="role-tag" style="color:#86efac;border:1px solid #22c55e;">COMP TARGET</span>`}
            <button class="btn btn-xs" data-act="inpaint" title="Open ACE-Step Repaint/Cover/Lego for this track">✨ AI</button>
            <button class="btn btn-xs" data-act="render" title="Render selected bars">Render</button>
            <button class="btn btn-xs" data-act="plan" title="Plan symbolic score.abc (YuE2)">Plan</button>
            <button class="btn btn-xs" data-act="explode" title="Explode track into stems">Explode</button>
          </div>
        </div>
        <div class="track-lane-wrap">
          <div class="timeline-inner track-lane-inner" style="width:${Math.round(state.zoom * 100)}%">
            <canvas class="track-canvas" data-track="${track.id}" height="86"></canvas>
          </div>
        </div>
      `;

      const header = row.querySelector(".track-header");
      header.addEventListener("click", (e) => {
        if (e.target.closest("button,input,select")) return;
        selectTrack(track.id);
      });

      header.querySelector('[data-act="mute"]').addEventListener("click", async () => {
        track.mix.mute = !track.mix.mute;
        applyLiveMixToNodes();
        await api(`/api/tracks/${encodeURIComponent(track.id)}/mix`, {
          method: "POST",
          body: JSON.stringify({ mute: track.mix.mute }),
        });
        await refreshProject(false);
      });

      header.querySelector('[data-act="solo"]').addEventListener("click", async () => {
        track.mix.solo = !track.mix.solo;
        applyLiveMixToNodes();
        await api(`/api/tracks/${encodeURIComponent(track.id)}/mix`, {
          method: "POST",
          body: JSON.stringify({ solo: track.mix.solo }),
        });
        await refreshProject(false);
      });

      const gainEl = header.querySelector('[data-act="gain"]');
      gainEl.addEventListener("input", () => {
        track.mix.gain_db = parseFloat(gainEl.value);
        gainEl.title = `Gain ${track.mix.gain_db} dB`;
        applyLiveMixToNodes();
      });
      gainEl.addEventListener("change", () => {
        api(`/api/tracks/${encodeURIComponent(track.id)}/mix`, {
          method: "POST",
          body: JSON.stringify({ gain_db: parseFloat(gainEl.value) }),
        });
      });

      const panEl = header.querySelector('[data-act="pan"]');
      panEl.addEventListener("input", () => {
        track.mix.pan = parseFloat(panEl.value);
        panEl.title = `Pan ${track.mix.pan}`;
        applyLiveMixToNodes();
      });
      panEl.addEventListener("change", () => {
        api(`/api/tracks/${encodeURIComponent(track.id)}/mix`, {
          method: "POST",
          body: JSON.stringify({ pan: parseFloat(panEl.value) }),
        });
      });

      header.querySelector('[data-act="pin"]').addEventListener("click", async () => {
        await api(`/api/tracks/${encodeURIComponent(track.id)}/pin`, {
          method: "POST",
          body: JSON.stringify({
            start_bar: state.selStart,
            end_bar: state.selEnd,
            unlock: hasPinInSel,
            lock_audio: true,
            lock_symbolic: true,
          }),
        });
        showToast(hasPinInSel ? `Unpinned ${track.name} [${state.selStart}..${state.selEnd})` : `Pinned ${track.name} [${state.selStart}..${state.selEnd})`);
        await refreshProject(false);
      });

      const takeSel = header.querySelector(".take-select");
      if (takeSel) {
        takeSel.addEventListener("change", async () => {
          await api(`/api/tracks/${encodeURIComponent(track.id)}/select-take`, {
            method: "POST",
            body: JSON.stringify({ clip_id: takeSel.dataset.clip, take_id: takeSel.value }),
          });
          showToast(`Switched ${track.name} active take`);
          await refreshProject(true);
        });
      }

      header.querySelector('[data-act="plan"]').addEventListener("click", async () => {
        const style = window.prompt(`YuE2 style prompt for planning "${track.name}":`, track.identity.prompt || `${track.role}, ${state.project.bpm} BPM`);
        if (style === null) return;
        const lyrics = window.prompt("Lyrics (or [Instrumental]):", "[Instrumental]");
        if (lyrics === null) return;
        showToast(`Planning score.abc for ${track.name} [${state.selStart}..${state.selEnd})…`);
        await api(`/api/tracks/${encodeURIComponent(track.id)}/plan`, {
          method: "POST",
          body: JSON.stringify({
            start_bar: state.selStart,
            end_bar: state.selEnd,
            adapter: "yue2",
            params: { style, lyrics },
          }),
        });
        showToast(`Planned score.abc for ${track.name}`);
        state.selectedTrackId = track.id;
        await refreshProject(false);
        openDrawerTab("abc");
      });

      header.querySelector('[data-act="render"]').addEventListener("click", async () => {
        showToast(`Rendering ${track.name} [${state.selStart}..${state.selEnd})…`);
        await api(`/api/tracks/${encodeURIComponent(track.id)}/render`, {
          method: "POST",
          body: JSON.stringify({ start_bar: state.selStart, end_bar: state.selEnd }),
        });
        showToast(`Rendered ${track.name} [${state.selStart}..${state.selEnd})`);
        await refreshProject(true);
      });

      const compBtn = header.querySelector('[data-act="comp-from"]');
      if (compBtn) {
        compBtn.addEventListener("click", () => doCompFromTrack(track.id));
      }

      header.querySelector('[data-act="inpaint"]').addEventListener("click", () => {
        selectTrack(track.id);
        openDrawerTab("comp-ai");
        if (elAiPrompt && !elAiPrompt.value.trim() && track.identity && track.identity.prompt) {
          elAiPrompt.value = track.identity.prompt;
        }
        showToast(`Ready to run ACE-Step on "${track.name}" — edit prompt/lyrics below and click Run`);
      });

      header.querySelector('[data-act="explode"]').addEventListener("click", async () => {
        const backend = window.prompt(
          `Explode "${track.name}" into stems — backend ('auto' for neural HTDemucs/BasicPitch or 'dsp' for fast CPU):`,
          "auto"
        );
        if (!backend) return;
        showToast(`Exploding ${track.name} (${backend})…`);
        const res = await api("/api/explode", {
          method: "POST",
          body: JSON.stringify({
            source_track_id: track.id,
            start_bar: 1,
            end_bar: totalBarsCount() + 1,
            separator_params: { backend: backend.trim() },
            transcriber_params: { backend: backend.trim() },
          }),
        });
        const count = Object.keys((res.report && res.report.stems) || {}).length;
        showToast(`Exploded ${track.name} into ${count} beat-aligned stems`);
        await refreshProject(true);
      });

      // Synchronized horizontal scrolling across track lanes and ruler
      const laneWrap = row.querySelector(".track-lane-wrap");
      laneWrap.scrollLeft = state.scrollLeft;
      laneWrap.addEventListener("scroll", () => syncHorizontalScroll(laneWrap.scrollLeft, laneWrap));

      // Timeline drag selection (bar, beat, or 1/2 beat snap)
      const canvas = row.querySelector("canvas.track-canvas");
      const unitsPerBar = () => {
        if (state.snapMode === "beat") return beatsPerBar();
        if (state.snapMode === "half") return beatsPerBar() * 2;
        return 1;
      };
      const unitToBarBeat = (u) => {
        const upb = unitsPerBar();
        const bar = Math.floor(u / upb) + 1;
        const beat = 1.0 + ((u % upb) / upb) * beatsPerBar();
        return { bar, beat };
      };
      const xToUnit = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const frac = Math.max(0, Math.min(0.9999, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        return Math.floor(frac * totalBarsCount() * unitsPerBar());
      };
      const applyUnitRange = (uA, uB) => {
        const lo = Math.min(uA, uB);
        const hi = Math.max(uA, uB) + 1;
        const s = unitToBarBeat(lo);
        const e = unitToBarBeat(hi);
        state.selStart = s.bar;
        state.selStartBeat = s.beat;
        state.selEnd = e.bar;
        state.selEndBeat = e.beat;
        syncSelectionInputs();
      };
      canvas.addEventListener("mousedown", (ev) => {
        selectTrack(track.id);
        const u = xToUnit(ev);
        state.dragAnchorUnits = u;
        applyUnitRange(u, u);
      });
      canvas.addEventListener("mousemove", (ev) => {
        if (state.dragAnchorUnits === null) return;
        const u = xToUnit(ev);
        applyUnitRange(state.dragAnchorUnits, u);
      });

      elTracks.appendChild(row);
    }

    syncSelectionInputs();
    if (state.selectedTrackId) selectTrack(state.selectedTrackId);
  }

  window.addEventListener("mouseup", () => {
    const wasDraggingSelection = state.dragAnchorUnits !== null;
    state.dragAnchorUnits = null;
    state.prDrag = null;
    if (wasDraggingSelection && state.isPlaying && elLoop.checked) {
      startPlayback(state.playheadSec);
    }
  });

  async function refreshPeaks() {
    if (!state.project) return;
    await Promise.all(
      state.project.tracks.map(async (t) => {
        if (!t.clips || t.clips.length === 0) {
          state.peaksByTrack[t.id] = [];
          return;
        }
        try {
          const data = await api(`/api/tracks/${encodeURIComponent(t.id)}/peaks?bins=600`);
          state.peaksByTrack[t.id] = data.peaks || [];
        } catch (_) {}
      })
    );
    drawAllTrackCanvases();
  }

  async function refreshProject(reloadPeaks = true) {
    state.project = await api("/api/project");
    renderProjectUI();
    if (reloadPeaks) await refreshPeaks();
    drawRuler();
    drawAllTrackCanvases();
  }

  // ── Ruler Seek ──────────────────────────────────────────────────────

  elRuler.addEventListener("click", (ev) => {
    if (!state.project) return;
    const rect = elRuler.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    state.playheadSec = frac * totalBarsCount() * barDurationSec();
    updateClockDisplay();
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
    if (state.isPlaying) startPlayback(state.playheadSec);
  });

  // ── Piano Roll Interactive Drag (Move, Resize, Add, Right-Click Delete) ─

  function prEventToCoords(ev) {
    const rect = elPRCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const keyW = PR_KEY_W;
    const gridW = Math.max(10, rect.width - keyW);
    const nBars = totalBarsCount();
    const ppq = (state.project && state.project.ppq) || 960;
    const ticksPerBar = ppq * 4;
    const stepTicks = ppq / 4; // 1/16th grid
    const rawTick = ((x - keyW) / gridW) * nBars * ticksPerBar;
    const snappedTick = Math.max(0, Math.floor(rawTick / stepTicks) * stepTicks);
    const rowH = Math.max(8, state.prRowH || 18);
    const pitch = state.prMaxPitch - Math.floor((y - PR_RULER_H) / rowH);
    const ticksPerPx = (nBars * ticksPerBar) / gridW;
    return { x, y, keyW, rawTick, snappedTick, pitch, stepTicks, ticksPerPx };
  }

  function hitTestNote(coords) {
    const notes = state.symbolic.notes || [];
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i];
      if (n.pitch !== coords.pitch) continue;
      if (coords.rawTick >= n.start_tick && coords.rawTick <= n.start_tick + n.duration_ticks) {
        const rightDistPx = (n.start_tick + n.duration_ticks - coords.rawTick) / Math.max(1e-6, coords.ticksPerPx);
        return { index: i, note: n, edge: rightDistPx <= 8 };
      }
    }
    return null;
  }

  elPRCanvas.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    if (!state.project || !state.selectedTrackId) return;
    const coords = prEventToCoords(ev);
    if (coords.x < coords.keyW) return;
    const hit = hitTestNote(coords);
    if (hit) {
      state.symbolic.notes.splice(hit.index, 1);
      drawPianoRoll();
      markSymbolicDirty();
    }
  });

  elPRCanvas.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || !state.project || !state.selectedTrackId) return;
    const coords = prEventToCoords(ev);
    if (coords.y < PR_RULER_H) return;
    if (coords.x < coords.keyW) {
      if (coords.pitch >= state.prMinPitch && coords.pitch <= state.prMaxPitch) previewPitch(coords.pitch);
      return;
    }
    if (coords.pitch < state.prMinPitch || coords.pitch > state.prMaxPitch) return;

    const hit = hitTestNote(coords);
    if (hit) {
      if (ev.shiftKey) {
        state.symbolic.notes.splice(hit.index, 1);
        drawPianoRoll();
        markSymbolicDirty();
        return;
      }
      // Alt+Drag (or Ctrl+Drag) clones the clicked note so you can drag copies anywhere!
      let targetNote = hit.note;
      let dragMode = hit.edge ? "resize" : "move";
      if (ev.altKey || ev.ctrlKey || ev.metaKey) {
        targetNote = {
          id: `pr-${Date.now()}-${Math.floor(Math.random() * 10000)}`,
          start_tick: hit.note.start_tick,
          duration_ticks: hit.note.duration_ticks,
          pitch: hit.note.pitch,
          velocity: hit.note.velocity || 96,
        };
        state.symbolic.notes.push(targetNote);
        dragMode = "move";
        previewPitch(targetNote.pitch);
      }
      state.prDrag = {
        mode: dragMode,
        note: targetNote,
        origStartTick: targetNote.start_tick,
        origDurTicks: targetNote.duration_ticks,
        origPitch: targetNote.pitch,
        startTickAtDown: coords.snappedTick,
        lastPreviewPitch: targetNote.pitch,
      };
      drawPianoRoll();
      return;
    }

    // Add a new note on empty grid cell and allow immediate resize/drag
    const ppq = state.project.ppq || 960;
    const durBeats = parseFloat(elPRDur.value) || 1.0;
    const durTicks = Math.max(coords.stepTicks, Math.round(durBeats * ppq));
    const newNote = {
      id: `pr-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
      start_tick: coords.snappedTick,
      duration_ticks: durTicks,
      pitch: coords.pitch,
      velocity: 96,
    };
    state.symbolic.notes.push(newNote);
    previewPitch(coords.pitch);
    state.prDrag = {
      mode: "move",
      note: newNote,
      origStartTick: newNote.start_tick,
      origDurTicks: newNote.duration_ticks,
      origPitch: newNote.pitch,
      startTickAtDown: coords.snappedTick,
      lastPreviewPitch: newNote.pitch,
      created: true,
    };
    drawPianoRoll();
    markSymbolicDirty();
  });

  elPRCanvas.addEventListener("mousemove", (ev) => {
    if (!state.project || !state.selectedTrackId) return;
    const coords = prEventToCoords(ev);
    if (!state.prDrag) {
      const hit = coords.x >= coords.keyW ? hitTestNote(coords) : null;
      elPRCanvas.style.cursor = hit ? (hit.edge ? "ew-resize" : "grab") : "pointer";
      return;
    }
    const d = state.prDrag;
    const deltaTicks = coords.snappedTick - d.startTickAtDown;
    if (d.mode === "resize") {
      elPRCanvas.style.cursor = "ew-resize";
      d.note.duration_ticks = Math.max(coords.stepTicks, d.origDurTicks + deltaTicks);
    } else {
      elPRCanvas.style.cursor = "grabbing";
      d.note.start_tick = Math.max(0, d.origStartTick + deltaTicks);
      const clampedPitch = Math.max(state.prMinPitch, Math.min(state.prMaxPitch, coords.pitch));
      if (clampedPitch !== d.note.pitch) {
        d.note.pitch = clampedPitch;
        if (clampedPitch !== d.lastPreviewPitch) {
          d.lastPreviewPitch = clampedPitch;
          previewPitch(clampedPitch);
        }
      }
    }
    drawPianoRoll();
  });

  window.addEventListener("mouseup", () => {
    if (state.prDrag) {
      const d = state.prDrag;
      state.prDrag = null;
      const changed =
        d.created ||
        d.note.start_tick !== d.origStartTick ||
        d.note.duration_ticks !== d.origDurTicks ||
        d.note.pitch !== d.origPitch;
      if (changed) markSymbolicDirty();
    }
  });

  document.getElementById("btn-save-notes").addEventListener("click", async () => {
    if (!state.selectedTrackId) return;
    await saveSymbolicFull(state.selectedTrackId);
    const totalN = (state.symbolic.notes || []).length;
    showToast(`Saved ${totalN} notes`);
    await refreshProject(false);
  });

  // Instant CPU preview of Piano Roll control guide melody (solo or over backing mix) before GPU render
  let guidePreviewAudio = null;
  let guidePreviewUrl = null;
  function stopGuidePreview() {
    if (guidePreviewAudio) {
      guidePreviewAudio.pause();
      guidePreviewAudio = null;
    }
    if (guidePreviewUrl) {
      URL.revokeObjectURL(guidePreviewUrl);
      guidePreviewUrl = null;
    }
    const b1 = document.getElementById("btn-preview-guide");
    const b2 = document.getElementById("btn-preview-guide-mix");
    if (b1) b1.textContent = "▶ Preview Guide";
    if (b2) b2.textContent = "▶ Guide + Mix";
  }

  async function playGuidePreview(withMix) {
    if (guidePreviewAudio) {
      stopGuidePreview();
      return;
    }
    if (!state.selectedTrackId || !state.project) return;
    const ppq = state.project.ppq || 960;
    const t0 = (state.selStart - 1) * ppq * 4;
    const t1 = (state.selEnd - 1) * ppq * 4;
    const regionNotes = (state.symbolic.notes || []).filter((n) => (n.start_tick + n.duration_ticks) > t0 && n.start_tick < t1);
    if (!regionNotes.length) {
      showToast("No notes in selected bar range to preview", true);
      return;
    }
    const btn = document.getElementById(withMix ? "btn-preview-guide-mix" : "btn-preview-guide");
    if (btn) btn.textContent = "⏹ Stop Preview";
    try {
      const resp = await fetch(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/guide-preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_bar: state.selStart,
          end_bar: state.selEnd,
          notes: regionNotes,
          with_mix: withMix,
        }),
      });
      if (!resp.ok) throw new Error(`Preview failed (${resp.status})`);
      const blob = await resp.blob();
      guidePreviewUrl = URL.createObjectURL(blob);
      guidePreviewAudio = new Audio(guidePreviewUrl);
      guidePreviewAudio.addEventListener("ended", stopGuidePreview);
      await guidePreviewAudio.play();
      showToast(`Previewing ${regionNotes.length} guide notes [${state.selStart}..${state.selEnd})${withMix ? " + mix" : ""}`);
    } catch (err) {
      stopGuidePreview();
      showToast(String(err), true);
    }
  }

  const btnPrevGuide = document.getElementById("btn-preview-guide");
  if (btnPrevGuide) btnPrevGuide.addEventListener("click", () => playGuidePreview(false));
  const btnPrevGuideMix = document.getElementById("btn-preview-guide-mix");
  if (btnPrevGuideMix) btnPrevGuideMix.addEventListener("click", () => playGuidePreview(true));

  // Piano Roll Note Copy / Paste / Duplicate (supports cross-track pasting & Alt+Drag cloning)
  function prCopySelectedNotes() {
    if (!state.project || !state.selectedTrackId) return false;
    const ppq = state.project.ppq || 960;
    const ticksPerBar = ppq * 4;
    const t0 = (state.selStart - 1) * ticksPerBar;
    const t1 = (state.selEnd - 1) * ticksPerBar;
    const sel = (state.symbolic.notes || []).filter((n) => n.start_tick >= t0 && n.start_tick < t1);
    if (!sel.length) {
      showToast(`No notes in selected bars [${state.selStart}..${state.selEnd}) to copy`, true);
      return false;
    }
    state.prClipboard = {
      spanBars: Math.max(1, state.selEnd - state.selStart),
      notes: sel.map((n) => ({
        relTick: n.start_tick - t0,
        duration_ticks: n.duration_ticks,
        pitch: n.pitch,
        velocity: n.velocity || 96,
      })),
    };
    showToast(`Copied ${sel.length} notes from bars [${state.selStart}..${state.selEnd})`);
    return true;
  }

  function prPasteAtBar(destStartBar) {
    if (!state.project || !state.selectedTrackId) return false;
    if (!state.prClipboard || !state.prClipboard.notes.length) {
      showToast("Piano Roll clipboard is empty — select bars and click Copy Sel (Ctrl+C) first", true);
      return false;
    }
    const ppq = state.project.ppq || 960;
    const ticksPerBar = ppq * 4;
    const destT0 = (destStartBar - 1) * ticksPerBar;
    if (!state.symbolic.notes) state.symbolic.notes = [];
    for (const c of state.prClipboard.notes) {
      state.symbolic.notes.push({
        id: `pr-${Date.now()}-${Math.floor(Math.random() * 100000)}`,
        start_tick: destT0 + c.relTick,
        duration_ticks: c.duration_ticks,
        pitch: c.pitch,
        velocity: c.velocity,
      });
    }
    drawPianoRoll();
    markSymbolicDirty();
    showToast(`Pasted ${state.prClipboard.notes.length} notes at bar ${destStartBar} (auto-saved)`);
    return true;
  }

  function prDuplicateSelection() {
    if (!prCopySelectedNotes()) return;
    const span = state.prClipboard.spanBars;
    const destBar = state.selEnd;
    prPasteAtBar(destBar);
    // Advance selection to the newly duplicated region so repeated Ctrl+D chains cleanly
    state.selStart = destBar;
    state.selEnd = destBar + span;
    syncSelectionInputs();
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  }

  const btnPRCopy = document.getElementById("btn-pr-copy");
  if (btnPRCopy) btnPRCopy.addEventListener("click", prCopySelectedNotes);
  const btnPRPaste = document.getElementById("btn-pr-paste");
  if (btnPRPaste) btnPRPaste.addEventListener("click", () => prPasteAtBar(state.selStart));
  const btnPRDup = document.getElementById("btn-pr-dup");
  if (btnPRDup) btnPRDup.addEventListener("click", prDuplicateSelection);

  // Piano Roll Zoom (Horizontal, Vertical, Fit Selection, Expand Drawer, Ctrl/Alt+Wheel)
  const elPRZoomX = document.getElementById("pr-zoom-x");
  const elPRZoomY = document.getElementById("pr-zoom-y");
  const elPRWrap = document.getElementById("piano-roll-wrap");
  if (elPRZoomX) {
    elPRZoomX.addEventListener("input", () => {
      state.prZoomX = parseFloat(elPRZoomX.value) || 2.5;
      drawPianoRoll();
    });
  }
  if (elPRZoomY) {
    elPRZoomY.addEventListener("input", () => {
      state.prRowH = parseInt(elPRZoomY.value, 10) || 18;
      drawPianoRoll();
    });
  }
  const btnPRFitSel = document.getElementById("btn-pr-fit-sel");
  if (btnPRFitSel) {
    btnPRFitSel.addEventListener("click", () => {
      if (!elPRWrap || !state.project) return;
      const selBars = Math.max(1, state.selEnd - state.selStart);
      const targetBarPx = Math.max(44, (elPRWrap.clientWidth - PR_KEY_W - 24) / selBars);
      state.prZoomX = Math.max(1, Math.min(10, Math.round((targetBarPx / 44) * 4) / 4));
      if (elPRZoomX) elPRZoomX.value = String(state.prZoomX);
      drawPianoRoll();
      centerPianoRollView(true);
    });
  }
  const btnPRTall = document.getElementById("btn-pr-tall");
  if (btnPRTall) {
    btnPRTall.addEventListener("click", () => {
      const drawer = document.querySelector(".drawer");
      if (!drawer) return;
      const tall = drawer.classList.toggle("tall");
      btnPRTall.textContent = tall ? "⤡ Compact" : "⤢ Expand";
      setTimeout(() => {
        drawPianoRoll();
        drawRuler();
        drawAllTrackCanvases();
      }, 160);
    });
  }
  if (elPRWrap) {
    elPRWrap.addEventListener(
      "wheel",
      (ev) => {
        if (ev.ctrlKey) {
          ev.preventDefault();
          const next = Math.max(1, Math.min(10, state.prZoomX + (ev.deltaY < 0 ? 0.5 : -0.5)));
          state.prZoomX = Math.round(next * 4) / 4;
          if (elPRZoomX) elPRZoomX.value = String(state.prZoomX);
          drawPianoRoll();
        } else if (ev.altKey) {
          ev.preventDefault();
          state.prRowH = Math.max(10, Math.min(30, state.prRowH + (ev.deltaY < 0 ? 2 : -2)));
          if (elPRZoomY) elPRZoomY.value = String(state.prRowH);
          drawPianoRoll();
        }
      },
      { passive: false }
    );
  }

  // ── Lyrics -> Guide Notes Generator (Finnish-aware syllabifier + contour) ──

  const FI_VOWELS = new Set(["a", "e", "i", "o", "u", "y", "ä", "ö", "å"]);
  const FI_VOICELESS = new Set(["k", "p", "t", "s", "h", "f", "c", "q", "x"]);
  const FI_DIPHTHONGS = new Set([
    "ai", "ei", "oi", "ui", "yi", "äi", "öi",
    "au", "eu", "iu", "ou",
    "ey", "iy", "äy", "öy",
    "ie", "uo", "yö",
  ]);

  function finnishPhoneticGapSec(prevRawSyl, nextRawSyl, sameWord) {
    const p = (prevRawSyl || "").toLowerCase().replace(/[^a-zäöå]/g, "");
    const n = (nextRawSyl || "").toLowerCase().replace(/[^a-zäöå]/g, "");
    const endC = p.length ? p[p.length - 1] : "";
    const begC = n.length ? n[0] : "";
    const endVless = FI_VOICELESS.has(endC);
    const begVless = FI_VOICELESS.has(begC);
    if (!sameWord) {
      if (endVless && begVless) return 0.095;
      if (begVless) return 0.065;
      if (endVless) return 0.050;
      return 0.022;
    }
    if (endVless && begVless) {
      return endC === begC ? 0.105 : 0.090;
    }
    if (begVless) return 0.055;
    if (endVless) return 0.040;
    return 0.0; // Voiced-to-voiced inside a word: seamless legato!
  }
  const NOTE_PC_MAP = {
    C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, F: 5,
    "F#": 6, Gb: 6, G: 7, "G#": 8, Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11, H: 11,
  };

  function syllabifyWord(rawWord, lang = "fi") {
    const clean = rawWord.replace(/^[^a-zA-ZäöåÄÖÅéèêüÜßñÑ]+|[^a-zA-ZäöåÄÖÅéèêüÜßñÑ]+$/g, "");
    if (!clean) return [];
    const lower = clean.toLowerCase();
    const isV = (ch) => FI_VOWELS.has(ch) || ch === "é" || ch === "è" || ch === "ü";
    const nuclei = [];
    let i = 0;
    while (i < lower.length) {
      if (!isV(lower[i])) {
        i++;
        continue;
      }
      const start = i;
      if (i + 1 < lower.length && isV(lower[i + 1])) {
        const pair = lower[i] + lower[i + 1];
        const sameV = lower[i] === lower[i + 1];
        if (sameV || (lang === "fi" ? FI_DIPHTHONGS.has(pair) : true)) {
          i += 2;
        } else {
          i += 1;
        }
      } else {
        i += 1;
      }
      nuclei.push([start, i]);
    }
    if (nuclei.length <= 1) return [clean];
    const parts = [];
    let prevCut = 0;
    for (let k = 0; k < nuclei.length - 1; k++) {
      const endA = nuclei[k][1];
      const startB = nuclei[k + 1][0];
      const cut = startB === endA ? endA : startB - 1;
      parts.push(clean.slice(prevCut, cut));
      prevCut = cut;
    }
    parts.push(clean.slice(prevCut));
    return parts.filter(Boolean);
  }

  function parseKeyScale(keyStr) {
    const m = String(keyStr || "C").trim().match(/^([A-GH][#b]?)(m|min|minor)?/i);
    const rootName = m ? m[1][0].toUpperCase() + (m[1][1] || "") : "C";
    const rootPc = NOTE_PC_MAP[rootName] !== undefined ? NOTE_PC_MAP[rootName] : 0;
    const isMinor = !!(m && m[2]);
    const intervals = isMinor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
    return { rootPc, isMinor, intervals };
  }

  function buildScaleNotes(rootPc, intervals, loMidi, hiMidi) {
    const out = [];
    for (let midi = loMidi; midi <= hiMidi; midi++) {
      const rel = ((midi - rootPc) % 12 + 12) % 12;
      if (intervals.includes(rel)) out.push(midi);
    }
    return out.length ? out : [60, 62, 64, 67, 69];
  }

  function chordTonesAtTick(tick, fallbackRootPc, fallbackMinor) {
    const chords = (state.project && state.project.chords) || [];
    let active = null;
    for (const c of chords) {
      if (c.tick <= tick) active = c;
      else break;
    }
    if (!active || !active.symbol) {
      return fallbackMinor
        ? [fallbackRootPc, (fallbackRootPc + 3) % 12, (fallbackRootPc + 7) % 12]
        : [fallbackRootPc, (fallbackRootPc + 4) % 12, (fallbackRootPc + 7) % 12];
    }
    const m = String(active.symbol).trim().match(/^([A-GH][#b]?)(m(?!aj)|min|dim|aug)?/i);
    const rn = m ? m[1][0].toUpperCase() + (m[1][1] || "") : "C";
    const pc = NOTE_PC_MAP[rn] !== undefined ? NOTE_PC_MAP[rn] : fallbackRootPc;
    const qual = m && m[2] ? m[2].toLowerCase() : "";
    if (qual.startsWith("dim")) return [pc, (pc + 3) % 12, (pc + 6) % 12];
    if (qual.startsWith("m")) return [pc, (pc + 3) % 12, (pc + 7) % 12];
    return [pc, (pc + 4) % 12, (pc + 7) % 12];
  }

  function generateNotesFromLyrics() {
    if (!state.project || !state.selectedTrackId) {
      showToast("Valitse ensin raita", true);
      return;
    }
    const siLyricsEl = document.getElementById("si-lyrics");
    const siLangEl = document.getElementById("si-lang");
    const siStyleEl = document.getElementById("si-lyric-style");
    const raw = (siLyricsEl && siLyricsEl.value.trim()) || (elAiLyrics && elAiLyrics.value.trim()) || "";
    if (!raw) {
      showToast("Kirjoita ensin sanat Lyrics-kenttään!", true);
      return;
    }
    const lang = (siLangEl && siLangEl.value) || "fi";
    const caption = (elSiCaption && elSiCaption.value) || "";
    const stylePick = (siStyleEl && siStyleEl.value) || "auto";
    const isSpoken =
      stylePick === "spoken" ||
      (stylePick === "auto" && /\b(spoken|speech|talking|narration|rap)\b/i.test(caption));
    const isMale = /\b(male|baritone|tenor|man)\b/i.test(caption) && !/\bfemale\b/i.test(caption);

    const rawPhrases = raw
      .split(/\s*(?:\/|\r?\n)\s*/)
      .map((s) => s.replace(/\[[^\]]*\]/g, "").trim())
      .filter(Boolean);

    const tokens = [];
    rawPhrases.forEach((phrase, pIdx) => {
      const words = phrase.split(/\s+/).filter(Boolean);
      const phraseStartIdx = tokens.length;
      words.forEach((w, wIdx) => {
        const punctMatch = w.match(/([.,!?;:]+)$/);
        const punct = punctMatch ? punctMatch[1] : "";
        const syls = syllabifyWord(w, lang);
        syls.forEach((s, sIdx) => {
          const sl = s.toLowerCase();
          const hasDiphthong = sl.length >= 2 && [...FI_DIPHTHONGS].some((d) => sl.includes(d));
          const isClosed = /[bcdfghjklmnpqrstvwxz]$/.test(sl);
          const isLong =
            /([aeiouyäöå])\1/i.test(s) ||
            hasDiphthong ||
            (isClosed && sIdx < syls.length - 1) ||
            (sIdx === syls.length - 1 && punct !== "");
          tokens.push({
            text: sIdx < syls.length - 1 ? `${s}-` : s,
            rawSyl: s,
            wordKey: `${pIdx}:${wIdx}`,
            wordStart: sIdx === 0,
            wordEnd: sIdx === syls.length - 1,
            isLong,
            phraseIdx: pIdx,
            phraseStart: false,
            phraseEnd: false,
            punct: sIdx === syls.length - 1 ? punct : "",
          });
        });
      });
      if (tokens.length > phraseStartIdx) {
        tokens[phraseStartIdx].phraseStart = true;
        tokens[tokens.length - 1].phraseEnd = true;
      }
    });

    if (!tokens.length) {
      showToast("Lyriikoista ei löytynyt tavutettavia sanoja", true);
      return;
    }

    const sb = state.selStart;
    const eb = state.selEndBeat > 1.0 ? state.selEnd + 1 : state.selEnd;
    const availBeats = Math.max(2, (eb - sb) * 4);
    const ppq = state.project.ppq || 960;
    const t0 = (sb - 1) * ppq * 4;
    const t1 = (eb - 1) * ppq * 4;

    const plan = [];
    let cursor = 0.0;
    for (let idx = 0; idx < tokens.length; idx++) {
      const tok = tokens[idx];
      let step;
      if (isSpoken) {
        step = tok.phraseEnd ? 0.85 : tok.isLong ? 0.6 : 0.45;
      } else {
        step = tok.phraseEnd ? 1.25 : tok.isLong ? 0.75 : 0.5;
      }
      const dur = Math.max(0.25, step * (isSpoken ? 0.92 : 0.94));
      plan.push({ tok, startBeat: cursor, durBeat: dur });
      cursor += step;
      if (tok.phraseEnd && idx < tokens.length - 1) {
        cursor += isSpoken ? 1.5 : 1.0;
      } else if (tok.punct && /[,;:]/.test(tok.punct)) {
        cursor += 0.5;
      } else if (tok.punct && /[.!?]/.test(tok.punct) && idx < tokens.length - 1) {
        cursor += 1.0;
      }
    }

    const maxUsableBeats = Math.max(1.5, availBeats - (isSpoken ? 0.75 : 0.25));
    let scale = 1.0;
    if (cursor > maxUsableBeats) {
      scale = maxUsableBeats / cursor;
    } else if (!isSpoken && cursor < availBeats * 0.55) {
      scale = Math.min(1.65, (availBeats * 0.82) / Math.max(0.5, cursor));
    }

    const { rootPc, isMinor, intervals } = parseKeyScale(state.project.key);
    const seed = state.lyricGenSeed++;
    let loMidi, hiMidi;
    if (isSpoken) {
      loMidi = isMale ? 48 : 57;
      hiMidi = isMale ? 55 : 64;
    } else {
      loMidi = isMale ? 50 : 60;
      hiMidi = isMale ? 64 : 76;
    }
    const scaleNotes = buildScaleNotes(rootPc, intervals, loMidi, hiMidi);
    const midIdx = Math.floor(scaleNotes.length * (isSpoken ? 0.58 : 0.52));

    const newNotes = [];
    const newLyrics = [];
    const stepTicks = ppq / 4;
    const bpm = Number(state.project.bpm) || 120;
    const ticksPerSec = (bpm / 60.0) * ppq;
    let prevScaleIdx = midIdx;

    for (let i = 0; i < plan.length; i++) {
      const item = plan[i];
      const tok = item.tok;
      const relStartTicks = Math.round((item.startBeat * scale * ppq) / stepTicks) * stepTicks;
      let durTicks = Math.max(stepTicks, Math.round((item.durBeat * scale * ppq) / stepTicks) * stepTicks);
      const startTick = t0 + relStartTicks;
      if (startTick >= t1 - stepTicks) break;

      if (i + 1 < plan.length) {
        const nextTok = plan[i + 1].tok;
        const nextRelStart = Math.round((plan[i + 1].startBeat * scale * ppq) / stepTicks) * stepTicks;
        const slotTicks = nextRelStart - relStartTicks;
        const sameWord = tok.wordKey === nextTok.wordKey;
        const isPhraseBreak = tok.phraseEnd || (tok.punct && /[.,!?;:]/.test(tok.punct));
        if (!isPhraseBreak && slotTicks > 0) {
          // Phonetic voicing-aware Finnish boundary: 0ms legato for voiced, real F0 gap for k/p/t/s/h!
          const gapSec = finnishPhoneticGapSec(tok.rawSyl, nextTok.rawSyl, sameWord);
          const gapTicks = Math.round(gapSec * ticksPerSec);
          const minNoteTicks = Math.max(60, Math.round(0.06 * ticksPerSec));
          durTicks = Math.max(minNoteTicks, slotTicks - gapTicks);
        } else {
          const maxDur = slotTicks - Math.round(stepTicks * 0.15);
          if (maxDur >= stepTicks) durTicks = Math.min(durTicks, maxDur);
        }
      }
      durTicks = Math.min(durTicks, t1 - startTick);

      let pitch;
      let vel = tok.wordStart ? 100 : 88;

      if (isSpoken) {
        const phraseLen = tokens.filter((t) => t.phraseIdx === tok.phraseIdx).length;
        const posInPhrase =
          tokens.slice(0, i + 1).filter((t) => t.phraseIdx === tok.phraseIdx).length - 1;
        const progress = phraseLen > 1 ? posInPhrase / (phraseLen - 1) : 0;
        let idx = Math.round(
          (scaleNotes.length - 1) * (0.72 - 0.55 * progress) + ((seed + tok.phraseIdx) % 2 === 1 ? 0.4 : 0)
        );
        if (tok.wordStart && !tok.phraseEnd) idx += 1;
        if (tok.punct.includes("!")) {
          idx = scaleNotes.length - 1;
          vel = 112;
        } else if (tok.punct.includes("?")) {
          idx = Math.min(scaleNotes.length - 1, idx + 2);
          vel = 102;
        } else if (tok.phraseEnd) {
          idx = Math.max(0, Math.min(1, idx - 1));
          vel = 84;
        }
        idx = Math.max(0, Math.min(scaleNotes.length - 1, idx));
        pitch = scaleNotes[idx];
      } else {
        const chordPcs = chordTonesAtTick(startTick, rootPc, isMinor);
        const shape = (seed + tok.phraseIdx) % 3;
        const phraseLen = tokens.filter((t) => t.phraseIdx === tok.phraseIdx).length;
        const posInPhrase =
          tokens.slice(0, i + 1).filter((t) => t.phraseIdx === tok.phraseIdx).length - 1;
        const progress = phraseLen > 1 ? posInPhrase / (phraseLen - 1) : 0;
        const arch =
          shape === 0
            ? Math.sin(progress * Math.PI) * 2.5
            : shape === 1
            ? (progress < 0.65 ? progress * 3.0 : (1 - progress) * 2.5)
            : (0.7 - progress) * 2.5;
        let targetIdx = Math.max(0, Math.min(scaleNotes.length - 1, Math.round(midIdx + arch)));
        if (tok.wordStart || tok.phraseEnd) {
          let bestIdx = targetIdx;
          let bestDist = 99;
          for (let sIdx = 0; sIdx < scaleNotes.length; sIdx++) {
            if (!chordPcs.includes(scaleNotes[sIdx] % 12)) continue;
            const d = Math.abs(sIdx - targetIdx);
            if (d < bestDist) {
              bestDist = d;
              bestIdx = sIdx;
            }
          }
          targetIdx = bestIdx;
        } else {
          const delta = Math.max(-2, Math.min(2, targetIdx - prevScaleIdx));
          targetIdx = Math.max(0, Math.min(scaleNotes.length - 1, prevScaleIdx + delta));
        }
        if (tok.punct.includes("!")) vel = 114;
        prevScaleIdx = targetIdx;
        pitch = scaleNotes[targetIdx];
      }

      newNotes.push({
        id: `lyr_${Date.now()}_${i}`,
        start_tick: startTick,
        duration_ticks: durTicks,
        pitch,
        velocity: vel,
        _syllable: tok.text,
      });
      newLyrics.push({ start_tick: startTick, text: tok.text });
    }

    state.symbolic.notes = (state.symbolic.notes || [])
      .filter((n) => n.start_tick < t0 || n.start_tick >= t1)
      .concat(newNotes)
      .sort((a, b) => a.start_tick - b.start_tick);
    state.symbolic.lyrics = (state.symbolic.lyrics || [])
      .filter((l) => {
        const tk = l.start_tick !== undefined ? l.start_tick : l.tick;
        return tk < t0 || tk >= t1;
      })
      .concat(newLyrics)
      .sort((a, b) => a.start_tick - b.start_tick);

    drawPianoRoll();
    centerPianoRollView(true);
    markSymbolicDirty();
    const previewStr = newNotes.map((n) => n._syllable).join(" ");
    showToast(
      `Generated ${newNotes.length} ${isSpoken ? "spoken" : "melody"} notes [${sb}..${eb}): ${previewStr}`
    );
  }

  const btnLyricsToNotes = document.getElementById("btn-lyrics-to-notes");
  if (btnLyricsToNotes) {
    btnLyricsToNotes.addEventListener("click", () => generateNotesFromLyrics());
  }

  if (elSiPreset) {
    elSiPreset.addEventListener("change", () => {
      if (elSiCaption) elSiCaption.value = elSiPreset.value;
      const isSpoken = /spoken word|conversational speech|talking rhythm/i.test(elSiPreset.value);
      const isVoc = !isSpoken && (elSiPreset.value.includes("singing voice") || elSiPreset.value.includes("vocals"));
      if (elSiCfg) elSiCfg.value = isSpoken ? "2.4" : isVoc ? "2.6" : "2.0";
      const siSteps = document.getElementById("si-steps");
      if (siSteps && (isVoc || isSpoken)) siSteps.value = "32";
      const siLoraScale = document.getElementById("si-lora-scale");
      if (siLoraScale) {
        siLoraScale.value = isSpoken ? "0.70" : isVoc ? "0.82" : "";
      }
      const siLang = document.getElementById("si-lang");
      if (siLang && elSiPreset.value.includes("in finnish")) siLang.value = "fi";
      else if (siLang && elSiPreset.value.includes("in english")) siLang.value = "en";
    });
  }

  async function loadLorasAndRefs() {
    try {
      const data = await api("/api/loras");
      if (elSiLora && data.loras) {
        const defLbl = data.default_lora ? ` (${data.default_lora})` : "";
        elSiLora.innerHTML =
          `<option value="">LoRA: Auto${defLbl}</option>` +
          data.loras.map((l) => `<option value="${l.path}">${l.label || l.name}</option>`).join("");
      }
      if (elSiRef && data.refs) {
        elSiRef.innerHTML =
          `<option value="">Ref: Text only</option>` +
          data.refs.map((r) => `<option value="${r.path}">Ref: ${r.name}</option>`).join("");
      }
    } catch (_) {}
  }

  if (elSiLora) {
    elSiLora.addEventListener("change", () => {
      const isTurbo = /turbo/i.test(elSiLora.value || "");
      const siSteps = document.getElementById("si-steps");
      if (isTurbo) {
        if (siSteps) siSteps.value = "8";
        if (elSiCfg) elSiCfg.value = "1.0";
      } else {
        if (siSteps && siSteps.value === "8") siSteps.value = "24";
        if (elSiCfg && parseFloat(elSiCfg.value) <= 1.0) elSiCfg.value = "2.0";
      }
    });
  }

  if (elSiRenderBtn) {
    elSiRenderBtn.addEventListener("click", async () => {
      if (!state.selectedTrackId) {
        showToast("Select a track first", true);
        return;
      }
      const ppq = state.project.ppq || 960;
      const sb = state.selStart;
      const eb = state.selEndBeat > 1.0 ? state.selEnd + 1 : state.selEnd;
      const t0 = (sb - 1) * ppq * 4;
      const t1 = (eb - 1) * ppq * 4;
      const regionNotes = (state.symbolic.notes || []).filter((n) => n.start_tick >= t0 && n.start_tick < t1);
      let regionLyrics = (state.symbolic.lyrics || []).filter((l) => {
        const tk = l.start_tick !== undefined ? l.start_tick : l.tick;
        return tk >= t0 && tk < t1;
      });

      const siLyricsEl = document.getElementById("si-lyrics");
      const siLangEl = document.getElementById("si-lang");
      const rawLyrics = (siLyricsEl && siLyricsEl.value.trim()) || (elAiLyrics && elAiLyrics.value.trim()) || "";
      const captionStr = (elSiCaption && elSiCaption.value.trim()) || "solo expressive musical instrument";
      const isSpoken = /\b(spoken|speech|talking|narration|rap)\b/i.test(captionStr);
      let formattedLyrics = "";
      if (rawLyrics) {
        const formattedLines = rawLyrics
          .split(/\s*\/\s*/)
          .map((s) => s.trim())
          .filter(Boolean)
          .join("\n");
        // Stage 5 Dual-LoRA: [Chorus] produces pure singing (vs 50% speech on [Verse])
        const defaultTag = isSpoken ? "[Spoken Word]" : "[Chorus]";
        formattedLyrics = formattedLines.startsWith("[") ? formattedLines : `${defaultTag}\n${formattedLines}`;
        // Persist lyrics into symbolic lane so they never hide solely inside take.provenance.params!
        if (regionLyrics.length === 0) {
          const lyrEv = { start_tick: t0, text: formattedLyrics };
          state.symbolic.lyrics = (state.symbolic.lyrics || [])
            .filter((l) => {
              const tk = l.start_tick !== undefined ? l.start_tick : l.tick;
              return tk < t0 || tk >= t1;
            })
            .concat([lyrEv]);
          regionLyrics = [lyrEv];
        }
        // Helpful syllable-vs-note check for Finnish clarity
        const cleanWords = formattedLyrics.replace(/^\[[^\]]+\]\s*/gm, "").trim();
        const estSyllables = (cleanWords.match(/[aeiouyäöå]+/gi) || []).length;
        if (!isSpoken && regionNotes.length > 0 && estSyllables > Math.max(4, Math.round(regionNotes.length * 1.4))) {
          showToast(
            `Vinkki: ~${estSyllables} tavua vs ${regionNotes.length} nuottia — tarkempi tavu/nuotti-suhde vähentää änkytystä`,
            false
          );
        }
      }

      elSiRenderBtn.disabled = true;
      const startMs = Date.now();
      showToast(`Saving ${regionNotes.length} notes & rendering Super-Instrument [${sb}..${eb})…`);
      try {
        await saveSymbolicFull(state.selectedTrackId);
        const siStepsEl = document.getElementById("si-steps");
        const isVocalRender = Boolean(formattedLyrics);
        const params = {
          caption: captionStr,
          guidance_scale: parseFloat((elSiCfg && elSiCfg.value) || (isVocalRender ? "2.6" : "2.0")) || (isVocalRender ? 2.6 : 2.0),
          steps: parseInt((siStepsEl && siStepsEl.value) || (isVocalRender ? "32" : "24"), 10) || (isVocalRender ? 32 : 24),
        };
        const siLoraScaleEl = document.getElementById("si-lora-scale");
        if (siLoraScaleEl && siLoraScaleEl.value.trim() !== "") {
          const parsedScale = parseFloat(siLoraScaleEl.value);
          if (!Number.isNaN(parsedScale) && parsedScale > 0) {
            params.lora_scale = parsedScale;
          }
        }
        if (elSiRef && elSiRef.value) params.reference_audio = elSiRef.value;
        if (elSiLora && elSiLora.value) params.lora_path = elSiLora.value;
        if (formattedLyrics) {
          params.lyrics = formattedLyrics;
          params.vocal_language = (siLangEl && siLangEl.value) || (elAiLang && elAiLang.value) || "fi";
          params.lyric_lora_scale = 1.0;
        }
        await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/render`, {
          method: "POST",
          body: JSON.stringify({
            start_bar: sb,
            end_bar: eb,
            adapter: "super_instrument",
            seed: Math.floor(1 + Math.random() * 99999),
            params,
          }),
        });
        const dt = ((Date.now() - startMs) / 1000).toFixed(1);
        showToast(`Super-Instrument rendered in ${dt}s!`);
        await refreshProject(true);
        if (state.isPlaying) startPlayback(state.playheadSec);
      } finally {
        elSiRenderBtn.disabled = false;
      }
    });
  }

  document.getElementById("btn-save-chords").addEventListener("click", async () => {
    const tokens = elChordsInput.value.trim().split(/\s+/).filter(Boolean);
    const chords = [];
    for (const tok of tokens) {
      const [pos, sym] = tok.split(":");
      if (!pos || !sym) continue;
      if (pos.includes(".")) {
        const [b, bt] = pos.split(".");
        chords.push({ bar: parseInt(b, 10), beat: parseFloat(bt), symbol: sym });
      } else {
        chords.push({ bar: parseInt(pos, 10), beat: 1.0, symbol: sym });
      }
    }
    const filtered = chords.filter((c) => c.bar >= state.selStart && c.bar < state.selEnd);
    const res = await api("/api/chords", {
      method: "POST",
      body: JSON.stringify({ start_bar: state.selStart, end_bar: state.selEnd, chords: filtered }),
    });
    showToast(`Updated ${res.chords_set} chords in bars [${state.selStart}..${state.selEnd})`);
    await refreshProject(false);
  });

  document.getElementById("btn-save-abc").addEventListener("click", async () => {
    if (!state.selectedTrackId) return;
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/abc`, {
      method: "POST",
      body: JSON.stringify({ abc: elAbcInput.value }),
    });
    showToast(`Saved ABC score for ${state.selectedTrackId}`);
    await refreshProject(false);
  });

  document.getElementById("btn-clear-abc").addEventListener("click", async () => {
    if (!state.selectedTrackId) return;
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/abc`, {
      method: "POST",
      body: JSON.stringify({ abc: null }),
    });
    elAbcInput.value = "";
    showToast(`Cleared ABC score for ${state.selectedTrackId}`);
    await refreshProject(false);
  });

  // ── Topbar Controls ─────────────────────────────────────────────────

  document.getElementById("btn-play").addEventListener("click", () => startPlayback(state.playheadSec));
  document.getElementById("btn-pause").addEventListener("click", () => pausePlayback());
  document.getElementById("btn-stop").addEventListener("click", () => stopPlayback(true));

  elLoop.addEventListener("change", () => {
    if (state.isPlaying) startPlayback(state.playheadSec);
  });

  elSelStart.addEventListener("change", () => {
    state.selStart = parseInt(elSelStart.value, 10) || 1;
    state.selStartBeat = 1.0;
    syncSelectionInputs();
    if (state.isPlaying && elLoop.checked) startPlayback(state.playheadSec);
  });
  elSelEnd.addEventListener("change", () => {
    state.selEnd = parseInt(elSelEnd.value, 10) || state.selStart + 1;
    state.selEndBeat = 1.0;
    syncSelectionInputs();
    if (state.isPlaying && elLoop.checked) startPlayback(state.playheadSec);
  });
  if (elSnapSelect) {
    elSnapSelect.addEventListener("change", () => {
      state.snapMode = elSnapSelect.value || "bar";
      showToast(`Selection snap: ${elSnapSelect.options[elSnapSelect.selectedIndex].text}`);
    });
  }

  // ── Comp & ACE-Step Drawer Controls ─────────────────────────────────

  if (elCompTarget) {
    elCompTarget.addEventListener("change", () => {
      state.compTargetId = elCompTarget.value;
      renderProjectUI();
    });
  }

  document.getElementById("btn-new-comp").addEventListener("click", async () => {
    const name = window.prompt("New Comp Target track name:", "Comp Master 2");
    if (!name || !name.trim()) return;
    const tid = name.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_|_$/g, "") || `comp_${Date.now()}`;
    await api("/api/tracks", {
      method: "POST",
      body: JSON.stringify({ track_id: tid, name: name.trim(), role: "other", adapter: "inpainter" }),
    });
    state.compTargetId = tid;
    showToast(`Created Comp Target "${name.trim()}"`);
    await refreshProject(true);
  });

  document.getElementById("btn-comp-copy").addEventListener("click", () => {
    if (!state.selectedTrackId) {
      showToast("Select a source track first", true);
      return;
    }
    doCompFromTrack(state.selectedTrackId);
  });

  document.getElementById("btn-split-clip").addEventListener("click", async () => {
    if (!state.selectedTrackId) return;
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/split`, {
      method: "POST",
      body: JSON.stringify({ bar: state.selStart }),
    });
    showToast(`Split clip on "${state.selectedTrackId}" at bar ${state.selStart}`);
    await refreshProject(true);
  });

  function updateAudioClipboardStatus() {
    const el = document.getElementById("audio-clip-status");
    if (!el) return;
    if (!state.audioClipboard) {
      el.textContent = "";
      return;
    }
    const c = state.audioClipboard;
    el.textContent = `Clipboard: ${c.trackName} [${c.startBar}..${c.endBar})`;
  }

  function audioCopySelection() {
    if (!state.selectedTrackId) {
      showToast("Select a source track first", true);
      return;
    }
    const sb = state.selStart;
    const eb = state.selEndBeat > 1.0 ? state.selEnd + 1 : state.selEnd;
    if (eb <= sb) {
      showToast("Select at least 1 bar to copy audio", true);
      return;
    }
    const tr = state.project && state.project.tracks.find((t) => t.id === state.selectedTrackId);
    state.audioClipboard = {
      trackId: state.selectedTrackId,
      trackName: tr ? tr.name : state.selectedTrackId,
      startBar: sb,
      endBar: eb,
    };
    updateAudioClipboardStatus();
    showToast(`Copied audio: ${state.audioClipboard.trackName} [${sb}..${eb}) (${eb - sb} bars)`);
  }

  async function audioPasteAtBar(destBar) {
    if (!state.audioClipboard) {
      showToast("Audio clipboard is empty — copy a region first (📋 Copy Audio Sel / Ctrl+C)", true);
      return;
    }
    if (!state.selectedTrackId) {
      showToast("Select a target track first", true);
      return;
    }
    const c = state.audioClipboard;
    const span = c.endBar - c.startBar;
    const xfade = parseFloat(elCompXfade ? elCompXfade.value : "20") || 20.0;
    const gainDb = parseFloat(elCompGain ? elCompGain.value : "0") || 0.0;
    const pin = !!(elCompPin && elCompPin.checked);
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/copy-region`, {
      method: "POST",
      body: JSON.stringify({
        source_track_id: c.trackId,
        src_start_bar: c.startBar,
        src_end_bar: c.endBar,
        dest_bar: destBar,
        crossfade_ms: xfade,
        gain_db: gainDb,
        pin,
      }),
    });
    const destEnd = destBar + span;
    state.selStart = destBar;
    state.selStartBeat = 1.0;
    state.selEnd = destEnd;
    state.selEndBeat = 1.0;
    syncSelectionInputs();
    showToast(`Pasted ${c.trackName} [${c.startBar}..${c.endBar}) → ${state.selectedTrackId} [${destBar}..${destEnd})`);
    await refreshProject(true);
    if (state.isPlaying) startPlayback(state.playheadSec);
  }

  async function audioDuplicateNext() {
    if (!state.selectedTrackId) {
      showToast("Select a track first", true);
      return;
    }
    const sb = state.selStart;
    const eb = state.selEndBeat > 1.0 ? state.selEnd + 1 : state.selEnd;
    if (eb <= sb) {
      showToast("Select at least 1 bar to duplicate audio", true);
      return;
    }
    const span = eb - sb;
    const destBar = eb;
    const destEnd = destBar + span;
    const xfade = parseFloat(elCompXfade ? elCompXfade.value : "20") || 20.0;
    const gainDb = parseFloat(elCompGain ? elCompGain.value : "0") || 0.0;
    const pin = !!(elCompPin && elCompPin.checked);
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/copy-region`, {
      method: "POST",
      body: JSON.stringify({
        source_track_id: state.selectedTrackId,
        src_start_bar: sb,
        src_end_bar: eb,
        dest_bar: destBar,
        crossfade_ms: xfade,
        gain_db: gainDb,
        pin,
      }),
    });
    state.selStart = destBar;
    state.selStartBeat = 1.0;
    state.selEnd = destEnd;
    state.selEndBeat = 1.0;
    syncSelectionInputs();
    showToast(`Duplicated audio [${sb}..${eb}) → [${destBar}..${destEnd}) on "${state.selectedTrackId}"`);
    await refreshProject(true);
    if (state.isPlaying) startPlayback(state.playheadSec);
  }

  const btnAudioCopy = document.getElementById("btn-audio-copy");
  const btnAudioPaste = document.getElementById("btn-audio-paste");
  const btnAudioDup = document.getElementById("btn-audio-dup");
  if (btnAudioCopy) btnAudioCopy.addEventListener("click", () => audioCopySelection());
  if (btnAudioPaste) btnAudioPaste.addEventListener("click", () => audioPasteAtBar(state.selStart));
  if (btnAudioDup) btnAudioDup.addEventListener("click", () => audioDuplicateNext());

  function updateAiModeVisibility() {
    const mode = elAiMode.value;
    elAiStrengthWrap.classList.toggle("hidden", mode !== "cover");
    elAiStemWrap.classList.toggle("hidden", mode !== "lego");
    if (mode === "lego" && elAiModel.value === "acestep-v15-turbo") {
      elAiModel.value = "acestep-v15-xl-base";
    } else if ((mode === "repaint" || mode === "cover") && elAiModel.value === "acestep-v15-base") {
      elAiModel.value = "acestep-v15-turbo";
    }
  }
  if (elAiMode) {
    elAiMode.addEventListener("change", updateAiModeVisibility);
    updateAiModeVisibility();
  }

  document.getElementById("btn-ai-rand-seed").addEventListener("click", () => {
    elAiSeed.value = String(Math.floor(1 + Math.random() * 99999));
  });

  elAiRunBtn.addEventListener("click", async () => {
    if (!state.selectedTrackId) {
      showToast("Select a track first", true);
      return;
    }
    const mode = elAiMode.value;
    const model = elAiModel.value;
    const lang = elAiLang.value;
    const seed = parseInt(elAiSeed.value, 10) || 777;
    const prompt = elAiPrompt.value.trim();
    const lyrics = elAiLyrics.value.trim();
    const sb = state.selStart;
    const eb = state.selEndBeat > 1.0 ? state.selEnd + 1 : state.selEnd;

    const params = {
      backend: "auto",
      task_type: mode,
      config_path: model,
      vocal_language: lang,
      instrumental: lang === "unknown" || !lyrics,
    };
    if (mode === "cover") {
      params.audio_cover_strength = parseFloat(elAiStrength.value) || 0.45;
    }
    if (mode === "lego") {
      params.track_name = elAiStem.value || "vocals";
    }

    const t0 = Date.now();
    elAiRunBtn.disabled = true;
    const timer = setInterval(() => {
      const s = Math.floor((Date.now() - t0) / 1000);
      elAiStatus.textContent = `Running ACE-Step ${mode} (${model})… ${s}s`;
    }, 500);
    elAiStatus.textContent = `Running ACE-Step ${mode} (${model})… 0s`;

    try {
      const res = await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/ai-layer`, {
        method: "POST",
        body: JSON.stringify({
          start_bar: sb,
          end_bar: eb,
          prompt,
          lyrics,
          seed,
          crossfade_ms: parseFloat(elCompXfade.value) || 25.0,
          params,
        }),
      });
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      elAiStatus.textContent = `Done in ${elapsed}s (seed ${seed})`;
      showToast(`ACE-Step ${mode} complete -> track "${res.track_id}" (${elapsed}s)`);
      elAiSeed.value = String(seed + 1);
      await refreshProject(true);
      if (state.isPlaying) startPlayback(state.playheadSec);
    } catch (err) {
      elAiStatus.textContent = `Failed: ${err.message}`;
    } finally {
      clearInterval(timer);
      elAiRunBtn.disabled = false;
    }
  });

  document.getElementById("btn-undo").addEventListener("click", async () => {
    const res = await api("/api/undo", { method: "POST", body: JSON.stringify({ steps: 1 }) });
    showToast(`Undid to rev ${res.revision}`);
    await refreshProject(true);
  });

  document.getElementById("btn-redo").addEventListener("click", async () => {
    const res = await api("/api/redo", { method: "POST", body: JSON.stringify({ steps: 1 }) });
    showToast(`Redid to rev ${res.revision}`);
    await refreshProject(true);
  });

  const elProjBarsInput = document.getElementById("proj-bars");
  const btnSetBars = document.getElementById("btn-set-bars");
  async function applyProjectBars() {
    if (!state.project || !elProjBarsInput) return;
    const targetBars = Math.max(4, Math.min(256, parseInt(elProjBarsInput.value, 10) || 16));
    const targetEnd = targetBars + 1;
    const curSecs = (state.project.sections || []).map((s) => ({
      name: s.name,
      start_bar: s.start_bar,
      end_bar: s.end_bar,
    }));
    let nextSecs;
    if (curSecs.length === 0) {
      nextSecs = [{ name: "Main", start_bar: 1, end_bar: targetEnd }];
    } else if (curSecs.length === 1 && curSecs[0].start_bar === 1) {
      nextSecs = [{ name: curSecs[0].name, start_bar: 1, end_bar: targetEnd }];
    } else {
      const lastEnd = Math.max(...curSecs.map((s) => s.end_bar));
      if (targetEnd > lastEnd) {
        nextSecs = curSecs.concat([{ name: "Part", start_bar: lastEnd, end_bar: targetEnd }]);
      } else {
        nextSecs = curSecs
          .filter((s) => s.start_bar < targetEnd)
          .map((s) => ({ ...s, end_bar: Math.min(s.end_bar, targetEnd) }));
        if (nextSecs.length === 0) {
          nextSecs = [{ name: "Main", start_bar: 1, end_bar: targetEnd }];
        }
      }
    }
    await api("/api/sections", {
      method: "POST",
      body: JSON.stringify({ sections: nextSecs }),
    });
    showToast(`Timeline set to ${targetBars} bars`);
    await refreshProject(false);
    drawPianoRoll();
  }
  if (btnSetBars) btnSetBars.addEventListener("click", () => applyProjectBars());
  if (elProjBarsInput) {
    elProjBarsInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        applyProjectBars();
      }
    });
  }

  document.getElementById("btn-add-track").addEventListener("click", async () => {
    const id = window.prompt("New track ID (e.g. synth, lead_vocal, bass):", "synth");
    if (!id || !id.trim()) return;
    const role = window.prompt("Role (lead_vocal, guitar, bass, drums, keys, synth, strings, brass, other):", "synth") || "other";
    await api("/api/tracks", {
      method: "POST",
      body: JSON.stringify({ track_id: id.trim(), name: id.trim(), role: role.trim(), adapter: "builtin_synth" }),
    });
    showToast(`Added track ${id.trim()}`);
    await refreshProject(true);
  });

  document.getElementById("btn-bounce").addEventListener("click", async () => {
    showToast("Bouncing stereo mix…");
    const rep = await api("/api/bounce", { method: "POST", body: JSON.stringify({ export_stems: false }) });
    if (rep.download_url) {
      elBounceDownload.href = rep.download_url;
      elBounceDownload.download = rep.filename || "mix.wav";
      elBounceDownload.textContent = `⬇ ${rep.filename || "Mix"}`;
      elBounceDownload.classList.remove("hidden");
    }
    showToast(`Bounced ${rep.metrics.duration_sec}s mix (peak ${rep.metrics.peak_dbfs} dBFS)`);
  });

  // Zoom & Drag-Drop Audio Ingest
  elZoomSlider.addEventListener("input", () => {
    state.zoom = parseFloat(elZoomSlider.value) || 1.0;
    applyZoomLayout();
  });
  elDropzone.addEventListener("wheel", (ev) => {
    if (!ev.ctrlKey) return;
    ev.preventDefault();
    const next = Math.max(1, Math.min(4, state.zoom + (ev.deltaY < 0 ? 0.25 : -0.25)));
    state.zoom = Math.round(next * 4) / 4;
    elZoomSlider.value = String(state.zoom);
    applyZoomLayout();
  }, { passive: false });

  document.getElementById("btn-ingest").addEventListener("click", () => elFileIngest.click());
  elFileIngest.addEventListener("change", () => {
    if (elFileIngest.files && elFileIngest.files[0]) {
      uploadIngestFile(elFileIngest.files[0]);
      elFileIngest.value = "";
    }
  });

  let dragDepth = 0;
  elDropzone.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    dragDepth += 1;
    elDropOverlay.classList.remove("hidden");
  });
  elDropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });
  elDropzone.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) elDropOverlay.classList.add("hidden");
  });
  elDropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dragDepth = 0;
    elDropOverlay.classList.add("hidden");
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) uploadIngestFile(file);
  });

  // Drawer tabs
  for (const tabBtn of document.querySelectorAll(".tab")) {
    tabBtn.addEventListener("click", () => {
      openDrawerTab(tabBtn.dataset.tab);
      if (tabBtn.dataset.tab === "provenance" && state.project && state.selectedTrackId) {
        const tr = state.project.tracks.find((t) => t.id === state.selectedTrackId);
        renderProvenancePanel(tr);
      }
    });
  }
  const btnProvProject = document.getElementById("btn-prov-project");
  if (btnProvProject) {
    btnProvProject.addEventListener("click", async () => {
      const elProv = document.getElementById("provenance-body");
      if (!elProv) return;
      const full = await api("/api/provenance");
      elProv.textContent = JSON.stringify(full, null, 2);
    });
  }
  const btnProvRefresh = document.getElementById("btn-prov-refresh");
  if (btnProvRefresh) {
    btnProvRefresh.addEventListener("click", async () => {
      const elProv = document.getElementById("provenance-body");
      if (!elProv || !state.selectedTrackId) return;
      const trProv = await api(`/api/provenance?track_id=${encodeURIComponent(state.selectedTrackId)}`);
      elProv.textContent = JSON.stringify(trProv, null, 2);
    });
  }

  // Keyboard shortcuts: Space (play/pause), Ctrl+Z (undo), Ctrl+Y / Ctrl+Shift+Z (redo)
  window.addEventListener("keydown", async (ev) => {
    if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
    if (ev.code === "Space") {
      ev.preventDefault();
      if (state.isPlaying) pausePlayback();
      else startPlayback(state.playheadSec);
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "c") {
      const prTab = document.getElementById("tab-piano-roll");
      if (prTab && prTab.classList.contains("active")) {
        ev.preventDefault();
        prCopySelectedNotes();
      } else if (!window.getSelection || !window.getSelection().toString()) {
        ev.preventDefault();
        audioCopySelection();
      }
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "v") {
      const prTab = document.getElementById("tab-piano-roll");
      if (prTab && prTab.classList.contains("active")) {
        ev.preventDefault();
        prPasteAtBar(state.selStart);
      } else if (state.audioClipboard) {
        ev.preventDefault();
        await audioPasteAtBar(state.selStart);
      }
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "d") {
      const prTab = document.getElementById("tab-piano-roll");
      if (prTab && prTab.classList.contains("active")) {
        ev.preventDefault();
        prDuplicateSelection();
      } else {
        ev.preventDefault();
        await audioDuplicateNext();
      }
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z" && !ev.shiftKey) {
      ev.preventDefault();
      if (state.project && state.project.can_undo) {
        const res = await api("/api/undo", { method: "POST", body: JSON.stringify({ steps: 1 }) });
        showToast(`Undid to rev ${res.revision}`);
        await refreshProject(true);
      }
    } else if ((ev.ctrlKey || ev.metaKey) && (ev.key.toLowerCase() === "y" || (ev.key.toLowerCase() === "z" && ev.shiftKey))) {
      ev.preventDefault();
      if (state.project && state.project.can_redo) {
        const res = await api("/api/redo", { method: "POST", body: JSON.stringify({ steps: 1 }) });
        showToast(`Redid to rev ${res.revision}`);
        await refreshProject(true);
      }
    }
  });

  window.addEventListener("resize", () => {
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  });

  // ── Live SSE Sync (external CLI / MCP edits auto-refresh UI) ────────

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.onopen = () => elSyncDot.classList.add("live");
    es.addEventListener("revision", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (state.project && data.revision !== state.project.revision) {
          refreshProject(true);
        }
      } catch (_) {}
    });
    es.onerror = () => elSyncDot.classList.remove("live");
  }

  refreshProject(true).then(() => {
    loadLorasAndRefs();
    connectSSE();
  });
})();
