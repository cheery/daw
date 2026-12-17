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
    selStart: 1,
    selEnd: 5,
    dragAnchorBar: null,
    // Piano roll state for selected track
    symbolic: { notes: [], lyrics: [], abc: "" },
    prMinPitch: 36, // C2
    prMaxPitch: 84, // C6
    // WebAudio playback engine
    audioCtx: null,
    buffers: new Map(), // trackId -> { key, buffer }
    activeNodes: new Map(), // trackId -> { source, gain, panner }
    isPlaying: false,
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
  const elClockBB = document.getElementById("clock-barbeat");
  const elClockSec = document.getElementById("clock-sec");
  const elSelStart = document.getElementById("sel-start");
  const elSelEnd = document.getElementById("sel-end");
  const elLoop = document.getElementById("chk-loop");
  const elActiveLabel = document.getElementById("active-track-label");
  const elPRCanvas = document.getElementById("piano-roll-canvas");
  const elPRDur = document.getElementById("pr-dur");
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

  function barToSec(bar) {
    return (bar - 1) * barDurationSec();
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
    const ctx = ensureAudioCtx();
    if (ctx.state === "suspended") await ctx.resume();
    stopAudioNodes();

    const loaded = await Promise.all(
      state.project.tracks.map(async (t) => [t, await loadTrackBuffer(t)])
    );

    const loopOn = elLoop.checked;
    const loopStart = barToSec(state.selStart);
    const loopEnd = Math.max(loopStart + 0.2, barToSec(state.selEnd));
    const totalDur = state.project.duration_sec || totalBarsCount() * barDurationSec();
    let offset = Math.max(0, Math.min(fromSec, Math.max(0, totalDur - 0.05)));
    if (loopOn && (offset < loopStart || offset >= loopEnd)) offset = loopStart;

    const now = ctx.currentTime + 0.04;
    for (const [track, buffer] of loaded) {
      if (!buffer) continue;
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      if (loopOn) {
        src.loop = true;
        src.loopStart = loopStart;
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
    state.playStartedAtCtx = now;
    state.playStartOffsetSec = offset;

    const tick = () => {
      if (!state.isPlaying) return;
      const elapsed = Math.max(0, ctx.currentTime - state.playStartedAtCtx);
      let cur = state.playStartOffsetSec + elapsed;
      if (elLoop.checked) {
        const ls = barToSec(state.selStart);
        const le = Math.max(ls + 0.2, barToSec(state.selEnd));
        if (cur >= le) cur = ls + ((cur - ls) % (le - ls));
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
    if (!state.isPlaying) return;
    state.isPlaying = false;
    stopAudioNodes();
  }

  function stopPlayback(resetToStart = true) {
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
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.value = 440 * Math.pow(2, (midi - 69) / 12);
      g.gain.setValueAtTime(0.12, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22);
      osc.connect(g).connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.24);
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
    const sx = (state.selStart - 1) * barW;
    const sw = (state.selEnd - state.selStart) * barW;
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
    const sx = (state.selStart - 1) * barW;
    const sw = (state.selEnd - state.selStart) * barW;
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

  function drawPianoRoll() {
    if (!state.project) return;
    const { w, h, dpr } = resizeCanvasToDisplay(elPRCanvas);
    const ctx = elPRCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const keyW = 40 * dpr;
    const gridW = Math.max(10, w - keyW);
    const rows = state.prMaxPitch - state.prMinPitch + 1;
    const rowH = h / rows;
    const nBars = totalBarsCount();
    const barW = gridW / nBars;

    // Horizontal pitch rows + piano key strip
    for (let p = state.prMinPitch; p <= state.prMaxPitch; p++) {
      const y = (state.prMaxPitch - p) * rowH;
      const isBlack = BLACK_KEYS.has(p % 12);
      ctx.fillStyle = isBlack ? "#0d1119" : "#121824";
      ctx.fillRect(keyW, y, gridW, rowH);

      ctx.fillStyle = isBlack ? "#1e293b" : "#cbd5e1";
      ctx.fillRect(0, y, keyW - 1, Math.max(1, rowH - 0.5));
      if (p % 12 === 0) {
        ctx.fillStyle = "#0f172a";
        ctx.font = `700 ${Math.max(8, Math.min(11, rowH * 0.85)) * (1)}px ui-monospace, monospace`;
        ctx.fillText(`C${Math.floor(p / 12) - 1}`, 4 * dpr, y + rowH - 1);
      }
    }

    // Selection shading
    const sx = keyW + (state.selStart - 1) * barW;
    const sw = (state.selEnd - state.selStart) * barW;
    ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
    ctx.fillRect(sx, 0, sw, h);

    // Vertical bar/beat lines
    for (let b = 0; b < nBars; b++) {
      const bx = keyW + b * barW;
      ctx.strokeStyle = "#293548";
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(bx, 0);
      ctx.lineTo(bx, h);
      ctx.stroke();

      ctx.strokeStyle = "#182131";
      ctx.lineWidth = 0.7 * dpr;
      for (let beat = 1; beat < 4; beat++) {
        const x = bx + (beat / 4) * barW;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
    }

    // Draw notes
    const track = state.project.tracks.find((t) => t.id === state.selectedTrackId);
    const color = (track && ROLE_COLORS[track.role]) || "#38bdf8";
    const ppq = state.project.ppq || 960;
    const ticksPerBar = ppq * 4;
    for (const n of state.symbolic.notes || []) {
      if (n.pitch < state.prMinPitch || n.pitch > state.prMaxPitch) continue;
      const x = keyW + (n.start_tick / ticksPerBar) * barW;
      const nw = Math.max(4 * dpr, (n.duration_ticks / ticksPerBar) * barW);
      const y = (state.prMaxPitch - n.pitch) * rowH;
      ctx.fillStyle = color;
      ctx.fillRect(x + 1, y + 1, nw - 2, Math.max(2, rowH - 2));
      ctx.strokeStyle = "#0b0e14";
      ctx.lineWidth = 1 * dpr;
      ctx.strokeRect(x + 1, y + 1, nw - 2, Math.max(2, rowH - 2));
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

  function syncSelectionInputs() {
    const maxEnd = totalBarsCount() + 1;
    state.selStart = Math.max(1, Math.min(state.selStart, maxEnd - 1));
    state.selEnd = Math.max(state.selStart + 1, Math.min(state.selEnd, maxEnd));
    elSelStart.value = String(state.selStart);
    elSelEnd.value = String(state.selEnd);
    drawRuler();
    drawAllTrackCanvases();
    drawPianoRoll();
  }

  async function selectTrack(trackId) {
    state.selectedTrackId = trackId;
    const track = state.project.tracks.find((t) => t.id === trackId);
    elActiveLabel.textContent = track ? `Track: ${track.name} (${track.role}, ${track.renderer})` : "No track selected";
    for (const row of document.querySelectorAll(".track-row")) {
      row.classList.toggle("selected", row.dataset.track === trackId);
    }
    if (!track) return;
    try {
      const sym = await api(`/api/tracks/${encodeURIComponent(trackId)}/symbolic`);
      state.symbolic = sym;
      elAbcInput.value = sym.abc || "";
      drawPianoRoll();
    } catch (_) {}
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

    if (!state.selectedTrackId || !p.tracks.some((t) => t.id === state.selectedTrackId)) {
      state.selectedTrackId = p.tracks.length ? p.tracks[0].id : null;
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
            <button class="btn btn-xs" data-act="render" title="Render selected bars">Render</button>
            <button class="btn btn-xs" data-act="inpaint" title="Inpaint selected bars (DSP)">Inpaint</button>
          </div>
        </div>
        <div class="track-lane-wrap">
          <canvas class="track-canvas" data-track="${track.id}" height="86"></canvas>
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

      header.querySelector('[data-act="render"]').addEventListener("click", async () => {
        showToast(`Rendering ${track.name} [${state.selStart}..${state.selEnd})…`);
        await api(`/api/tracks/${encodeURIComponent(track.id)}/render`, {
          method: "POST",
          body: JSON.stringify({ start_bar: state.selStart, end_bar: state.selEnd }),
        });
        showToast(`Rendered ${track.name} [${state.selStart}..${state.selEnd})`);
        await refreshProject(true);
      });

      header.querySelector('[data-act="inpaint"]').addEventListener("click", async () => {
        showToast(`Inpainting ${track.name} [${state.selStart}..${state.selEnd})…`);
        await api(`/api/tracks/${encodeURIComponent(track.id)}/inpaint`, {
          method: "POST",
          body: JSON.stringify({
            start_bar: state.selStart,
            end_bar: state.selEnd,
            params: { backend: "dsp" },
            lock_timbre: track.identity && track.identity.type === "audio_anchor",
            timbre_params: { backend: "dsp" },
          }),
        });
        showToast(`Inpainted ${track.name} [${state.selStart}..${state.selEnd})`);
        await refreshProject(true);
      });

      // Timeline drag selection
      const canvas = row.querySelector("canvas.track-canvas");
      const xToBar = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const frac = Math.max(0, Math.min(0.9999, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        return Math.floor(frac * totalBarsCount()) + 1;
      };
      canvas.addEventListener("mousedown", (ev) => {
        selectTrack(track.id);
        const bar = xToBar(ev);
        state.dragAnchorBar = bar;
        state.selStart = bar;
        state.selEnd = bar + 1;
        syncSelectionInputs();
      });
      canvas.addEventListener("mousemove", (ev) => {
        if (state.dragAnchorBar === null) return;
        const bar = xToBar(ev);
        state.selStart = Math.min(state.dragAnchorBar, bar);
        state.selEnd = Math.max(state.dragAnchorBar, bar) + 1;
        syncSelectionInputs();
      });

      elTracks.appendChild(row);
    }

    syncSelectionInputs();
    if (state.selectedTrackId) selectTrack(state.selectedTrackId);
  }

  window.addEventListener("mouseup", () => {
    state.dragAnchorBar = null;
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

  // ── Piano Roll Click-to-Add / Delete ────────────────────────────────

  elPRCanvas.addEventListener("click", (ev) => {
    if (!state.project || !state.selectedTrackId) return;
    const rect = elPRCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const keyW = 40;
    if (x < keyW) return;
    const gridW = Math.max(10, rect.width - keyW);
    const nBars = totalBarsCount();
    const ppq = state.project.ppq || 960;
    const ticksPerBar = ppq * 4;
    const stepTicks = ppq / 4; // 1/16th grid

    const rawTick = ((x - keyW) / gridW) * nBars * ticksPerBar;
    const snappedTick = Math.max(0, Math.floor(rawTick / stepTicks) * stepTicks);

    const rows = state.prMaxPitch - state.prMinPitch + 1;
    const pitch = state.prMaxPitch - Math.floor((y / Math.max(1, rect.height)) * rows);
    if (pitch < state.prMinPitch || pitch > state.prMaxPitch) return;

    const existingIdx = (state.symbolic.notes || []).findIndex(
      (n) => n.pitch === pitch && snappedTick >= n.start_tick && snappedTick < n.start_tick + n.duration_ticks
    );
    if (existingIdx >= 0) {
      state.symbolic.notes.splice(existingIdx, 1);
    } else {
      const durBeats = parseFloat(elPRDur.value) || 1.0;
      const durTicks = Math.max(stepTicks, Math.round(durBeats * ppq));
      state.symbolic.notes.push({
        id: `pr-${Date.now()}-${Math.floor(Math.random() * 1000)}`,
        start_tick: snappedTick,
        duration_ticks: durTicks,
        pitch,
        velocity: 96,
      });
      previewPitch(pitch);
    }
    drawPianoRoll();
  });

  document.getElementById("btn-save-notes").addEventListener("click", async () => {
    if (!state.selectedTrackId) return;
    const ppq = state.project.ppq || 960;
    const t0 = (state.selStart - 1) * ppq * 4;
    const t1 = (state.selEnd - 1) * ppq * 4;
    const regionNotes = (state.symbolic.notes || []).filter((n) => n.start_tick >= t0 && n.start_tick < t1);
    await api(`/api/tracks/${encodeURIComponent(state.selectedTrackId)}/symbolic`, {
      method: "POST",
      body: JSON.stringify({
        start_bar: state.selStart,
        end_bar: state.selEnd,
        notes: regionNotes,
      }),
    });
    showToast(`Saved ${regionNotes.length} notes in bars [${state.selStart}..${state.selEnd})`);
    await refreshProject(false);
  });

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

  elSelStart.addEventListener("change", () => {
    state.selStart = parseInt(elSelStart.value, 10) || 1;
    syncSelectionInputs();
  });
  elSelEnd.addEventListener("change", () => {
    state.selEnd = parseInt(elSelEnd.value, 10) || state.selStart + 1;
    syncSelectionInputs();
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
    showToast(`Bounced ${rep.metrics.duration_sec}s mix (peak ${rep.metrics.peak_dbfs} dBFS) -> ${rep.output}`);
  });

  // Drawer tabs
  for (const tabBtn of document.querySelectorAll(".tab")) {
    tabBtn.addEventListener("click", () => {
      for (const b of document.querySelectorAll(".tab")) b.classList.remove("active");
      for (const p of document.querySelectorAll(".tab-panel")) p.classList.remove("active");
      tabBtn.classList.add("active");
      document.getElementById(`tab-${tabBtn.dataset.tab}`).classList.add("active");
      if (tabBtn.dataset.tab === "piano-roll") drawPianoRoll();
    });
  }

  // Spacebar toggles play/pause (when not typing in inputs)
  window.addEventListener("keydown", (ev) => {
    if (ev.code === "Space" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      ev.preventDefault();
      if (state.isPlaying) pausePlayback();
      else startPlayback(state.playheadSec);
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

  refreshProject(true).then(connectSSE);
})();
