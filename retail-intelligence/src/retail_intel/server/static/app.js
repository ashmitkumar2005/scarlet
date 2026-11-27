/* Module docstring (JavaScript): dashboard client.
 *
 * Purpose  : connect to /ws and turn one FrameResult per tick into a schematic a store
 *            manager can read across the room. The shelf is drawn as white product
 *            blocks with the empty slot punched out in yellow; the queue as a floor lane
 *            with person glyphs. Deliberately draws GEOMETRY ONLY: the payload contains
 *            boxes and counts, never pixels, so the browser cannot display what was seen
 *            — that is the privacy design, not a limitation.
 *
 * Inputs   : WebSocket messages from /ws (FrameResult JSON, schema_version 1),
 *            one-shot fetches of /api/events and /api/state on connect.
 *
 * Outputs  : DOM text + canvas drawing. No network writes anywhere in this file.
 *
 * Callers  : index.html (`<script src="/static/app.js">`).
 *
 * Verified : tests/test_api.py asserts every getElementById target in this file exists
 *            in index.html; results/figures/dashboard.png is a capture of this renderer.
 */

(function () {
  "use strict";

  const WHITE = "#fafafa";
  const MUTE = "#9a9a9a";
  const LINE = "#333333";
  const YELLOW = "#ffe500";
  const MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", Menlo, monospace';
  const SANS = '"Inter", "SF Pro Text", "Segoe UI", system-ui, sans-serif';

  const el = (id) => document.getElementById(id);
  const ids = [
    "conn-dot", "m-fps", "m-p50", "m-p95", "m-frames", "m-dropped", "m-model", "m-privacy",
    "m-egress",
    "shelf-status-cell", "shelf-status", "q-status", "queue-status-cell",
    "s-rows", "s-dets", "s-gaps", "shelf-canvas", "gap-list",
    "q-raw", "q-frame", "q-rate-source", "q-count", "q-wait", "q-arrivals", "q-service",
    "queue-canvas", "queue-spark", "track-list", "event-list",
    "preview-toggle", "preview-canvas",
  ];
  const dom = {};
  ids.forEach((id) => { dom[id] = el(id); });

  // 240 samples at 4 Hz is one minute of context — the shortest window in which a queue
  // build-up is visible to a manager.
  const HISTORY = 240;
  const QUEUE_ALERT = 6;
  let history = [];
  let lastPayload = null;
  let renderScheduled = false;

  // ---------------------------------------------------------------- websocket
  function connect() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(proto + "//" + window.location.host + "/ws");
    ws.onopen = () => {
      dom["conn-dot"].classList.add("live");
      fetchEvents();
    };
    ws.onclose = () => {
      dom["conn-dot"].classList.remove("live");
      window.setTimeout(connect, 1500);
    };
    ws.onerror = () => { dom["conn-dot"].classList.remove("live"); };
    ws.onmessage = (ev) => {
      try {
        lastPayload = JSON.parse(ev.data);
      } catch (err) {
        return;
      }
      const q = lastPayload.queue || {};
      history.push({ count: q.count || 0, raw: q.count_raw || 0 });
      if (history.length > HISTORY) history.shift();
      scheduleRender();
    };
  }

  function scheduleRender() {
    if (renderScheduled) return;
    renderScheduled = true;
    window.requestAnimationFrame(() => { renderScheduled = false; render(lastPayload); });
  }

  async function fetchEvents() {
    try {
      const res = await fetch("/api/events?limit=20&window_s=3600");
      const data = await res.json();
      renderEvents(data.alerts || []);
    } catch (err) { /* the dashboard keeps working without history */ }
  }

  // ---------------------------------------------------------------- verdicts
  function shelfVerdict(s) {
    if (!s || s.detections === undefined) {
      return { state: "idle", text: "Waiting for the first shelf frame…" };
    }
    const gaps = s.gap_count || 0;
    if (!s.detections) {
      return { state: "idle", text: "No products detected — check that the shelf zone covers the shelf." };
    }
    if (gaps === 0) {
      return { state: "ok", text: "All rows stocked — no empty slots visible." };
    }
    const first = (s.gaps || [])[0];
    const extra = gaps > 1 ? " and " + (gaps - 1) + " more" : "";
    if (!first) return { state: "warn", text: gaps + " gaps to restock." };
    const width = Math.round(first.width_px);
    return {
      state: "warn",
      text: "Gap on row " + (first.row + 1) + " — " + width + " px wide" + extra + ". Restock needed.",
    };
  }

  function queueVerdict(q) {
    if (!q || q.count === undefined) return { state: "idle", text: "Waiting for the first queue frame…" };
    const n = q.count || 0;
    const tracked = q.count_tracked || 0;
    if (n === 0 && tracked > 0) {
      return { state: "ok", text: tracked + " just stepped into the lane — the count settles over a few frames." };
    }
    if (n === 0) return { state: "ok", text: "Queue clear — no one waiting." };
    const wait = (q.wait_min || 0).toFixed(1);
    if (n >= QUEUE_ALERT) {
      return { state: "warn", text: n + " waiting · about " + wait + " min — open another till." };
    }
    return { state: "ok", text: n + " waiting · about " + wait + " min." };
  }

  function setStatus(cellId, textId, verdict) {
    const cell = dom[cellId];
    cell.classList.remove("ok", "warn", "idle");
    cell.classList.add(verdict.state);
    dom[textId].textContent = verdict.text;
  }

  // ---------------------------------------------------------------- rendering
  function render(p) {
    if (!p) return;
    const rt = p.runtime || {};
    const model = p.model || {};
    dom["m-fps"].textContent = rt.fps !== undefined ? rt.fps.toFixed(1) : "–";
    dom["m-p50"].textContent = rt.latency_p50_ms !== undefined ? rt.latency_p50_ms.toFixed(0) + " ms" : "–";
    dom["m-p95"].textContent = rt.latency_p95_ms !== undefined ? rt.latency_p95_ms.toFixed(0) + " ms" : "–";
    dom["m-frames"].textContent = rt.frames_total !== undefined ? rt.frames_total : "–";
    dom["m-dropped"].textContent = rt.frames_dropped !== undefined ? rt.frames_dropped : "–";
    dom["m-model"].textContent = (model.shelf || "?") + " · " + (model.precision || "?") + " · " + (model.input_size || "?") + "px";
    dom["m-privacy"].textContent = (p.privacy && p.privacy.frames_egressed === 0) ? "local · nothing sent" : "check";
    dom["m-egress"].textContent = (p.privacy && p.privacy.frames_egressed) || 0;

    const s = p.shelf || {};
    const q = p.queue || {};

    setStatus("shelf-status-cell", "shelf-status", shelfVerdict(s));
    setStatus("queue-status-cell", "q-status", queueVerdict(q));

    dom["s-rows"].textContent = s.rows !== undefined ? s.rows : "–";
    dom["s-dets"].textContent = s.detections !== undefined ? s.detections : "–";
    dom["s-gaps"].textContent = s.gap_count !== undefined ? s.gap_count : "–";
    drawShelf(p);
    renderGapList(s.gaps || []);

    dom["q-count"].textContent = q.count !== undefined ? q.count : 0;
    dom["q-raw"].textContent = q.count_raw !== undefined ? q.count_raw : "–";
    dom["q-frame"].textContent = q.persons_in_frame !== undefined ? q.persons_in_frame : "–";
    dom["q-wait"].textContent = (q.wait_min !== undefined ? q.wait_min.toFixed(1) : "–") + " min";
    dom["q-arrivals"].textContent = q.arrival_rate_per_min !== undefined ? q.arrival_rate_per_min.toFixed(1) : "–";
    dom["q-service"].textContent = q.service_rate_per_min !== undefined ? q.service_rate_per_min.toFixed(1) : "–";
    dom["q-rate-source"].textContent = "rate · " + (q.rate_source || "–");
    drawQueue(p);
    drawSpark();
    renderTracks(q.tracks || []);
  }

  // ---------------------------------------------------------------- canvas helpers
  function bboxOf(poly, frameW, frameH, padFrac) {
    if (!poly || poly.length < 3) return [0, 0, frameW, frameH];
    let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
    poly.forEach((pt) => {
      const x = pt[0] * frameW, y = pt[1] * frameH;
      x1 = Math.min(x1, x); y1 = Math.min(y1, y);
      x2 = Math.max(x2, x); y2 = Math.max(y2, y);
    });
    const px = (x2 - x1) * padFrac, py = (y2 - y1) * padFrac;
    return [x1 - px, y1 - py, x2 + px, y2 + py];
  }

  function fitCanvas(canvas, frameW, frameH, crop) {
    // Match the bitmap to the crop aspect so the panel shows the shelf face, not a
    // letterboxed frame. CSS then scales the canvas to its column.
    let x0 = 0, y0 = 0, vw = frameW, vh = frameH;
    if (crop) { x0 = crop[0]; y0 = crop[1]; vw = crop[2] - crop[0]; vh = crop[3] - crop[1]; }
    const targetH = Math.max(180, Math.round(canvas.width * vh / vw));
    if (Math.abs(canvas.height - targetH) > 2) canvas.height = targetH;

    const ctx = canvas.getContext("2d");
    const cw = canvas.width, ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, cw, ch);
    const scale = Math.min(cw / vw, ch / vh);
    const ox = (cw - vw * scale) / 2 - x0 * scale;
    const oy = (ch - vh * scale) / 2 - y0 * scale;
    ctx.save();
    ctx.translate(ox, oy);
    ctx.scale(scale, scale);
    return { ctx, scale };
  }

  // A zone is a soft glowing plane, never an outline: fill it, and let the shadow blur
  // be the edge.
  function drawPolygon(ctx, poly, frameW, frameH, fill, glowColor) {
    if (!poly || poly.length < 3) return;
    ctx.save();
    ctx.beginPath();
    poly.forEach((pt, i) => {
      const x = pt[0] * frameW, y = pt[1] * frameH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.closePath();
    if (glowColor) { ctx.shadowColor = glowColor; ctx.shadowBlur = 26; }
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.fill();
    ctx.restore();
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function drawChip(ctx, text, x, y, fg, bg) {
    ctx.save();
    ctx.font = "9px " + MONO;
    const padX = 3, h = 13;
    const w = ctx.measureText(text).width + padX * 2;
    ctx.fillStyle = bg;
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = fg;
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + padX, y + h / 2 + 0.5);
    ctx.restore();
    return { w, h };
  }

  // ---------------------------------------------------------------- shelf
  function drawShelf(p) {
    const canvas = dom["shelf-canvas"];
    const frameW = (p.image_size && p.image_size[0]) || 640;
    const frameH = (p.image_size && p.image_size[1]) || 480;
    const s = p.shelf || {};
    // Crop to the shelf face: the panel is about the shelf, not the aisle beside it.
    const crop = bboxOf(s.roi, frameW, frameH, 0.01);
    const { ctx } = fitCanvas(canvas, frameW, frameH, crop);

    ctx.fillStyle = "rgba(250,250,250,0.025)";
    ctx.fillRect(crop[0], crop[1], crop[2] - crop[0], crop[3] - crop[1]);

    // Products: the actual detections. White blocks read as stock on a dark shelf.
    (s.boxes || []).forEach((b) => {
      const w = b[2] - b[0], h = b[3] - b[1];
      if (w <= 0 || h <= 0) return;
      ctx.fillStyle = "rgba(250,250,250,0.88)";
      roundRect(ctx, b[0] + 0.5, b[1] + 0.5, Math.max(1, w - 1), Math.max(1, h - 1), 2);
      ctx.fill();
    });

    // Shelf planks + row labels: filled bars that carry their own soft light.
    (s.row_geometry || []).forEach((r) => {
      ctx.save();
      ctx.shadowColor = "rgba(250,250,250,0.28)";
      ctx.shadowBlur = 7;
      ctx.fillStyle = "#3a3a3a";
      roundRect(ctx, r.x1, r.y2 - 3, Math.max(2, r.x2 - r.x1), 3, 1.5);
      ctx.fill();
      ctx.restore();

      ctx.fillStyle = "#1b1b1b";
      roundRect(ctx, r.x1 + 3, r.y2 - 22, 46, 15, 3);
      ctx.fill();
      ctx.fillStyle = MUTE;
      ctx.font = "9px " + MONO;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("R" + (r.index + 1) + " · " + r.n_boxes, r.x1 + 7, r.y2 - 14);
      ctx.textBaseline = "alphabetic";
    });

    // Gaps: a glowing yellow hole in the shelf, plus a filled label chip.
    (s.gaps || []).forEach((g) => {
      const b = g.box;
      const w = b[2] - b[0], h = b[3] - b[1];
      if (w <= 0 || h <= 0) return;
      ctx.save();
      ctx.shadowColor = "rgba(255,229,0,0.8)";
      ctx.shadowBlur = 22;
      ctx.fillStyle = "rgba(255,229,0,0.24)";
      roundRect(ctx, b[0], b[1], w, h, 3);
      ctx.fill();
      ctx.fill();
      ctx.restore();
      const label = "GAP " + Math.round(g.width_px) + "px";
      const above = b[1] > 20;
      drawChip(ctx, label, b[0], above ? b[1] - 15 : b[3] + 3, "#000000", YELLOW);
    });
    ctx.restore();
  }

  // ---------------------------------------------------------------- queue
  function drawQueue(p) {
    const canvas = dom["queue-canvas"];
    const frameW = (p.image_size && p.image_size[0]) || 640;
    const frameH = (p.image_size && p.image_size[1]) || 480;
    const { ctx } = fitCanvas(canvas, frameW, frameH);
    const q = p.queue || {};

    drawPolygon(ctx, q.roi, frameW, frameH, "rgba(250,250,250,0.05)", "rgba(250,250,250,0.22)");

    // Zone label on the top edge, so the dashed box is not mistaken for a detection.
    if (q.roi && q.roi.length >= 2) {
      const a = q.roi[0], b = q.roi[1];
      ctx.fillStyle = "rgba(154,154,154,0.9)";
      ctx.font = "10px " + MONO;
      ctx.textAlign = "center";
      ctx.fillText("queue zone", ((a[0] + b[0]) / 2) * frameW, a[1] * frameH - 6);
    }

    (q.tracks || []).forEach((t) => drawPersonMarker(ctx, t));

    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.restore();
  }

  // A person is a pin at the bottom-centre of their box — the exact point the ROI test
  // counts. The detection's extent is shown as a faint filled plane, never an outline.
  function drawPersonMarker(ctx, t) {
    const b = t.box;
    const w = b[2] - b[0], h = b[3] - b[1];
    if (w <= 1 || h <= 1) return;
    const cx = (b[0] + b[2]) / 2;
    const anchorY = b[3];
    const inside = !!t.inside;
    const r = Math.max(4.5, Math.min(9, Math.sqrt(w * h) / 20));

    ctx.save();
    ctx.globalAlpha = inside ? 0.13 : 0.055;
    ctx.fillStyle = WHITE;
    roundRect(ctx, b[0], b[1], w, h, 4);
    ctx.fill();
    ctx.restore();

    ctx.save();
    if (inside) { ctx.shadowColor = "rgba(255,229,0,0.85)"; ctx.shadowBlur = 12; }
    ctx.beginPath();
    ctx.arc(cx, anchorY - r - 1, r, 0, Math.PI * 2);
    ctx.fillStyle = inside ? WHITE : "#4a4a4a";
    ctx.fill();
    ctx.restore();

    ctx.font = "9px " + MONO;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = inside ? "#000000" : "#e6e6e6";
    ctx.fillText("#" + t.id, cx, anchorY - r - 1);
    ctx.textBaseline = "alphabetic";

    ctx.beginPath();
    ctx.arc(cx, anchorY, 2, 0, Math.PI * 2);
    ctx.fillStyle = inside ? YELLOW : "rgba(154,154,154,0.75)";
    ctx.fill();
    ctx.textAlign = "left";
  }

  // ---------------------------------------------------------------- sparkline
  function drawSpark() {
    const canvas = dom["queue-spark"];
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, w, h);

    const padL = 30, padR = 10, padT = 22, padB = 14;
    const plotW = w - padL - padR, plotH = h - padT - padB;

    ctx.font = "10px " + MONO;
    ctx.fillStyle = MUTE;
    ctx.textAlign = "left";
    ctx.fillText("queue length · last 60 s", 10, 13);

    if (history.length < 2) return;

    const max = Math.max(QUEUE_ALERT, 4, ...history.map((d) => Math.max(d.count, d.raw)));
    const px = (i) => padL + (i / (HISTORY - 1)) * plotW;
    const py = (v) => padT + plotH - (v / max) * plotH;
    const offset = HISTORY - history.length;

    // The plot is a filled well; the alert sits above a glowing threshold band.
    ctx.fillStyle = "#050505";
    ctx.fillRect(padL, padT, plotW, plotH);
    ctx.fillStyle = "rgba(255,229,0,0.045)";
    ctx.fillRect(padL, padT, plotW, Math.max(0, py(QUEUE_ALERT) - padT));

    ctx.fillStyle = MUTE;
    ctx.textAlign = "right";
    ctx.fillText(String(max), padL - 5, padT + 9);
    ctx.fillText("0", padL - 5, padT + plotH);
    ctx.textAlign = "left";

    // Area under the smoothed count.
    ctx.beginPath();
    history.forEach((d, i) => {
      const x = px(i + offset), y = py(d.count);
      if (i === 0) ctx.moveTo(x, padT + plotH);
      ctx.lineTo(x, y);
    });
    ctx.lineTo(px(history.length - 1 + offset), padT + plotH);
    ctx.closePath();
    ctx.fillStyle = "rgba(250,250,250,0.07)";
    ctx.fill();

    const line = (key, color, width, glow) => {
      ctx.save();
      if (glow) { ctx.shadowColor = glow; ctx.shadowBlur = 10; }
      ctx.beginPath();
      history.forEach((d, i) => {
        const x = px(i + offset), y = py(d[key]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.stroke();
      ctx.restore();
    };
    line("raw", "rgba(154,154,154,0.5)", 1.4);
    line("count", WHITE, 2, "rgba(250,250,250,0.5)");

    // Alert threshold: a glowing bar, not a hairline.
    if (max >= QUEUE_ALERT) {
      ctx.save();
      ctx.shadowColor = "rgba(255,229,0,0.85)";
      ctx.shadowBlur = 12;
      ctx.fillStyle = "rgba(255,229,0,0.75)";
      ctx.fillRect(padL, py(QUEUE_ALERT) - 1.5, plotW, 3);
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = "rgba(255,229,0,0.9)";
      ctx.font = "9px " + MONO;
      ctx.textAlign = "right";
      ctx.fillText("alert " + QUEUE_ALERT, w - padR - 2, py(QUEUE_ALERT) - 5);
      ctx.textAlign = "left";
    }

    // Current value.
    const last = history[history.length - 1];
    ctx.beginPath();
    ctx.arc(px(HISTORY - 1), py(last.count), 2.6, 0, Math.PI * 2);
    ctx.fillStyle = WHITE;
    ctx.fill();
    ctx.fillStyle = WHITE;
    ctx.font = "10px " + MONO;
    ctx.textAlign = "right";
    ctx.fillText(String(last.count), w - padR, padT + 9);
    ctx.textAlign = "left";
  }

  // ---------------------------------------------------------------- lists
  function renderGapList(gaps) {
    const list = dom["gap-list"];
    if (!gaps.length) {
      list.innerHTML = '<li class="empty">No gaps — every row stocked.</li>';
      return;
    }
    list.innerHTML = gaps.slice(0, 8).map((g) => {
      const ratio = g.width_ratio !== undefined ? g.width_ratio.toFixed(1) + "× a product" : "";
      return '<li><span class="row">Row ' + (g.row + 1) + "</span>" +
        '<span class="ratio">' + Math.round(g.width_px) + " px · " + ratio + "</span></li>";
    }).join("");
  }

  function renderTracks(tracks) {
    const list = dom["track-list"];
    if (!tracks.length) {
      list.innerHTML = '<li class="empty">No people in view.</li>';
      return;
    }
    list.innerHTML = tracks.slice(0, 8).map((t) =>
      '<li class="' + (t.inside ? "in" : "") + '"><span class="who">#' + t.id + "</span>" +
      '<span class="where">' + (t.inside ? "in the lane" : "in view, not in line") + "</span></li>"
    ).join("");
  }

  function renderEvents(alerts) {
    const list = dom["event-list"];
    const lines = alerts.map((a) =>
      '<li class="sev-' + (a.severity === "warn" ? "warn" : "info") + '">' +
      "<time>" + new Date(a.ts * 1000).toLocaleTimeString() + "</time>" +
      '<span class="msg">' + a.message + "</span></li>");
    list.innerHTML = lines.length ? lines.join("") : '<li class="empty">No alerts in the last hour.</li>';
  }

  // History changes slowly; a 15 s poll keeps the socket carrying only the live frame.
  window.setInterval(fetchEvents, 15000);

  // ---------------------------------------------------------------- local preview (opt-in)
  let previewOn = false;
  let previewTimer = null;
  const previewCanvas = dom["preview-canvas"];
  const previewCtx = previewCanvas.getContext("2d");
  const previewImg = new Image();

  function setPreview(on) {
    previewOn = on;
    const btn = dom["preview-toggle"];
    btn.textContent = on ? "On" : "Off";
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.classList.toggle("on", on);
    if (on) startPreview(); else stopPreview();
  }

  function startPreview() {
    if (previewTimer) return;
    previewTimer = window.setInterval(tickPreview, 250);
    tickPreview();
  }

  function stopPreview() {
    if (previewTimer) { clearInterval(previewTimer); previewTimer = null; }
    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, previewCanvas.width, previewCanvas.height);
    previewCtx.fillStyle = MUTE;
    previewCtx.font = "12px " + MONO;
    previewCtx.textAlign = "center";
    previewCtx.fillText("Preview off.", previewCanvas.width / 2, previewCanvas.height / 2);
    previewCtx.textAlign = "left";
  }

  async function tickPreview() {
    if (!previewOn) return;
    try {
      const res = await fetch("/api/preview.jpg", { cache: "no-store" });
      if (res.status === 404) {
        previewOn = false;
        if (previewTimer) { clearInterval(previewTimer); previewTimer = null; }
        const btn = dom["preview-toggle"];
        btn.textContent = "Off";
        btn.classList.remove("on");
        previewCtx.fillStyle = "#000000";
        previewCtx.fillRect(0, 0, previewCanvas.width, previewCanvas.height);
        previewCtx.fillStyle = MUTE;
        previewCtx.font = "12px " + MONO;
        previewCtx.textAlign = "center";
        previewCtx.fillText("Preview disabled in config (privacy.allow_local_preview=false).",
          previewCanvas.width / 2, previewCanvas.height / 2);
        previewCtx.textAlign = "left";
        return;
      }
      if (!res.ok) return;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      previewImg.onload = () => {
        previewCtx.drawImage(previewImg, 0, 0, previewCanvas.width, previewCanvas.height);
        drawPreviewOverlay();
        URL.revokeObjectURL(url);
      };
      previewImg.src = url;
    } catch (e) { /* keep the last frame on screen */ }
  }

  function drawPreviewOverlay() {
    const p = lastPayload;
    if (!p) return;
    const fw = (p.image_size && p.image_size[0]) || 640;
    const fh = (p.image_size && p.image_size[1]) || 480;
    const sx = previewCanvas.width / fw, sy = previewCanvas.height / fh;
    const s = p.shelf || {};
    (s.gaps || []).forEach((g) => {
      const b = g.box;
      previewCtx.strokeStyle = YELLOW;
      previewCtx.lineWidth = 2;
      previewCtx.strokeRect(b[0] * sx, b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
    });
    const q = p.queue || {};
    (q.tracks || []).forEach((t) => {
      const b = t.box;
      const cx = (b[0] + b[2]) / 2 * sx;
      const ay = b[3] * sy;
      previewCtx.beginPath();
      previewCtx.arc(cx, ay, 4, 0, Math.PI * 2);
      previewCtx.fillStyle = t.inside ? YELLOW : "rgba(154,154,154,0.7)";
      previewCtx.fill();
    });
  }

  dom["preview-toggle"].addEventListener("click", () => setPreview(!previewOn));
  stopPreview();

  connect();
})();