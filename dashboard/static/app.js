(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const NAMES = { cone: "Cone", barrier: "Barrier", stop_sign: "Stop Sign" };
  const COLOURS = { cone: "#ff8c00", barrier: "#ffd700", stop_sign: "#e63c3c" };
  const FLAGS = {
    bottom_truncated: "bottom cut off", above_horizon: "above horizon",
    height_truncated: "height cut off", used_width: "width used",
    cues_disagree: "cues disagree", too_close_or_cut: "too close",
  };
  const state = { sample: null, file: null, result: null, image: null, bev: null, hover: -1, request: 0, results: null, info: null, poll: null };

  /* ---------- helpers ---------- */
  const fmt = (v, digits = 1, suffix = "") => (v === null || v === undefined || Number.isNaN(v) ? "–" : `${v.toFixed(digits)}${suffix}`);
  const pct = (v) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`);

  function showError(message) {
    $("error").textContent = message;
    $("error").hidden = !message;
  }

  async function api(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let detail = response.statusText;
      try { detail = (await response.json()).detail || detail; } catch (e) { /* not JSON */ }
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return response.json();
  }

  /* Tables are built with DOM nodes so file-derived text is never parsed as HTML. */
  function table(id, headers, rows, emptyText = "Nothing to show yet.") {
    const node = $(id);
    node.innerHTML = "";
    if (!rows.length) {
      const cell = node.createTBody().insertRow().insertCell();
      cell.textContent = emptyText;
      cell.className = "empty";
      return node;
    }
    const head = node.createTHead().insertRow();
    for (const h of headers) {
      const th = document.createElement("th");
      th.textContent = h.label;
      if (h.num) th.className = "num";
      head.appendChild(th);
    }
    const body = node.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      row.forEach((value, i) => {
        const td = tr.insertCell();
        if (value instanceof Node) td.appendChild(value);
        else td.textContent = value;
        if (headers[i].num) td.className = "num";
      });
    }
    return node;
  }
  const cols = (...labels) => labels.map((l) => (l.startsWith("#") ? { label: l.slice(1), num: true } : { label: l }));

  function tiles(id, items) {
    const node = $(id);
    node.innerHTML = "";
    for (const item of items) {
      const tile = document.createElement("div");
      tile.className = "tile";
      for (const [cls, value] of [["label", item.label], ["value", item.value], ["note", item.note || ""]]) {
        const div = document.createElement("div");
        div.className = cls;
        div.textContent = value;
        tile.appendChild(div);
      }
      node.appendChild(tile);
    }
  }

  function params() {
    return { conf: $("conf").value, hfov: $("hfov").value, height: $("height").value, pitch: $("pitch").value };
  }

  function formData() {
    const data = new FormData();
    if (state.file) data.append("file", state.file);
    else data.append("sample", state.sample);
    for (const [k, v] of Object.entries(params())) data.append(k, v);
    return data;
  }

  function updateOutputs() {
    $("conf-out").textContent = (+$("conf").value).toFixed(2);
    $("hfov-out").textContent = `${$("hfov").value}°`;
    $("height-out").textContent = `${(+$("height").value).toFixed(2)} m`;
    $("pitch-out").textContent = `${(+$("pitch").value).toFixed(1)}°`;
  }

  /* ---------- live demo ---------- */
  const loadImage = (src) => new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });

  async function detect() {
    if (!state.file && !state.sample) return;
    const ticket = ++state.request;
    $("busy").hidden = false;
    showError("");
    try {
      const data = formData();
      data.append("model", $("model").value);
      const result = await api("/api/detect", { method: "POST", body: data });
      const [image, bev] = await Promise.all([loadImage(result.image), loadImage(result.bev)]);
      if (ticket !== state.request) return; // a newer request is on its way
      Object.assign(state, { result, image, bev, hover: -1 });
      render();
    } catch (error) {
      if (ticket === state.request) showError(error.message);
    } finally {
      if (ticket === state.request) $("busy").hidden = true;
    }
  }

  function caption(item) {
    const d = item.distance;
    if (d.distance_m === null) return `${NAMES[item.label]}, n/a`;
    let text = `${NAMES[item.label]}, ${d.distance_m.toFixed(1)}m`;
    if ($("show-interval").checked) text += ` ±${d.interval_m.toFixed(1)}m`;
    return d.flags.includes("cues_disagree") ? `${text} (?)` : text;
  }

  function drawView() {
    const { image, result } = state;
    const canvas = $("view");
    canvas.width = image.width;
    canvas.height = image.height;
    $("view-empty").hidden = true;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    const scale = Math.max(1, Math.max(image.width, image.height) / 800);
    if ($("show-horizon").checked) {
      ctx.save();
      ctx.setLineDash([10 * scale, 8 * scale]);
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1.5 * scale;
      ctx.beginPath();
      ctx.moveTo(0, result.horizon_row);
      ctx.lineTo(image.width, result.horizon_row);
      ctx.stroke();
      ctx.restore();
    }
    ctx.font = `600 ${13 * scale}px system-ui, sans-serif`;
    ctx.textBaseline = "middle";
    // Draw far objects first and the hovered one last.
    const order = result.detections.map((_, i) => i).reverse();
    if (state.hover >= 0) order.push(order.splice(order.indexOf(state.hover), 1)[0]);
    const placed = []; // caption rectangles already used, to avoid stacking text
    for (const i of order) {
      const item = result.detections[i];
      const [x1, y1, x2, y2] = item.box;
      ctx.globalAlpha = state.hover < 0 || state.hover === i ? 1 : 0.35;
      ctx.strokeStyle = COLOURS[item.label];
      ctx.lineWidth = (state.hover === i ? 3.5 : 2) * scale;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = caption(item);
      const w = ctx.measureText(label).width + 10 * scale;
      const h = 19 * scale;
      const left = Math.max(0, Math.min(x1, image.width - w));
      let top = y1 - h >= 0 ? y1 - h : y1;
      const overlaps = (t) => placed.some((r) => left < r.x + r.w && left + w > r.x && t < r.y + h && t + h > r.y);
      for (let step = 0; step < 6 && overlaps(top) && top - h - 1 >= 0; step++) top -= h + 1;
      placed.push({ x: left, y: top, w });
      if (top + h < y1 - 1) { // leader line back to a caption that was moved up
        ctx.beginPath();
        ctx.lineWidth = scale;
        ctx.moveTo(x1, y1);
        ctx.lineTo(left + 2 * scale, top + h);
        ctx.stroke();
      }
      ctx.fillStyle = COLOURS[item.label];
      ctx.fillRect(left, top, w, h);
      ctx.fillStyle = "#0b0b0b";
      ctx.fillText(label, left + 5 * scale, top + h / 2);
    }
    ctx.globalAlpha = 1;
  }

  function drawBev() {
    const canvas = $("bev");
    const ctx = canvas.getContext("2d");
    const ppm = 20, xMin = -10, zMax = 30;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 0.65;
    ctx.drawImage(state.bev, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 1;
    const origin = [-xMin * ppm, zMax * ppm];
    ctx.font = "12px system-ui, sans-serif";
    ctx.strokeStyle = "rgba(255,255,255,0.35)";
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 1;
    for (let r = 5; r <= zMax; r += 5) {
      ctx.beginPath();
      ctx.arc(origin[0], origin[1], r * ppm, Math.PI, 2 * Math.PI);
      ctx.stroke();
      ctx.fillText(`${r} m`, origin[0] + 4, origin[1] - r * ppm - 4);
    }
    state.result.detections.forEach((item, i) => {
      const d = item.distance;
      if (d.distance_m === null) return;
      const x = (d.lateral_m - xMin) * ppm;
      const y = (zMax - d.forward_m) * ppm;
      // Uncertainty drawn along the viewing ray.
      const ux = d.lateral_m / d.distance_m, uz = d.forward_m / d.distance_m;
      ctx.strokeStyle = COLOURS[item.label];
      ctx.lineWidth = 3;
      ctx.globalAlpha = 0.6;
      ctx.beginPath();
      ctx.moveTo(x - ux * d.interval_m * ppm, y + uz * d.interval_m * ppm);
      ctx.lineTo(x + ux * d.interval_m * ppm, y - uz * d.interval_m * ppm);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.arc(x, y, state.hover === i ? 9 : 6, 0, 2 * Math.PI);
      ctx.fillStyle = COLOURS[item.label];
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = state.hover === i ? 2.5 : 1;
      ctx.stroke();
    });
    ctx.fillStyle = "#fff";
    ctx.beginPath();
    ctx.moveTo(origin[0], origin[1] - 16);
    ctx.lineTo(origin[0] - 9, origin[1] - 2);
    ctx.lineTo(origin[0] + 9, origin[1] - 2);
    ctx.fill();
  }

  function setHover(index) {
    if (state.hover === index) return;
    state.hover = index;
    drawView();
    drawBev();
    document.querySelectorAll("#detections tbody tr[data-index]").forEach((tr) => tr.classList.toggle("active", +tr.dataset.index === index));
  }

  function render() {
    drawView();
    drawBev();
    const result = state.result;
    const t = result.timing_ms;
    const chips = $("timing");
    chips.innerHTML = "";
    for (const [label, value] of [
      ["Model", result.model], ["Detector", fmt(t.detector, 1, " ms")],
      ["Geometry", fmt(t.geometry, 2, " ms")], ["Objects", String(result.detections.length)],
      ["± range", result.calibrated_interval ? "90%, calibrated" : "90%, uncalibrated"],
    ]) {
      const chip = document.createElement("span");
      chip.className = "chip";
      const b = document.createElement("b");
      b.textContent = value;
      chip.append(`${label}: `, b);
      chips.appendChild(chip);
    }
    const rows = result.detections.map((item) => {
      const d = item.distance;
      const flags = document.createElement("span");
      for (const f of d.flags) {
        const tag = document.createElement("span");
        tag.className = "flag";
        tag.textContent = FLAGS[f] || f;
        flags.appendChild(tag);
      }
      return [NAMES[item.label], pct(item.confidence), fmt(d.distance_m, 1, " m"),
        d.interval_m === null ? "–" : `±${d.interval_m.toFixed(1)} m`,
        fmt(d.cues.ground?.distance_m, 1, " m"), fmt(d.cues.size?.distance_m, 1, " m"), d.method, flags];
    });
    const node = table("detections", cols("Class", "#Confidence", "#Distance", "#Range", "#Ground cue", "#Size cue", "Method", "Notes"), rows,
      "No objects found. Try a lower confidence threshold.");
    node.querySelectorAll("tbody tr").forEach((tr, i) => {
      if (!result.detections.length) return;
      tr.dataset.index = i;
      tr.addEventListener("pointerenter", () => setHover(i));
      tr.addEventListener("pointerleave", () => setHover(-1));
    });
  }

  function chooseSample(id) {
    state.sample = id;
    state.file = null;
    $("file").value = "";
    $("file-name").textContent = "Upload or drop your own image";
    document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
    const sample = state.samples.find((s) => s.id === id);
    const camera = { ...state.info.camera, ...(sample.camera || {}) };
    $("hfov").value = camera.hfov_deg;
    $("height").value = camera.height_m;
    $("pitch").value = camera.pitch_deg;
    updateOutputs();
    detect();
  }

  function chooseFile(file) {
    if (!file) return;
    state.file = file;
    state.sample = null;
    $("file-name").textContent = file.name;
    document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    detect();
  }

  /* ---------- compare ---------- */
  async function compare() {
    if (!state.file && !state.sample) return showError("Choose an image in the live demo first.");
    $("run-compare").disabled = true;
    $("compare-status").textContent = "Running every variant. The first run loads each model and takes longer.";
    showError("");
    try {
      const rows = await api("/api/compare", { method: "POST", body: formData() });
      const grid = $("compare-grid");
      grid.innerHTML = "";
      for (const row of rows) {
        const card = document.createElement("div");
        card.className = "card";
        const title = document.createElement("h2");
        title.textContent = row.model;
        const stats = document.createElement("p");
        stats.textContent = `${row.latency_ms.toFixed(1)} ms per frame (${(1000 / row.latency_ms).toFixed(1)} FPS), ${row.detections.length} objects`;
        const img = document.createElement("img");
        img.src = row.preview;
        img.alt = `Detections from ${row.model}`;
        const list = document.createElement("p");
        list.textContent = row.detections.slice(0, 6).map((d) => caption(d)).join("  |  ");
        card.append(title, stats, img, list);
        grid.appendChild(card);
      }
      $("compare-status").textContent = "Latency is the median of 5 runs on this image.";
    } catch (error) {
      showError(error.message);
      $("compare-status").textContent = "";
    } finally {
      $("run-compare").disabled = false;
    }
  }

  /* ---------- video ---------- */
  async function startVideo(file) {
    if (!file) return;
    clearInterval(state.poll);
    $("video-name").textContent = file.name;
    $("video-status").textContent = "Uploading…";
    showError("");
    try {
      const data = new FormData();
      data.append("file", file);
      const video = await api("/api/video", { method: "POST", body: data });
      const query = new URLSearchParams({ model: $("model").value, ...params() });
      $("video-frame").src = `/api/video/${video.id}/stream?${query}`;
      $("video-frame").hidden = false;
      $("video-empty").hidden = true;
      state.poll = setInterval(async () => {
        try {
          const status = await api(`/api/video/${video.id}/status`);
          $("video-status").textContent = `Frame ${status.frame}${video.frames > 0 ? ` of ${video.frames}` : ""}` +
            (status.processing_fps ? `, ${status.processing_fps.toFixed(1)} FPS` : "") + (status.done ? ", finished" : "");
          table("tracks", cols("#ID", "Class", "#Distance", "#Time to collision"),
            status.objects.map((o) => [String(o.track_id), NAMES[o.label], fmt(o.distance_m, 1, " m"), fmt(o.ttc_s, 1, " s")]),
            "No tracked objects in this frame.");
          if (status.done) clearInterval(state.poll);
        } catch (error) {
          clearInterval(state.poll);
        }
      }, 400);
    } catch (error) {
      showError(error.message);
      $("video-status").textContent = "";
    }
  }

  /* ---------- measured results ---------- */
  function renderEdge() {
    const bench = state.results.benchmarks;
    const runs = bench ? bench.runs.filter((r) => !r.error) : [];
    const full = runs.filter((r) => r.imgsz === 640);
    for (const [device, id, colour] of [["CPU", "fps-cpu", "var(--series-1)"], ["GPU", "fps-gpu", "var(--series-2)"]]) {
      Charts.bars($(id), full.filter((r) => r.device === device).map((r) => ({
        label: r.name, value: r.fps,
        tip: `${r.name}\n${r.fps.toFixed(1)} FPS\n${r.latency_ms.toFixed(1)} ms mean, ${r.latency_p95_ms.toFixed(1)} ms p95`,
      })), { color: colour });
    }
    table("bench-table", cols("Variant", "Device", "#Input", "#Size", "#Latency", "#p95", "#FPS", "#mAP50", "#mAP50-95"),
      (bench ? bench.runs : []).map((r) => (r.error
        ? [r.name, r.device, String(r.imgsz), fmt(r.size_mb, 1, " MB"), "failed", "–", "–", "–", "–"]
        : [r.name, r.device, String(r.imgsz), fmt(r.size_mb, 1, " MB"), fmt(r.latency_ms, 1, " ms"), fmt(r.latency_p95_ms, 1, " ms"),
          fmt(r.fps, 1), pct(r.accuracy?.mean.ap50), pct(r.accuracy?.mean.ap50_95)])),
      "Run scripts/benchmark.py to fill this table.");
    $("bench-hardware").textContent = bench
      ? `Measured ${bench.date} on ${bench.hardware.cpu}; ${bench.hardware.gpu || "no GPU"}; ${bench.images} images, batch size 1.` : "";
    const best = (device) => full.filter((r) => r.device === device).sort((a, b) => b.fps - a.fps)[0];
    const base = full.find((r) => r.device === "CPU" && r.name === "PyTorch FP32");
    const cpu = best("CPU"), gpu = best("GPU");
    const items = [];
    if (cpu) items.push({ label: "Fastest on CPU", value: `${cpu.fps.toFixed(1)} FPS`, note: cpu.name });
    if (cpu && base) items.push({ label: "CPU speed-up over PyTorch FP32", value: `${(cpu.fps / base.fps).toFixed(2)}×`, note: `from ${base.fps.toFixed(1)} FPS` });
    if (cpu?.accuracy && base?.accuracy) items.push({ label: "mAP50 change at that speed", value: `${((cpu.accuracy.mean.ap50 - base.accuracy.mean.ap50) * 100).toFixed(1)} pts`, note: `${pct(base.accuracy.mean.ap50)} to ${pct(cpu.accuracy.mean.ap50)}` });
    if (gpu) items.push({ label: "Fastest on GPU", value: `${gpu.fps.toFixed(1)} FPS`, note: gpu.name });
    tiles("edge-tiles", items);
    const sweep = runs.filter((r) => r.name === "PyTorch FP32" && r.accuracy);
    Charts.scatter($("sweep"), ["CPU", "GPU"].map((device, i) => ({
      name: device, color: `var(--series-${i + 1})`,
      points: sweep.filter((r) => r.device === device).map((r) => ({
        x: +r.fps.toFixed(1), y: +(r.accuracy.mean.ap50 * 100).toFixed(1), label: `${r.imgsz}px`,
        tip: `${device} at ${r.imgsz}px\n${r.fps.toFixed(1)} FPS\nmAP50 ${pct(r.accuracy.mean.ap50)}`,
      })),
    })), { xLabel: "Frames per second", yLabel: "mAP50 (%)" });
    table("prune-table", cols("#Pruned", "#Zero weights", "#mAP50", "#mAP50-95", "#FPS"),
      (state.results.pruning || []).map((r) => [pct(r.amount), pct(r.sparsity), pct(r.accuracy.mean.ap50), pct(r.accuracy.mean.ap50_95), fmt(r.fps, 1)]),
      "Run scripts/prune.py to fill this table.");
  }

  function renderAccuracy() {
    const accuracy = state.results.accuracy || {};
    const rows = [];
    for (const [model, result] of Object.entries(accuracy)) {
      for (const [name, c] of Object.entries(result.classes)) {
        rows.push([model, NAMES[name], pct(c.precision), pct(c.recall), pct(c.ap50), pct(c.ap50_95)]);
      }
    }
    table("accuracy-table", cols("Model", "Class", "#Precision", "#Recall", "#AP50", "#AP50-95"), rows, "Run scripts/evaluate.py to fill this table.");
    const summary = state.results.dataset_summary;
    const counts = (o) => Object.entries(o).map(([k, v]) => `${NAMES[k] || k} ${v}`).join(", ") || "–";
    table("data-table", cols("Split", "#Images", "Human boxes", "Pseudo boxes"),
      Object.entries(summary?.subsets || {}).map(([k, s]) => [k, String(s.images), counts(s.human_boxes), counts(s.pseudo_boxes)]));
    const bdd = state.results.bdd_eval;
    $("bdd").hidden = !bdd;
    if (bdd) {
      const scores = [];
      for (const [model, classes] of Object.entries(bdd.models)) {
        for (const [name, c] of Object.entries(classes)) {
          scores.push([model, NAMES[name], String(c.objects), String(c.found), String(c.false_alarms),
            pct(c.precision), pct(c.recall), pct(c.ap50)]);
        }
      }
      table("bdd-table", cols("Model", "Class", "#Objects", "#Found", "#False alarms", "#Precision", "#Recall", "#AP50"), scores);
      $("bdd-note").textContent = `Stop signs are scored on ${bdd.test_frames} frames, cones and barriers on ` +
        `${bdd.labelled_work_zone_frames}. Found and false alarms are counted at confidence ${bdd.confidence}. ${bdd.labels}`;
    }
    const stages = Object.entries(state.results.training || {});
    Charts.lines($("training"), stages.slice(0, 4).map(([name, epochs], i) => ({
      name, color: `var(--series-${i + 1})`,
      points: epochs.map((e) => ({ x: e.epoch, y: e["metrics/mAP50(B)"] * 100 })),
    })), { xLabel: "Epoch", yLabel: "mAP50 (%)", digits: 1 });
  }

  const METHODS = [["ground", "Ground contact only"], ["size", "Known size only"], ["fused", "Fused"]];

  function renderNuscenes() {
    const report = state.results.distance_nuscenes;
    $("nuscenes").hidden = !report;
    if (!report) return;
    const select = $("nusc-setting");
    if (!select.options.length) {
      for (const key of Object.keys(report.settings)) {
        select.add(new Option(key === "gt_boxes" ? "Ground-truth boxes (geometry only)" : `Detector: ${key}`, key));
      }
      const deployed = Object.keys(report.settings).find((k) => k !== "gt_boxes");
      if (deployed) select.value = deployed;
      select.addEventListener("change", renderNuscenes);
    }
    const s = report.settings[select.value];
    const all = s.all_scenes;
    const fused = all.common.fused;
    tiles("nusc-tiles", [
      { label: "Mean absolute error, fused", value: fmt(fused.mae_m, 2, " m"), note: `${fused.n || 0} objects in all scenes` },
      { label: "Median relative error, fused", value: pct(fused.median_abs_rel), note: `${pct(fused.within_20pct)} within 20%` },
      ...Object.entries(s.recall || {}).map(([name, r]) => (
        { label: `${NAMES[name]} objects detected`, value: pct(r.recall), note: `${r.found} of ${r.objects}, IoU at least 0.4` })),
    ]);
    const rows = [];
    const blocks = [
      ["All scenes, default priors", all],
      ["Held-out scenes, default priors", s],
      ["Held-out scenes, priors fitted on the others", s.fitted_priors],
    ];
    for (const [setting, block] of blocks) {
      for (const [key, label] of METHODS) {
        const e = block.common[key];
        rows.push([setting, label, String(e.n || 0), fmt(e.mae_m, 2, " m"), pct(e.abs_rel), pct(e.median_abs_rel), pct(e.within_20pct)]);
      }
    }
    table("nusc-table", cols("Scenes and priors", "Method", "#Objects", "#MAE", "#Mean rel. error", "#Median rel. error", "#Within 20%"), rows);
    $("nusc-note").textContent = `${report.dataset}, using the camera calibration that nuScenes provides. ` +
      `Held-out scenes: ${report.test_scenes.join(", ")}. All three methods are compared on the same objects. ` +
      `A 90% range covered ${pct(s.interval.test_coverage_gaussian)} of held-out objects with the Gaussian factor and ` +
      `${pct(s.interval.test_coverage)} with a factor calibrated on the other scenes.`;
    Charts.lines($("nusc-range"), METHODS.map(([key, label], i) => ({
      name: label, color: `var(--series-${i + 1})`,
      points: all.by_range.filter((b) => b[key].n).map((b) => ({ x: (b.range_m[0] + b.range_m[1]) / 2, y: b[key].median_abs_rel * 100 })),
    })), { xLabel: "Distance, bin centre (m)", yLabel: "Median error (%)", digits: 1 });
    Charts.scatter($("nusc-scatter"), ["cone", "barrier"].map((name, i) => ({
      name: NAMES[name], color: `var(--series-${i + 1})`,
      points: s.scatter.filter((p) => p[2] === name).map((p) => ({ x: p[0], y: Math.min(p[1], 70), tip: `${NAMES[name]}\ntrue ${p[0]} m\nestimated ${p[1]} m` })),
    })), { xLabel: "True distance (m)", yLabel: "Estimated (m)", radius: 3, diagonal: true, xMax: 60, yMax: 70 });
  }

  function renderAgreement() {
    const report = state.results.cue_agreement;
    $("agreement").hidden = !report;
    if (!report) return;
    const horizon = state.results.horizon;
    $("agreement-text").textContent = horizon
      ? `Cones in ${horizon.images_used} training images put the horizon at ${pct(horizon.horizon_row_fraction.median)} of image height, ` +
        `not the 50% of a level camera (pitch ${horizon.pitch_deg.toFixed(1)}°). The table compares both settings on ${report.images} validation images.`
      : "";
    const rows = [];
    for (const [name, setting] of Object.entries(report.settings)) {
      for (const [label, s] of Object.entries(setting.per_class)) {
        rows.push([name, `${setting.pitch_deg.toFixed(1)}°`, NAMES[label], String(s.objects),
          s.median_size_over_ground.toFixed(2), pct(s.within_25pct), pct(s.flagged_disagree)]);
      }
    }
    table("agreement-table", cols("Camera", "#Pitch", "Class", "#Objects", "#Median size / ground", "#Cues within 25%", "#Flagged"), rows);
  }

  function renderSensitivity() {
    const sim = state.results.sensitivity;
    if (!sim) return Charts.empty($("sensitivity"), "Run scripts/distance_sensitivity.py to draw this chart.");
    const select = $("sim-class");
    if (!select.options.length) {
      for (const key of Object.keys(sim)) select.add(new Option(NAMES[key], key));
      select.addEventListener("change", renderSensitivity);
    }
    Charts.lines($("sensitivity"), METHODS.map(([key, label], i) => ({
      name: label, color: `var(--series-${i + 1})`,
      points: sim[select.value].map((r) => ({ x: r.distance_m, y: r[`${key}_median_rel_error`] * 100 })),
    })), { xLabel: "True distance (m)", yLabel: "Median error (%)", digits: 1 });
  }

  async function loadResults() {
    try {
      state.results = await api("/api/results");
      renderEdge();
      renderAccuracy();
      renderNuscenes();
      renderAgreement();
      renderSensitivity();
    } catch (error) {
      showError(error.message);
    }
  }

  /* ---------- start-up ---------- */
  function openTab(name) {
    document.querySelectorAll("nav button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll("main > .tab").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
    history.replaceState(null, "", `#${name}`);
    if (name === "edge" || name === "results") loadResults();
  }

  function setupTheme() {
    let saved = null;
    try { saved = localStorage.getItem("navdet-theme"); } catch (e) { /* storage blocked */ }
    if (saved) document.documentElement.dataset.theme = saved;
    $("theme").addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme
        ? document.documentElement.dataset.theme === "dark"
        : matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("navdet-theme", document.documentElement.dataset.theme); } catch (e) { /* ignore */ }
    });
  }

  function renderAuthor(author) {
    const node = $("author");
    node.innerHTML = "";
    const link = (href, label) => {
      const a = document.createElement("a");
      a.href = href;
      a.textContent = label;
      return a;
    };
    node.append(`Built by ${author.name}  ·  `, link(`mailto:${author.email}`, author.email), "  ·  ",
      link(`tel:${author.phone.replace(/-/g, "")}`, author.phone), "  ·  ",
      link(`https://github.com/${author.github}`, `github.com/${author.github}`));
  }

  async function start() {
    setupTheme();
    document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => openTab(b.dataset.tab)));
    for (const id of ["conf", "hfov", "height", "pitch"]) {
      $(id).addEventListener("input", updateOutputs);
      $(id).addEventListener("change", detect);
    }
    $("model").addEventListener("change", detect);
    $("show-interval").addEventListener("change", () => state.result && drawView());
    $("show-horizon").addEventListener("change", () => state.result && drawView());
    $("file").addEventListener("change", (e) => chooseFile(e.target.files[0]));
    const drop = $("drop");
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); chooseFile(e.dataTransfer.files[0]); });
    $("view").addEventListener("pointermove", (event) => {
      if (!state.result) return;
      const canvas = $("view"), bounds = canvas.getBoundingClientRect();
      const x = ((event.clientX - bounds.left) / bounds.width) * canvas.width;
      const y = ((event.clientY - bounds.top) / bounds.height) * canvas.height;
      // Prefer the smallest box under the pointer.
      let best = -1, area = Infinity;
      state.result.detections.forEach((d, i) => {
        const [x1, y1, x2, y2] = d.box;
        const a = (x2 - x1) * (y2 - y1);
        if (x >= x1 && x <= x2 && y >= y1 && y <= y2 && a < area) { best = i; area = a; }
      });
      setHover(best);
    });
    $("view").addEventListener("pointerleave", () => state.result && setHover(-1));
    $("run-compare").addEventListener("click", compare);
    $("video-file").addEventListener("change", (e) => startVideo(e.target.files[0]));

    try {
      [state.info, state.samples] = await Promise.all([api("/api/info"), api("/api/samples")]);
    } catch (error) {
      return showError(`Could not reach the dashboard server: ${error.message}`);
    }
    renderAuthor(state.info.author);
    const usable = state.info.models.filter((m) => m.available);
    for (const m of state.info.models) {
      const option = new Option(m.available ? m.label : `${m.label} (unavailable)`, m.id);
      option.disabled = !m.available;
      $("model").add(option);
    }
    if (usable.length) $("model").value = (usable.find((m) => m.id === "openvino-int8") || usable[0]).id;
    else showError("No model weights found in weights/. Train or download the model first.");
    $("conf").value = state.info.conf;
    $("hfov").value = state.info.camera.hfov_deg;
    $("height").value = state.info.camera.height_m;
    $("pitch").value = state.info.camera.pitch_deg;
    updateOutputs();
    table("priors-table", cols("Class", "#Height", "#Spread (1σ)", "Ground cue"),
      Object.entries(state.info.priors).map(([k, p]) => [NAMES[k], `${p.height_m} m`, `${p.height_sigma_m} m`, p.ground_contact ? "yes" : "no"]));
    for (const sample of state.samples) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.id = sample.id;
      button.title = sample.credit || sample.id;
      button.setAttribute("aria-pressed", "false");
      const img = document.createElement("img");
      img.src = `/samples/${sample.file}`;
      img.alt = sample.title || sample.id;
      button.appendChild(img);
      button.addEventListener("click", () => chooseSample(sample.id));
      $("samples").appendChild(button);
    }
    const hash = location.hash.slice(1);
    if ($(`tab-${hash}`)) openTab(hash);
    if (state.samples.length && usable.length) chooseSample(state.samples[0].id);
  }

  start();
})();
