/* Interface of the in-browser demo. The model runs on this device with ONNX
   Runtime Web: WebGPU when the browser has it, otherwise WebAssembly. */
(function () {
  "use strict";
  const Core = window.NavCore;
  const $ = (id) => document.getElementById(id);
  const ORT_FILES = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const MODEL_URL = "../weights/navdet_yolo26n.onnx";
  const SAMPLES_URL = "../assets/samples/";
  const COLOURS = { cone: "#ff8c00", barrier: "#ffd700", stop_sign: "#e63c3c" };
  const LEVELS = { stop: "STOP", slow: "SLOW", clear: "CLEAR" };
  const MAX_SIDE = 1600;
  const FLAGS = {
    bottom_truncated: "bottom cut off", above_horizon: "above horizon",
    height_truncated: "height cut off", used_width: "width used",
    cues_disagree: "cues disagree", too_close_or_cut: "too close",
  };

  const frame = document.createElement("canvas"); // the picture being analysed
  const input = document.createElement("canvas"); // the letterboxed model input
  const video = $("video");
  const state = {
    config: null, session: null, backend: "", mode: "idle", token: 0,
    raw: null, items: [], paused: false, stream: null, url: null, ms: null, fps: null,
  };
  let queue = Promise.resolve(); // the session runs one inference at a time

  function showError(message) {
    $("error").textContent = message;
    $("error").hidden = !message;
  }

  const number = (id) => Number($(id).value);

  /* ---------- model ---------- */
  async function loadModel() {
    if (!window.ort) throw new Error("ONNX Runtime Web could not be downloaded. Check the internet connection.");
    ort.env.wasm.wasmPaths = ORT_FILES;
    const response = await fetch(MODEL_URL);
    if (!response.ok) throw new Error(`The model file could not be loaded (${response.status}).`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const forced = new URLSearchParams(location.search).get("backend");
    const backends = forced ? [forced] : navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
    let failure;
    for (const backend of backends) {
      try {
        const session = await ort.InferenceSession.create(bytes, { executionProviders: [backend] });
        const size = state.config.imgsz;
        // One empty run compiles the model and proves the backend works.
        await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", new Float32Array(3 * size * size), [1, 3, size, size]) });
        state.session = session;
        state.backend = backend === "webgpu" ? "WebGPU" : "WebAssembly (CPU)";
        $("engine").textContent = `Model ready · ${state.backend}`;
        return;
      } catch (error) {
        failure = error;
      }
    }
    throw new Error(`The model could not start in this browser: ${failure.message}`);
  }

  function tensorFromFrame() {
    const size = state.config.imgsz;
    const box = Core.letterbox(frame.width, frame.height, size);
    input.width = input.height = size;
    const ctx = input.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingQuality = "low"; // close to the bilinear resize used in Python
    ctx.drawImage(frame, box.left, box.top, box.width, box.height);
    const pixels = ctx.getImageData(0, 0, size, size).data;
    const area = size * size;
    const data = new Float32Array(3 * area);
    for (let i = 0; i < area; i++) {
      data[i] = pixels[4 * i] / 255;
      data[area + i] = pixels[4 * i + 1] / 255;
      data[2 * area + i] = pixels[4 * i + 2] / 255;
    }
    return { box, tensor: new ort.Tensor("float32", data, [1, 3, size, size]) };
  }

  /* Run the network on the current frame and keep its raw output, so that the
     sliders can update the result without running it again. */
  function infer(token) {
    const job = queue.then(async () => {
      if (token !== state.token) return false;
      const { box, tensor } = tensorFromFrame();
      const width = frame.width;
      const height = frame.height;
      const start = performance.now();
      const outputs = await state.session.run({ [state.session.inputNames[0]]: tensor });
      const output = outputs[state.session.outputNames[0]];
      if (token !== state.token) return false;
      state.ms = performance.now() - start;
      state.raw = { data: output.data, dims: output.dims, box, width, height };
      return true;
    });
    queue = job.catch(() => {});
    return job;
  }

  /* ---------- geometry and drawing ---------- */
  function camera() {
    return Core.makeCamera(frame.width, frame.height, number("hfov"), number("height"), number("pitch"));
  }

  function settings() {
    return { halfWidth: number("half"), stop: number("stop"), slow: Math.max(number("slow"), number("stop")), cautious: $("cautious").checked };
  }

  function update() {
    for (const [id, text] of [
      ["conf", number("conf").toFixed(2)], ["hfov", `${number("hfov")}°`],
      ["height", `${number("height").toFixed(2)} m`], ["pitch", `${number("pitch").toFixed(1)}°`],
      ["half", `${number("half").toFixed(1)} m`], ["stop", `${number("stop").toFixed(1)} m`],
      ["slow", `${Math.max(number("slow"), number("stop")).toFixed(1)} m`],
    ]) $(`${id}-out`).textContent = text;

    const raw = state.raw;
    if (!raw || raw.width !== frame.width || raw.height !== frame.height) {
      drawRadar([], null);
      return;
    }
    const cam = camera();
    state.items = Core.decode(raw.data, raw.dims, state.config.classes, raw.box, raw.width, raw.height, number("conf"))
      .filter((d) => state.config.distance.priors[d.label])
      .map((d) => ({ ...d, distance: Core.estimate(state.config.distance, d.label, d.box, cam, raw.width, raw.height) }))
      .sort((a, b) => (a.distance.distance_m ?? 1e9) - (b.distance.distance_m ?? 1e9));
    const decision = Core.advise(state.items, cam, raw.width, settings());
    drawView(cam, decision);
    drawRadar(state.items, decision);
    showAdvice(decision);
    showTable(decision);
    showStats();
  }

  function drawView(cam, decision) {
    const canvas = $("view");
    canvas.width = frame.width;
    canvas.height = frame.height;
    $("view-empty").hidden = true;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(frame, 0, 0);
    const scale = Math.max(1, Math.max(frame.width, frame.height) / 800);
    if ($("show-horizon").checked) {
      ctx.save();
      ctx.setLineDash([10 * scale, 8 * scale]);
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1.5 * scale;
      ctx.beginPath();
      ctx.moveTo(0, Core.horizonRow(cam));
      ctx.lineTo(frame.width, Core.horizonRow(cam));
      ctx.stroke();
      ctx.restore();
    }
    ctx.font = `600 ${13 * scale}px system-ui, sans-serif`;
    ctx.textBaseline = "middle";
    const placed = []; // caption rectangles already used, to avoid stacking text
    for (const item of [...state.items].reverse()) { // far first, near on top
      const [x1, y1, x2, y2] = item.box;
      const decisive = decision.item === item && decision.level !== "clear";
      ctx.strokeStyle = COLOURS[item.label];
      ctx.lineWidth = (decisive ? 4 : 2) * scale;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = Core.caption(item, $("show-interval").checked);
      const w = ctx.measureText(label).width + 10 * scale;
      const h = 19 * scale;
      const left = Math.max(0, Math.min(x1, frame.width - w));
      let top = y1 >= h ? y1 - h : y1;
      for (let n = 0; n < 8 && top - h - 1 >= 0 &&
        placed.some((p) => left < p.x + p.w && left + w > p.x && top < p.y + p.h && top + h > p.y); n++) top -= h + 1;
      placed.push({ x: left, y: top, w, h });
      if (top + h < y1 - 1) {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(left + 2, top + h);
        ctx.lineWidth = scale;
        ctx.stroke();
      }
      ctx.fillStyle = COLOURS[item.label];
      ctx.fillRect(left, top, w, h);
      ctx.fillStyle = "#000";
      ctx.fillText(label, left + 5 * scale, top + h / 2);
    }
  }

  function drawRadar(items, decision) {
    const canvas = $("radar");
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    const robot = settings();
    const farthest = Math.max(0, ...items.map((i) => i.distance.forward_m || 0));
    const range = Math.min(60, Math.max(20, Math.ceil((farthest * 1.1) / 5) * 5));
    const base = height - 40;
    const metre = (base - 15) / range;
    const px = (x) => width / 2 + x * metre;
    const py = (z) => base - z * metre;
    ctx.fillStyle = "#151514";
    ctx.fillRect(0, 0, width, height);

    ctx.fillStyle = "rgba(57,135,229,0.18)";
    ctx.fillRect(px(-robot.halfWidth), py(range), 2 * robot.halfWidth * metre, range * metre);

    ctx.strokeStyle = "#383835";
    ctx.fillStyle = "#898781";
    ctx.font = "12px system-ui, sans-serif";
    ctx.lineWidth = 1;
    for (let z = 5; z <= range; z += 5) {
      ctx.beginPath();
      ctx.arc(px(0), py(0), z * metre, Math.PI, 2 * Math.PI);
      ctx.stroke();
      if (range <= 30 || z % 10 === 0) ctx.fillText(`${z} m`, px(0) + 4, py(z) - 3);
    }
    const half = (number("hfov") * Math.PI) / 360;
    ctx.beginPath();
    for (const side of [-1, 1]) {
      ctx.moveTo(px(0), py(0));
      ctx.lineTo(px(side * Math.sin(half) * range * 1.5), py(Math.cos(half) * range * 1.5));
    }
    ctx.stroke();
    ctx.save();
    ctx.setLineDash([6, 5]);
    for (const [z, colour] of [[robot.stop, "#d03b3b"], [robot.slow, "#fab219"]]) {
      if (z > range) continue;
      ctx.strokeStyle = colour;
      ctx.beginPath();
      ctx.moveTo(px(-robot.halfWidth), py(z));
      ctx.lineTo(px(robot.halfWidth), py(z));
      ctx.stroke();
    }
    ctx.restore();

    ctx.fillStyle = "#f0efec";
    ctx.beginPath();
    ctx.moveTo(px(0), py(0) - 14);
    ctx.lineTo(px(0) + 10, py(0) + 8);
    ctx.lineTo(px(0) - 10, py(0) + 8);
    ctx.fill();
    ctx.textAlign = "center";
    ctx.fillText("robot", px(0), height - 10);
    ctx.textAlign = "left";

    for (const item of items) {
      const d = item.distance;
      if (d.distance_m === null || d.forward_m > range) continue;
      const x = Math.min(Math.max(px(d.lateral_m), 8), width - 8);
      const y = py(d.forward_m);
      ctx.fillStyle = COLOURS[item.label];
      ctx.beginPath();
      ctx.arc(x, y, decision && decision.item === item && decision.level !== "clear" ? 9 : 6, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = "#f0efec";
      ctx.fillText(`${d.distance_m.toFixed(1)}`, Math.min(x + 9, width - 30), y + 4);
    }
  }

  function showAdvice(decision) {
    $("advice").dataset.level = decision.level;
    $("advice-title").textContent = LEVELS[decision.level];
    let text = "No detected obstacle in the path within the slow distance.";
    if (decision.level !== "clear") {
      const name = Core.NAMES[decision.item.label];
      if (decision.item.distance.distance_m === null) {
        text = `${name} very close ahead: cut off by the edge of the picture.`;
      } else {
        const side = decision.item.distance.lateral_m;
        const where = Math.abs(side) < 0.3 ? "straight ahead" : `${Math.abs(side).toFixed(1)} m to the ${side > 0 ? "right" : "left"}`;
        text = `${name} at ${decision.item.distance.distance_m.toFixed(1)} m, ${where}.`;
      }
    }
    if ($("advice-text").textContent !== text) $("advice-text").textContent = text;
  }

  function showIdle(title, text) {
    $("advice").dataset.level = "idle";
    $("advice-title").textContent = title;
    $("advice-text").textContent = text;
  }

  function showTable(decision) {
    const table = $("detections");
    table.innerHTML = "";
    if (!state.items.length) {
      const cell = table.createTBody().insertRow().insertCell();
      cell.textContent = "Nothing detected above the confidence threshold.";
      cell.className = "empty";
      return;
    }
    const head = table.createTHead().insertRow();
    for (const [label, numeric] of [["Object"], ["Confidence", 1], ["Distance", 1], ["± range", 1], ["Left / right", 1], ["Notes"]]) {
      const th = document.createElement("th");
      th.textContent = label;
      if (numeric) th.className = "num";
      head.appendChild(th);
    }
    const body = table.createTBody();
    const metres = (v) => (v === null ? "–" : `${v.toFixed(1)} m`);
    for (const item of state.items) {
      const d = item.distance;
      const row = body.insertRow();
      const notes = d.flags.map((f) => FLAGS[f] || f);
      if (decision.item === item && decision.level !== "clear") notes.unshift("sets the decision");
      [Core.NAMES[item.label], item.confidence.toFixed(2), metres(d.distance_m), metres(d.interval_m),
        d.lateral_m === null ? "–" : `${Math.abs(d.lateral_m).toFixed(1)} m ${d.lateral_m < 0 ? "L" : "R"}`,
        notes.join(", ")].forEach((value, i) => {
        const cell = row.insertCell();
        cell.textContent = value;
        if (i > 0 && i < 5) cell.className = "num";
      });
    }
  }

  function showStats() {
    const stats = [["Objects", String(state.items.length)], ["Model time", state.ms === null ? "–" : `${state.ms.toFixed(0)} ms`]];
    if (state.fps !== null && state.mode !== "image") stats.push(["Frames per second", state.fps.toFixed(1)]);
    stats.push(["Picture", `${frame.width} × ${frame.height}`], ["Engine", state.backend]);
    $("stats").replaceChildren(...stats.map(([label, value]) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      const strong = document.createElement("b");
      strong.textContent = value;
      chip.append(`${label} `, strong);
      return chip;
    }));
  }

  /* ---------- sources ---------- */
  function stopSource() {
    state.token += 1;
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
    if (state.url) URL.revokeObjectURL(state.url);
    Object.assign(state, { stream: null, url: null, raw: null, items: [], paused: false, fps: null, mode: "idle" });
    $("pause").hidden = true;
    $("pause").textContent = "Pause";
    $("webcam").textContent = "Start camera";
    document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    $("detections").innerHTML = "";
    $("stats").replaceChildren();
    // Never leave the previous source's picture or decision on screen.
    $("view").width = $("view").height = 0;
    $("view-empty").hidden = false;
    showIdle("Waiting", "Choose a sample, upload a file or start the camera.");
    drawRadar([], null);
    showError("");
    return state.token;
  }

  function grab(source, width, height) {
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    frame.width = Math.round(width * scale);
    frame.height = Math.round(height * scale);
    frame.getContext("2d").drawImage(source, 0, 0, frame.width, frame.height);
  }

  const loadImage = (src) => new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("That picture could not be read."));
    image.src = src;
  });

  async function showImage(src, token) {
    try {
      const image = await loadImage(src);
      if (token !== state.token) return;
      state.mode = "image";
      grab(image, image.naturalWidth, image.naturalHeight);
      showIdle("Looking…", "Running the model.");
      if (await infer(token)) update();
    } catch (error) {
      if (token === state.token) showError(error.message);
    }
  }

  async function runVideo(token) {
    let last = performance.now();
    while (token === state.token) {
      if (!video.paused && video.readyState >= 2 && video.videoWidth) {
        grab(video, video.videoWidth, video.videoHeight);
        if (!(await infer(token))) return;
        const now = performance.now();
        const fps = 1000 / (now - last);
        state.fps = state.fps === null ? fps : 0.85 * state.fps + 0.15 * fps;
        last = now;
        update();
      } else {
        last = performance.now();
      }
      await new Promise((resolve) => setTimeout(resolve, 15));
    }
  }

  async function startVideo(token, mode) {
    state.mode = mode;
    $("pause").hidden = false;
    showIdle("Looking…", "Starting the video.");
    try {
      await video.play();
      await runVideo(token);
    } catch (error) {
      if (token === state.token) showError(`The video could not be played: ${error.message}`);
    }
  }

  async function startCamera() {
    if (state.mode === "camera") {
      stopSource();
      showIdle("Waiting", "Camera stopped.");
      return;
    }
    const token = stopSource();
    try {
      if (!navigator.mediaDevices) throw new Error("this page needs https or localhost to use a camera");
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false });
      if (token !== state.token) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      state.stream = stream;
      video.srcObject = stream;
      video.loop = false;
      $("webcam").textContent = "Stop camera";
      setPitch(state.config.camera.pitch_deg);
      await startVideo(token, "camera");
    } catch (error) {
      if (token === state.token) showError(`The camera could not be started: ${error.message}`);
    }
  }

  function openFile(file) {
    const token = stopSource();
    $("file-name").textContent = file.name;
    setPitch(state.config.camera.pitch_deg);
    state.url = URL.createObjectURL(file);
    if (file.type.startsWith("video/")) {
      video.src = state.url;
      video.loop = true;
      startVideo(token, "video");
    } else {
      showImage(state.url, token);
    }
  }

  function setPitch(value) {
    $("pitch").value = value;
    update();
  }

  async function loadSamples() {
    const samples = await (await fetch(`${SAMPLES_URL}samples.json`)).json();
    for (const sample of samples) {
      const button = document.createElement("button");
      button.type = "button";
      button.title = sample.credit;
      button.setAttribute("aria-pressed", "false");
      const image = document.createElement("img");
      image.src = SAMPLES_URL + sample.file;
      image.alt = sample.title;
      button.appendChild(image);
      button.addEventListener("click", () => {
        const token = stopSource();
        button.setAttribute("aria-pressed", "true");
        $("file-name").textContent = "Upload your own image or video";
        $("file").value = "";
        setPitch(sample.camera?.pitch_deg ?? state.config.camera.pitch_deg);
        showImage(SAMPLES_URL + sample.file, token);
      });
      $("samples").appendChild(button);
    }
  }

  /* ---------- start ---------- */
  async function start() {
    $("theme").addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme
        ? document.documentElement.dataset.theme === "dark"
        : matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.dataset.theme = dark ? "light" : "dark";
    });
    try {
      state.config = await (await fetch("config.json")).json();
      const { camera: defaults, conf } = state.config;
      $("conf").value = conf;
      $("hfov").value = defaults.hfov_deg;
      $("height").value = defaults.height_m;
      $("pitch").value = defaults.pitch_deg;
      update();
      for (const id of ["conf", "hfov", "height", "pitch", "half", "stop", "slow", "cautious", "show-interval", "show-horizon"]) {
        $(id).addEventListener("input", update);
      }
      $("webcam").disabled = $("file").disabled = true;
      await loadModel();
      $("webcam").disabled = $("file").disabled = false;
      $("webcam").addEventListener("click", startCamera);
      $("file").addEventListener("change", (e) => e.target.files[0] && openFile(e.target.files[0]));
      document.addEventListener("dragover", (e) => e.preventDefault());
      document.addEventListener("drop", (e) => {
        e.preventDefault();
        if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
      });
      $("pause").addEventListener("click", () => {
        if (video.paused) video.play();
        else video.pause();
        state.paused = !state.paused;
        $("pause").textContent = state.paused ? "Resume" : "Pause";
      });
      await loadSamples();
      $("samples").firstElementChild?.click(); // show a result straight away
    } catch (error) {
      $("engine").textContent = "Model unavailable";
      showError(error.message);
    }
  }

  start();
})();
