/* Pure functions of the in-browser demo: model post-processing, camera geometry,
   distance fusion and the drive advisory. The geometry mirrors
   navdet/geometry/ and tests/test_demo.py checks that both give the same
   numbers. Runs in the browser and in Node. */
(function (root) {
  "use strict";

  const NAMES = { cone: "Cone", barrier: "Barrier", stop_sign: "Stop Sign" };
  const rad = (degrees) => (degrees * Math.PI) / 180;

  /* ---------- detector pre- and post-processing ---------- */

  /* Resize keeping the aspect ratio and pad to a square, centred. */
  function letterbox(width, height, size) {
    const gain = Math.min(size / width, size / height);
    const newWidth = Math.round(width * gain);
    const newHeight = Math.round(height * gain);
    return {
      gain, width: newWidth, height: newHeight,
      left: Math.round((size - newWidth) / 2 - 0.1),
      top: Math.round((size - newHeight) / 2 - 0.1),
    };
  }

  function overlap(a, b) {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const inter = w * h;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }

  /* Raw output is [1, 4 + classes, anchors]: centre-size boxes in letterbox
     pixels followed by one score per class. Non-maximum suppression is applied
     per class. */
  function decode(data, dims, names, frame, width, height, conf, iouLimit = 0.7, maxDet = 300) {
    const rows = dims[1];
    const anchors = dims[2];
    const candidates = [];
    for (let i = 0; i < anchors; i++) {
      let best = 0;
      let score = data[4 * anchors + i];
      for (let c = 1; c < rows - 4; c++) {
        const value = data[(4 + c) * anchors + i];
        if (value > score) { score = value; best = c; }
      }
      if (score <= conf) continue;
      const cx = data[i];
      const cy = data[anchors + i];
      const w = data[2 * anchors + i];
      const h = data[3 * anchors + i];
      candidates.push({ cls: best, score, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
    }
    candidates.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const candidate of candidates) {
      if (kept.length >= maxDet) break;
      if (kept.some((k) => k.cls === candidate.cls && overlap(k.box, candidate.box) > iouLimit)) continue;
      kept.push(candidate);
    }
    const clip = (v, limit) => Math.min(Math.max(v, 0), limit);
    return kept.map(({ cls, score, box }) => ({
      label: names[cls],
      confidence: score,
      box: [
        clip((box[0] - frame.left) / frame.gain, width),
        clip((box[1] - frame.top) / frame.gain, height),
        clip((box[2] - frame.left) / frame.gain, width),
        clip((box[3] - frame.top) / frame.gain, height),
      ],
    }));
  }

  /* ---------- camera ---------- */

  function makeCamera(width, height, hfovDeg, heightM, pitchDeg) {
    const focal = width / 2 / Math.tan(rad(hfovDeg) / 2);
    return { fx: focal, fy: focal, cx: width / 2, cy: height / 2, heightM, pitch: rad(pitchDeg) };
  }

  const horizonRow = (camera) => camera.cy - camera.fy * Math.tan(camera.pitch);

  /* Direction of a pixel ray in the level frame (x right, y down, z forward). */
  function ray(camera, u, v) {
    const x = (u - camera.cx) / camera.fx;
    const y = (v - camera.cy) / camera.fy;
    const c = Math.cos(camera.pitch);
    const s = Math.sin(camera.pitch);
    return [x, y * c + s, c - y * s];
  }

  function groundPoint(camera, u, v) {
    const [x, y, z] = ray(camera, u, v);
    if (y <= 1e-6 || z <= 0) return null;
    const t = camera.heightM / y;
    return [t * x, t * z];
  }

  /* ---------- distance ---------- */

  const edgeSigma = (cfg, boxPx) => Math.max(cfg.box_edge_sigma_min_px, cfg.box_edge_sigma_frac * boxPx);

  function groundCue(cfg, box, camera) {
    const [x1, y1, x2, y2] = box;
    const point = groundPoint(camera, (x1 + x2) / 2, y2);
    if (point === null || y2 - horizonRow(camera) < 1) return null;
    const [X, Z] = point;
    const distance = Math.hypot(X, Z);
    const sensitivity = (Z * Z) / (camera.fy * camera.heightM);
    const rowSigma = Math.hypot(edgeSigma(cfg, y2 - y1), camera.fy * Math.tan(rad(cfg.pitch_sigma_deg)));
    const sigmaZ = Math.hypot(sensitivity * rowSigma, (Z * cfg.height_sigma_m) / camera.heightM);
    return { distance_m: distance, sigma_m: (sigmaZ * distance) / Z };
  }

  function sizeCue(cfg, box, camera, prior, sizePx, focal) {
    if (sizePx < 2) return null;
    const depth = (focal * prior.height_m) / sizePx;
    const lateral = ((box[0] + box[2]) / 2 - camera.cx) / camera.fx;
    const distance = depth * Math.sqrt(1 + lateral * lateral);
    const relative = Math.hypot(prior.height_sigma_m / prior.height_m,
      (Math.SQRT2 * edgeSigma(cfg, sizePx)) / sizePx);
    return { distance_m: distance, sigma_m: distance * relative };
  }

  /* Fuse the ground-contact and known-size cues by inverse variance. */
  function estimate(cfg, label, box, camera, width, height) {
    const prior = cfg.priors[label];
    const [x1, y1, x2, y2] = box;
    const margin = 2;
    const cutTop = y1 <= margin;
    const cutBottom = y2 >= height - 1 - margin;
    const cutLeft = x1 <= margin;
    const cutRight = x2 >= width - 1 - margin;
    const flags = [];
    const cues = {};

    if (prior.ground_contact) {
      if (cutBottom) {
        flags.push("bottom_truncated");
      } else {
        const cue = groundCue(cfg, box, camera);
        if (cue === null) flags.push("above_horizon");
        else cues.ground = cue;
      }
    }

    let size = null;
    if (!(cutTop || cutBottom)) {
      size = sizeCue(cfg, box, camera, prior, y2 - y1, camera.fy);
    } else if (label === "stop_sign" && !(cutLeft || cutRight)) {
      size = sizeCue(cfg, box, camera, prior, x2 - x1, camera.fx);
      flags.push("used_width");
    } else {
      flags.push("height_truncated");
    }
    if (size !== null) cues.size = size;

    const list = Object.values(cues);
    if (!list.length) {
      if (cutBottom) flags.push("too_close_or_cut");
      return { distance_m: null, sigma_m: null, interval_m: null, lateral_m: null, forward_m: null, method: "none", flags, cues };
    }

    const weights = list.map((c) => 1 / (c.sigma_m * c.sigma_m));
    const total = weights.reduce((a, b) => a + b, 0);
    const distance = list.reduce((sum, c, i) => sum + weights[i] * c.distance_m, 0) / total;
    let variance = 1 / total;
    let method = Object.keys(cues)[0];
    if (list.length > 1) {
      const chi2 = list.reduce((sum, c, i) => sum + weights[i] * (c.distance_m - distance) ** 2, 0) / (list.length - 1);
      if (chi2 > cfg.disagreement_chi2) flags.push("cues_disagree");
      variance *= Math.max(1, chi2);
      method = "fused";
    }
    const sigma = Math.sqrt(variance);
    const direction = ray(camera, (x1 + x2) / 2, y2);
    const azimuth = Math.atan2(direction[0], direction[2]);
    return {
      distance_m: distance, sigma_m: sigma, interval_m: cfg.interval_scale * sigma,
      lateral_m: distance * Math.sin(azimuth), forward_m: distance * Math.cos(azimuth),
      method, flags, cues,
    };
  }

  function caption(item, showInterval) {
    const name = NAMES[item.label] || item.label;
    const d = item.distance;
    if (d.distance_m === null) return `${name}, n/a`;
    let text = `${name}, ${d.distance_m.toFixed(1)}m`;
    if (showInterval) text += ` ±${d.interval_m.toFixed(1)}m`;
    return d.flags.includes("cues_disagree") ? `${text} (?)` : text;
  }

  /* ---------- drive advisory ---------- */

  /* STOP, SLOW or CLEAR from the nearest object overlapping the robot's path.
     settings: { halfWidth, stop, slow, cautious } in metres. */
  function advise(items, camera, width, settings) {
    let nearest = null;
    for (const item of items) {
      const d = item.distance;
      const [x1, , x2] = item.box;
      if (d.distance_m === null) {
        // Cut off by the frame in the central third: assume it is right ahead.
        if (d.flags.includes("too_close_or_cut") && x2 > width / 3 && x1 < (2 * width) / 3) {
          return { level: "stop", item, range: 0 };
        }
        continue;
      }
      const left = ((x1 - camera.cx) / camera.fx) * d.forward_m;
      const right = ((x2 - camera.cx) / camera.fx) * d.forward_m;
      if (right < -settings.halfWidth || left > settings.halfWidth) continue;
      const range = settings.cautious ? Math.max(0, d.distance_m - d.interval_m) : d.distance_m;
      if (nearest === null || range < nearest.range) nearest = { item, range };
    }
    if (nearest === null || nearest.range > settings.slow) {
      return { level: "clear", item: nearest && nearest.item, range: nearest && nearest.range };
    }
    return { level: nearest.range <= settings.stop ? "stop" : "slow", item: nearest.item, range: nearest.range };
  }

  const api = { NAMES, letterbox, decode, makeCamera, horizonRow, groundPoint, estimate, caption, advise };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.NavCore = api;
})(this);
