/* Minimal SVG charts with hover tooltips. No external dependencies. */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const tooltip = () => document.getElementById("tooltip");

  function el(tag, attrs = {}, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, content, attrs = {}) {
    const node = el("text", { x, y, ...attrs }, parent);
    node.textContent = content;
    return node;
  }

  function hover(node, content) {
    node.addEventListener("pointermove", (event) => {
      const box = tooltip();
      box.textContent = content;
      box.hidden = false;
      const x = Math.min(event.clientX + 14, window.innerWidth - box.offsetWidth - 8);
      box.style.left = `${x}px`;
      box.style.top = `${event.clientY + 14}px`;
    });
    node.addEventListener("pointerleave", () => { tooltip().hidden = true; });
  }

  function niceTicks(max, count = 5) {
    if (!(max > 0)) return [0, 1];
    const raw = max / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const ticks = [];
    for (let v = 0; v < max + step * 0.999; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  }

  function legend(container, series) {
    if (series.length < 2) return;
    const row = document.createElement("div");
    row.className = "legend";
    for (const s of series) {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.style.background = s.color;
      item.append(swatch, s.name);
      row.appendChild(item);
    }
    container.appendChild(row);
  }

  function empty(container, message) {
    container.innerHTML = "";
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = message;
    container.appendChild(p);
  }

  /* Horizontal bars: items = [{label, value, tip}] */
  function bars(container, items, { color = "var(--series-1)", unit = "" } = {}) {
    if (!items.length) return empty(container, "No measurements yet.");
    container.innerHTML = "";
    const width = 560, row = 30, left = 210, right = 60;
    const height = items.length * row + 8;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" }, null);
    const max = Math.max(...items.map((i) => i.value));
    const scale = (v) => (v / max) * (width - left - right);
    items.forEach((item, index) => {
      const y = index * row + 6;
      const w = Math.max(1, scale(item.value));
      const r = Math.min(4, w);
      text(svg, left - 8, y + 13, item.label, { "text-anchor": "end", class: "label" });
      el("path", { d: `M${left},${y}h${w - r}q${r},0 ${r},${r}v${18 - 2 * r}q0,${r} ${-r},${r}h${-(w - r)}z`, fill: color }, svg);
      text(svg, left + w + 6, y + 13, `${item.value.toFixed(1)}${unit}`, { class: "value" });
      const hit = el("rect", { x: 0, y: y - 4, width, height: row - 2, fill: "transparent" }, svg);
      hover(hit, item.tip || `${item.label}: ${item.value.toFixed(1)}${unit}`);
    });
    el("line", { x1: left, x2: left, y1: 0, y2: height, class: "axis" }, svg);
    container.appendChild(svg);
  }

  /* Shared cartesian frame for line and scatter charts. */
  function frame(container, series, { xLabel, yLabel, xMax, yMax }) {
    container.innerHTML = "";
    legend(container, series);
    const size = { width: 560, height: 320, left: 52, right: 14, top: 12, bottom: 42 };
    const svg = el("svg", { viewBox: `0 0 ${size.width} ${size.height}`, role: "img" }, null);
    const all = series.flatMap((s) => s.points);
    const xTicks = niceTicks(xMax ?? Math.max(...all.map((p) => p.x)));
    const yTicks = niceTicks(yMax ?? Math.max(...all.map((p) => p.y)));
    const xTop = xTicks[xTicks.length - 1], yTop = yTicks[yTicks.length - 1];
    const x = (v) => size.left + (v / xTop) * (size.width - size.left - size.right);
    const y = (v) => size.height - size.bottom - (v / yTop) * (size.height - size.top - size.bottom);
    for (const tick of yTicks) {
      el("line", { x1: size.left, x2: size.width - size.right, y1: y(tick), y2: y(tick), class: "gridline" }, svg);
      text(svg, size.left - 8, y(tick) + 4, tick, { "text-anchor": "end" });
    }
    for (const tick of xTicks) text(svg, x(tick), size.height - size.bottom + 16, tick, { "text-anchor": "middle" });
    el("line", { x1: size.left, x2: size.width - size.right, y1: y(0), y2: y(0), class: "axis" }, svg);
    text(svg, (size.left + size.width) / 2, size.height - 6, xLabel, { "text-anchor": "middle", class: "label" });
    text(svg, 12, size.height / 2, yLabel, { "text-anchor": "middle", class: "label", transform: `rotate(-90 12 ${size.height / 2})` });
    container.appendChild(svg);
    return { svg, x, y, size, xTop, yTop };
  }

  /* series = [{name, color, points:[{x, y}]}] with a crosshair readout. */
  function lines(container, series, options) {
    series = series.filter((s) => s.points.length);
    if (!series.length) return empty(container, "No measurements yet.");
    const f = frame(container, series, options);
    for (const s of series) {
      el("path", { d: s.points.map((p, i) => `${i ? "L" : "M"}${f.x(p.x)},${f.y(p.y)}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2 }, f.svg);
      if (s.points.length < 20) {
        for (const p of s.points) el("circle", { cx: f.x(p.x), cy: f.y(p.y), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 }, f.svg);
      }
    }
    const cross = el("line", { y1: f.size.top, y2: f.size.height - f.size.bottom, class: "axis", visibility: "hidden" }, f.svg);
    const hit = el("rect", { x: f.size.left, y: f.size.top, width: f.size.width - f.size.left - f.size.right, height: f.size.height - f.size.top - f.size.bottom, fill: "transparent" }, f.svg);
    const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
    hit.addEventListener("pointermove", (event) => {
      const bounds = f.svg.getBoundingClientRect();
      const px = ((event.clientX - bounds.left) / bounds.width) * f.size.width;
      const nearest = xs.reduce((a, b) => (Math.abs(f.x(b) - px) < Math.abs(f.x(a) - px) ? b : a));
      cross.setAttribute("x1", f.x(nearest));
      cross.setAttribute("x2", f.x(nearest));
      cross.setAttribute("visibility", "visible");
      const digits = options.digits ?? 2;
      const rows = series.map((s) => {
        const p = s.points.find((q) => q.x === nearest);
        return p ? `${s.name}: ${p.y.toFixed(digits)}` : null;
      }).filter(Boolean);
      const box = tooltip();
      box.textContent = `${options.xLabel}: ${nearest}\n${rows.join("\n")}`;
      box.hidden = false;
      box.style.left = `${Math.min(event.clientX + 14, window.innerWidth - box.offsetWidth - 8)}px`;
      box.style.top = `${event.clientY + 14}px`;
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tooltip().hidden = true; });
  }

  /* series = [{name, color, points:[{x, y, tip, label}]}] */
  function scatter(container, series, options) {
    series = series.filter((s) => s.points.length);
    if (!series.length) return empty(container, "No measurements yet.");
    const f = frame(container, series, options);
    if (options.diagonal) {
      const top = Math.min(f.xTop, f.yTop);
      el("line", { x1: f.x(0), y1: f.y(0), x2: f.x(top), y2: f.y(top), class: "axis", "stroke-dasharray": "4 4" }, f.svg);
    }
    for (const s of series) {
      for (const p of s.points) {
        const dot = el("circle", { cx: f.x(p.x), cy: f.y(p.y), r: options.radius ?? 4, fill: s.color, stroke: "var(--surface)", "stroke-width": options.radius ? 0.5 : 2 }, f.svg);
        if (p.label) text(f.svg, f.x(p.x), f.y(p.y) - 9, p.label, { "text-anchor": "middle", class: "label" });
        hover(dot, p.tip || `${s.name}\n${p.x}, ${p.y}`);
      }
    }
  }

  window.Charts = { bars, lines, scatter, empty };
})();
