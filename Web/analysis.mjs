// The analysis view: what the last engine search looked at (shading of the
// board's cells) and the engines' estimates over the game (a line chart).

const SVG_NS = "http://www.w3.org/2000/svg";
const COLORS = ["Blue", "Red"];
const fmt = (x) => Math.round(x).toLocaleString("en");
const pct = (x) => `${Math.round(100 * x)}%`;

function el(name, attrs, parent) {
  const e = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

/*
 * The cells of one search, for the board's shading: per cell index (row * n +
 * column) { t, text, detail }, t in [0, 1] (darker = more), text a short label
 * for the most important cells (or ""), detail the tooltip's line.
 *  - MCTS, AlphaZero: the share of the simulations given to the move (they
 *    play the most visited), with its estimated chance of winning.
 *  - MC: every move gets about the same number of playouts, so the shading
 *    is its estimated chance of winning (MC plays the best one).
 */
export function searchCells(a) {
  const { cells, who, n } = a;
  const nn = n * n;
  const out = new Map();
  if (!cells) return out;
  const total = cells.visits.reduce((s, v) => s + v, 0);
  if (total <= 0) return out;
  const mc = who === "MC";
  const value = [];
  for (let i = 0; i < nn; ++i) {
    const v = cells.visits[i];
    if (v <= 0) continue;
    const estimate = mc ? cells.score[i] / (cells.score[i] + cells.opponent[i])
                        : cells.score[i] / v;
    value.push({ i, v, share: v / total, estimate });
  }
  if (!value.length) return out;
  const key = (c) => (mc ? c.estimate : c.share);
  const max = Math.max(...value.map(key));
  const min = mc ? Math.min(...value.map(key)) : 0;
  const top = [...value].sort((p, q) => key(q) - key(p)).slice(0, 5);
  for (const c of value) {
    const t = max > min ? (key(c) - min) / (max - min) : 1;
    const label = top.includes(c) && (mc || c.share >= 0.01)
                      ? pct(key(c)) : "";
    const detail = mc
        ? `${pct(c.estimate)} estimated chance of winning ` +
          `(${fmt(c.v)} playouts)`
        : `${pct(c.share)} of the simulations (${fmt(c.v)}), ` +
          `${pct(c.estimate)} estimated chance of winning`;
    out.set(c.i, { t, text: label, detail });
  }
  return out;
}

/*
 * The AlphaZero network's priors for the player to move (view: { prior,
 * winChance }, prior per cell): where the network would play before any
 * search, which is where the search starts looking. Same format as
 * searchCells().
 */
export function networkCells(view, n) {
  const out = new Map();
  const max = Math.max(...view.prior);
  if (!(max > 0)) return out;
  const order = view.prior.map((p, i) => [p, i]).filter(([p]) => p > 0)
                    .sort((a, b) => b[0] - a[0]);
  const top = new Set(order.slice(0, 5).filter(([p]) => p >= 0.01)
                          .map(([, i]) => i));
  for (const [p, i] of order)
    out.set(i, {
      t: p / max,
      text: top.has(i) ? pct(p) : "",
      detail: `network prior ${p < 0.001 ? "< 0.1%"
                               : `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`}`,
    });
  return out;
}

export function networkCaption(view, toMove) {
  const side = COLORS[toMove];
  return `Shading: the AlphaZero network's prior for ${side}, to move: ` +
         `where it would play before any search (darker = more likely). ` +
         `Its estimate of ${side}'s chance of winning: ${pct(view.winChance)}.`;
}

export function searchCaption(a) {
  const side = `${COLORS[a.color]} (${a.who})`;
  const where = `row ${a.move.row}, column ${a.move.col}`;
  if (!a.cells)
    return `${side} played ${where} without searching (a winning move).`;
  return a.who === "MC"
      ? `Shading: ${side}'s estimate of each move before playing ${where}, ` +
        `from ${fmt(a.simulations)} playouts (darker = better for ${side}).`
      : `Shading: ${side}'s search before playing ${where}: the share of its ` +
        `${fmt(a.simulations)} simulations given to each move (darker = more).`;
}

/*
 * Blue's chance of winning over the game, as estimated by the engines after
 * each of their moves (a Red engine's estimate p is 1 - p for Blue).
 * estimates: [{ move (1-based), color, who, winChance }]; total: moves played.
 */
export function drawEstimates(svg, tooltip, estimates, total) {
  svg.replaceChildren();
  const W = 640, H = 190;
  const m = { left: 46, right: 14, top: 12, bottom: 34 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const xMax = Math.max(total, 10);
  const x = (k) => m.left + (W - m.left - m.right) * (k - 1) / (xMax - 1);
  const y = (p) => m.top + (H - m.top - m.bottom) * (1 - p);
  const points = estimates.map((e) => ({
    ...e, blue: e.color === 0 ? e.winChance : 1 - e.winChance,
  }));

  // Grid and axes (recessive)
  const grid = el("g", { class: "chart-grid" }, svg);
  for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", { x1: m.left, x2: W - m.right, y1: y(p), y2: y(p),
                 class: p === 0.5 ? "mid" : "" }, grid);
    el("text", { x: m.left - 8, y: y(p), class: "tick y" }, grid)
        .textContent = pct(p);
  }
  const step = xMax <= 20 ? 2 : xMax <= 50 ? 5 : 10;
  for (let k = 1; k <= xMax; ++k)
    if (k === 1 || k % step === 0)
      el("text", { x: x(k), y: H - m.bottom + 16, class: "tick x" }, grid)
          .textContent = k;
  el("text", { x: (m.left + W - m.right) / 2, y: H - 3, class: "axis-title" },
     grid).textContent = "Move";

  if (!points.length) return;
  // One line per side: Blue's engine and Red's engine are two estimators,
  // which often disagree
  for (const color of [0, 1]) {
    const own = points.filter((p) => p.color === color);
    if (own.length < 2) continue;
    el("polyline", {
      points: own.map((p) => `${x(p.move)},${y(p.blue)}`).join(" "),
      class: `chart-line ${color === 0 ? "blue" : "red"}`,
    }, svg);
  }
  for (const p of points)
    el("circle", { cx: x(p.move), cy: y(p.blue), r: 4.5,
                   class: `chart-dot ${p.color === 0 ? "blue" : "red"}` }, svg);

  // Hover: a crosshair snapping to the nearest move with an estimate
  const cross = el("line", { y1: m.top, y2: H - m.bottom, class: "crosshair",
                             visibility: "hidden" }, svg);
  const hit = el("rect", { x: m.left - 10, y: 0, width: W - m.left - m.right + 20,
                           height: H, fill: "transparent" }, svg);
  const show = (event) => {
    const box = svg.getBoundingClientRect();
    const px = (event.clientX - box.left) * W / box.width;
    let best = points[0];
    for (const p of points)
      if (Math.abs(x(p.move) - px) < Math.abs(x(best.move) - px)) best = p;
    cross.setAttribute("x1", x(best.move));
    cross.setAttribute("x2", x(best.move));
    cross.setAttribute("visibility", "visible");
    // Both engines' latest estimates at that move
    const lines = [];
    for (const color of [0, 1]) {
      const own = points.filter((p) => p.color === color &&
                                       p.move <= best.move).at(-1);
      if (own)
        lines.push(`${COLORS[color]} (${own.who}), move ${own.move}: ` +
                   `Blue ${pct(own.blue)}`);
    }
    showTooltip(tooltip, event,
                `Blue ${pct(best.blue)} · Red ${pct(1 - best.blue)}`,
                lines.join(" · "));
  };
  hit.addEventListener("pointermove", show);
  hit.addEventListener("pointerleave", () => {
    cross.setAttribute("visibility", "hidden");
    hideTooltip(tooltip);
  });
}

// The same estimates as a table (for reading without hovering)
export function fillTable(tbody, estimates) {
  tbody.replaceChildren();
  for (const e of estimates) {
    const blue = e.color === 0 ? e.winChance : 1 - e.winChance;
    const tr = document.createElement("tr");
    for (const text of [e.move, `${COLORS[e.color]} (${e.who})`, pct(blue),
                        pct(1 - blue)]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

// One tooltip for the board and the chart: a value line and a detail line
export function showTooltip(tooltip, event, value, detail) {
  const [v, d] = tooltip.children;
  v.textContent = value;
  d.textContent = detail;
  tooltip.hidden = false;
  const pad = 14;
  const w = tooltip.offsetWidth, h = tooltip.offsetHeight;
  let left = event.clientX + pad, top = event.clientY + pad;
  if (left + w > window.innerWidth - 4) left = event.clientX - w - pad;
  if (top + h > window.innerHeight - 4) top = event.clientY - h - pad;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

export function hideTooltip(tooltip) {
  tooltip.hidden = true;
}
