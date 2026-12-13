// The page: the board (SVG), the settings, and the game loop. The engines
// run in worker.mjs.

const COLORS = ["Blue", "Red"];
const MODEL_SIZES = [4, 5, 7, 9];  // boards with an AlphaZero model
const SVG_NS = "http://www.w3.org/2000/svg";
const R = 26;                      // hexagon circumradius (SVG units)
const W = Math.sqrt(3) * R;        // hexagon width

const $ = (id) => document.getElementById(id);
const ui = {
  size: $("size"), time: $("time"), cores: $("cores"),
  players: [$("player0"), $("player1")],
  newGame: $("new"), undo: $("undo"), pause: $("pause"),
  board: $("board"), status: $("status"), info: $("info"),
  analysis: $("analysis"), analysisPanel: $("analysis-panel"),
  caption: $("caption"), chart: $("chart"), table: $("estimates-table"),
  tooltip: $("tooltip"),
};

import { searchCells, searchCaption, networkCells, networkCaption,
         drawEstimates, fillTable, showTooltip,
         hideTooltip } from "./analysis.mjs";

// ---- Workers ----------------------------------------------------------------
// One worker per core, each with its own copy of the game: they all play the
// same moves, and for an engine move they all search the same position
// independently; their statistics are then added up (as the C++ engines do
// with their threads), which multiplies the number of simulations.

const MAX_CORES = Math.max(1, Math.min(16, navigator.hardwareConcurrency || 1));
let pool = [];
let nextId = 0;

function makeWorker() {
  const worker = new Worker("worker.mjs", { type: "module" });
  const pending = new Map();
  worker.onmessage = ({ data }) => {
    const { resolve, reject } = pending.get(data.id);
    pending.delete(data.id);
    data.error ? reject(new Error(data.error)) : resolve(data.state);
  };
  worker.onerror = (e) => showError(e.message || "the engine could not start");
  return {
    request(type, args = {}) {
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, type, ...args });
      });
    },
    terminate: () => worker.terminate(),
  };
}

// The same request to every worker; the answer of the first one
async function broadcast(type, args) {
  const answers = await Promise.all(pool.map((w) => w.request(type, args)));
  return answers[0];
}

// Workers for 'cores' cores, all with the current game
async function resizePool(cores) {
  while (pool.length > cores) pool.pop().terminate();
  const added = [];
  while (pool.length < cores) {
    const w = makeWorker();
    pool.push(w);
    added.push(w);
  }
  if (game && added.length) {
    for (const w of added) {
      await w.request("new", { n: game.n });
      for (const m of game.moves) await w.request("play", m);
    }
  }
}

// Adds up the workers' searches and chooses the move: the most visited
// (MCTS, AlphaZero) or the best estimate (MC). A worker that did not search
// (an immediately winning move, Dummy) gives the move.
function mergeSearches(results, engine, n) {
  const direct = results.find((r) => r.move && !r.info.cells);
  if (direct) return { move: direct.move, info: { ...direct.info } };
  const nn = n * n;
  const visits = new Array(nn).fill(0);
  const score = new Array(nn).fill(0);
  const opponent = new Array(nn).fill(0);
  let simulations = 0;
  for (const r of results) {
    if (!r.info.cells) continue;
    simulations += r.info.simulations;
    for (let i = 0; i < nn; ++i) {
      visits[i] += r.info.cells.visits[i];
      score[i] += r.info.cells.score[i];
      opponent[i] += r.info.cells.opponent[i];
    }
  }
  let best = -1, winChance = -1;
  if (engine === "MC") {
    // Estimate: the player's path quality against the opponent's
    let bestP = -1;
    for (let i = 0; i < nn; ++i) {
      const total = score[i] + opponent[i];
      if (visits[i] > 0 && total > 0 && score[i] / total > bestP) {
        bestP = score[i] / total;
        best = i;
      }
    }
    winChance = bestP;
  } else {
    // The most visited move, ties broken by the mean score. Ties are common
    // when the engine sees itself lost: every move then has the same few
    // visits, and the score keeps it playing the move that resists best
    // instead of the first free cell
    const mean = (i) => score[i] / visits[i];
    for (let i = 0; i < nn; ++i)
      if (visits[i] > 0 &&
          (best < 0 || visits[i] > visits[best] ||
           (visits[i] === visits[best] && mean(i) > mean(best))))
        best = i;
    const total = visits.reduce((a, b) => a + b, 0);
    winChance = total > 0 ? score.reduce((a, b) => a + b, 0) / total : -1;
  }
  if (best < 0) return { move: results[0].move, info: { ...results[0].info } };
  return {
    move: { row: Math.floor(best / n), col: best % n },
    info: { winChance, simulations, cells: { visits, score, opponent } },
  };
}

// ---- State ------------------------------------------------------------------

let game = null;      // last state from the worker
let generation = 0;   // incremented by New game: stale answers are ignored
let thinking = false; // an engine is choosing a move
let paused = false;   // engine vs engine games can be paused
let lastInfo = null;  // the last engine move's estimate
let lastSearch = null; // the last engine search, for the analysis view
let estimates = [];    // the engines' estimates: { move, color, who, winChance }

const playerOf = (color) => ui.players[color].value;
const isHuman = (color) => playerOf(color) === "Human";
const humanTurn = () => game && game.winner < 0 && isHuman(game.toMove);
const enginesOnly = () => !isHuman(0) && !isHuman(1);

// ---- Board drawing ----------------------------------------------------------

const MARGIN_X = 1.4 * W, MARGIN_Y = 2 * R;  // room for the coordinates
const center = (n, r, c) =>
    [W * (c + r / 2) + MARGIN_X, 1.5 * R * r + MARGIN_Y];
const corner = (x, y, k) => {
  const a = (Math.PI / 180) * (60 * k - 90);   // k = 0: top vertex
  return [x + R * Math.cos(a), y + R * Math.sin(a)];
};

function el(name, attrs, parent) {
  const e = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function drawBoard() {
  const n = game.n;
  const svg = ui.board;
  svg.replaceChildren();
  const width = W * 1.5 * (n - 1) + 2 * MARGIN_X;
  const height = 1.5 * R * (n - 1) + 2 * MARGIN_Y;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.style.maxWidth = `${Math.min(900, width * 1.25)}px`;

  // The sides to join: Blue West (column 0) and East, Red North (row 0) and
  // South; each segment goes from vertex k to k + 1
  const sides = el("g", {}, svg);
  const edge = (color, r, c, k) => {
    const [x, y] = center(n, r, c);
    const [x1, y1] = corner(x, y, k), [x2, y2] = corner(x, y, k + 1);
    el("line", { x1, y1, x2, y2, class: `edge ${color}` }, sides);
  };
  for (let i = 0; i < n; ++i) {
    edge("blue", i, 0, 3); edge("blue", i, 0, 4);          // West
    edge("blue", i, n - 1, 0); edge("blue", i, n - 1, 1);  // East
    edge("red", 0, i, 5); edge("red", 0, i, 0);            // North
    edge("red", n - 1, i, 2); edge("red", n - 1, i, 3);    // South
  }

  const playable = humanTurn() && !thinking;
  const last = game.moves.at(-1);
  const { shading, shadeColor, played: playedMove } = currentShading();
  const cells = el("g", {}, svg);
  for (let r = 0; r < n; ++r)
    for (let c = 0; c < n; ++c) {
      const [x, y] = center(n, r, c);
      const points = [0, 1, 2, 3, 4, 5].map((k) => corner(x, y, k).join(","));
      const v = game.cells[r][c];
      const hex = el("polygon", {
        points: points.join(" "),
        class: "hex" + (playable && v === 0 ? " playable" : ""),
      }, cells);
      const shade = shading.get(r * n + c);
      if (shade) {
        el("polygon", {
          points: points.join(" "),
          class: `shade ${shadeColor}`,
          "fill-opacity": (0.05 + 0.85 * shade.t).toFixed(3),
        }, cells);
      }
      if (shade || (playable && v === 0)) {
        const where = `row ${r}, column ${c}`;
        const played = playedMove && playedMove.row === r &&
                       playedMove.col === c;
        hex.addEventListener("pointermove", (event) => {
          if (shade)
            showTooltip(ui.tooltip, event, shade.detail,
                        where + (played ? " (played)" : ""));
          else
            showTooltip(ui.tooltip, event, where, "");
        });
        hex.addEventListener("pointerleave", () => hideTooltip(ui.tooltip));
      }
      if (v === 0) {
        if (playable) hex.addEventListener("click", () => humanPlay(r, c));
        if (shade && shade.text)
          el("text", {
            x, y, class: "shade-label" + (shade.t > 0.55 ? " on-dark" : ""),
          }, cells).textContent = shade.text;
        continue;
      }
      const color = (v & 3) === 1 ? "blue" : "red";
      el("circle", { cx: x, cy: y, r: R * 0.68, class: `stone ${color}` },
         cells);
      if (v & 4) el("circle", { cx: x, cy: y, r: R * 0.68, class: "path" },
                    cells);
      if (last && last.row === r && last.col === c)
        el("circle", { cx: x, cy: y, r: R * 0.15, class: "last" }, cells);
    }

  // Coordinates, as in the terminal: rows (Blue's sides) and columns (Red's)
  const labels = el("g", {}, svg);
  const label = (text, x, y, color) => {
    el("text", { x, y, class: `label ${color}` }, labels).textContent = text;
  };
  for (let i = 0; i < n; ++i) {
    let [x, y] = center(n, i, 0);
    label(i, x - W * 0.95, y, "blue");
    [x, y] = center(n, i, n - 1);
    label(i, x + W * 0.95, y, "blue");
    [x, y] = center(n, 0, i);
    label(i, x, y - R * 1.45, "red");
    [x, y] = center(n, n - 1, i);
    label(i, x, y + R * 1.45, "red");
  }
}

// ---- Status -----------------------------------------------------------------

function describe(color) {
  const who = playerOf(color);
  return who === "Human"
      ? (isHuman(1 - color) ? COLORS[color] : `You (${COLORS[color]})`)
      : `${COLORS[color]} (${who})`;
}

function showStatus() {
  ui.status.classList.toggle("thinking", thinking);
  if (game.winner >= 0) {
    const w = game.winner;
    ui.status.textContent = isHuman(w) && !isHuman(1 - w)
        ? "You win!"
        : `${describe(w)} wins!`;
    ui.status.style.color = w === 0 ? "var(--blue)" : "var(--red)";
  } else {
    const c = game.toMove;
    ui.status.style.color = c === 0 ? "var(--blue)" : "var(--red)";
    ui.status.textContent = thinking
        ? `${describe(c)} is thinking`
        : isHuman(c)
            ? (isHuman(1 - c) ? `${COLORS[c]} to play`
                              : `Your move (${COLORS[c]})`)
            : paused ? `Paused: ${describe(c)} to play`
                     : `${describe(c)} to play`;
  }
  ui.info.textContent = lastInfo ?? "";
  ui.undo.disabled = thinking || game.moves.length === 0;
  ui.cores.disabled = thinking;
  ui.pause.hidden = !enginesOnly();
  ui.pause.textContent = paused ? "Resume" : "Pause";
  ui.pause.disabled = game.winner >= 0;
}

function engineInfo(color, who, s) {
  const m = s.move;
  let text = `${COLORS[color]} (${who}) played row ${m.row}, column ${m.col}`;
  const { winChance, simulations, ms } = s.info;
  if (who !== "Dummy" && winChance >= 0) {
    text += ` and estimates its chance of winning at ` +
            `${Math.round(100 * winChance)}%`;
    if (simulations > 0)
      text += ` (${Math.round(simulations).toLocaleString("en")} ` +
              `${who === "MC" ? "playouts" : "simulations"}` +
              ` in ${(ms / 1000).toFixed(1)} s` +
              (s.info.cores > 1 ? ` on ${s.info.cores} cores)` : ")");
    else
      text += " (a winning move)";
  }
  return text + ".";
}

function showError(message) {
  thinking = false;
  ui.status.classList.remove("thinking");
  ui.status.style.color = "var(--ink)";
  ui.status.textContent = "Error: " + message;
}

// The analysis mode: "off", "search" (the last engine search) or "network"
// (the AlphaZero network's priors for the player to move)
const analysisMode = () => ui.analysis.value;

// The network's view of the current position, fetched from the first worker
// once per position (key: generation and number of moves)
let network = { key: null, view: null };
const positionKey = () => `${generation}:${game.moves.length}`;

function requestNetworkView() {
  if (analysisMode() !== "network" || thinking || game.winner >= 0 ||
      !MODEL_SIZES.includes(game.n) || network.key === positionKey())
    return;
  const key = positionKey();
  network = { key, view: null };
  pool[0].request("network").then((view) => {
    if (network.key !== key) return;
    network.view = view;
    render();
  }).catch(() => {});
}

// What the board's shading shows now
function currentShading() {
  const none = { shading: new Map(), shadeColor: "", played: null,
                 caption: "" };
  const mode = analysisMode();
  if (mode === "search") {
    if (lastSearch && lastSearch.moveCount === game.moves.length)
      return { shading: searchCells(lastSearch),
               shadeColor: lastSearch.color === 0 ? "blue" : "red",
               played: lastSearch.move, caption: searchCaption(lastSearch) };
    return { ...none,
             caption: estimates.length
                 ? "The shading shows an engine's search right after its move."
                 : "Let an engine play to see its search and its estimates." };
  }
  if (mode === "network") {
    if (game.winner >= 0) return { ...none, caption: "The game is over." };
    if (!MODEL_SIZES.includes(game.n))
      return { ...none,
               caption: `No AlphaZero network for ${game.n}x${game.n} ` +
                        `(boards ${MODEL_SIZES.join(", ")} only).` };
    if (network.key === positionKey() && network.view)
      return { shading: networkCells(network.view, game.n),
               shadeColor: game.toMove === 0 ? "blue" : "red", played: null,
               caption: networkCaption(network.view, game.toMove) };
    return { ...none, caption: thinking ? "" : "Asking the network..." };
  }
  return none;
}

function showAnalysis() {
  const mode = analysisMode();
  ui.analysisPanel.hidden = mode === "off";
  if (mode === "off") return;
  ui.caption.textContent = currentShading().caption;
  drawEstimates(ui.chart, ui.tooltip, estimates, game.moves.length);
  fillTable(ui.table, estimates);
}

function render() {
  hideTooltip(ui.tooltip);
  requestNetworkView();
  drawBoard();
  showStatus();
  showAnalysis();
}

// ---- Game loop --------------------------------------------------------------

async function newGame() {
  const gen = ++generation;
  paused = false;
  lastInfo = null;
  lastSearch = null;
  estimates = [];
  thinking = false;
  const n = Number(ui.size.value);
  const azMissing = [0, 1].filter(
      (c) => playerOf(c) === "AlphaZero" && !MODEL_SIZES.includes(n));
  try {
    await resizePool(Number(ui.cores.value));
    const s = await broadcast("new", { n });
    if (gen !== generation) return;
    game = s;
    render();
    if (azMissing.length) {
      lastInfo = `AlphaZero has a trained network for boards ` +
                 `${MODEL_SIZES.join(", ")} only: choose one of these ` +
                 `sizes or another player.`;
      paused = true;
      showStatus();
      return;
    }
    step();
  } catch (err) {
    showError(err.message);
  }
}

// Let the engine play if it is its turn
async function step() {
  if (!game || game.winner >= 0 || thinking || paused) return;
  const color = game.toMove;
  if (isHuman(color)) return;
  const gen = generation;
  const who = playerOf(color);
  thinking = true;
  render();
  // Engines against each other: a short pause between moves to follow them
  if (enginesOnly()) await new Promise((ok) => setTimeout(ok, 250));
  try {
    // Dummy does not search: one worker is enough
    const workers = who === "Dummy" ? pool.slice(0, 1) : pool;
    const t0 = performance.now();
    const results = await Promise.all(workers.map((w) => w.request("search", {
      engine: who,
      timeMs: Number(ui.time.value),
    })));
    if (gen !== generation) return;
    const { move, info } = mergeSearches(results, who, game.n);
    if (!move) throw new Error(`${who} found no move`);
    const s = await broadcast("play", move);
    if (gen !== generation) return;
    if (!s.played) throw new Error(`${who} chose an occupied cell`);
    thinking = false;
    game = s;
    lastSearch = { moveCount: s.moves.length, color, who, n: s.n, move,
                   cells: info.cells, simulations: info.simulations };
    if (who !== "Dummy" && info.winChance >= 0)
      estimates.push({ move: s.moves.length, color, who,
                       winChance: info.winChance });
    lastInfo = engineInfo(color, who, {
      move,
      info: { ...info, ms: performance.now() - t0, cores: workers.length },
    });
    render();
    step();
  } catch (err) {
    if (gen === generation) showError(err.message);
  }
}

async function humanPlay(row, col) {
  if (!humanTurn() || thinking) return;
  const gen = generation;
  const s = await broadcast("play", { row, col });
  if (gen !== generation || !s.played) return;
  game = s;
  render();
  step();
}

async function undo() {
  if (thinking || !game || game.moves.length === 0) return;
  // Back to the last position where a human was to move (one move when
  // engines play each other, and then pause)
  const len = game.moves.length;
  let count = 1;
  if (enginesOnly()) {
    paused = true;
  } else {
    while (count < len && !isHuman((len - count) % 2)) ++count;
  }
  const gen = generation;
  const s = await broadcast("undo", { count });
  if (gen !== generation) return;
  game = s;
  lastInfo = null;
  estimates = estimates.filter((e) => e.move <= game.moves.length);
  render();
  step();
}

// Cores: 1 to all of them (default: all, up to 8)
for (let c = 1; c <= MAX_CORES; ++c) {
  const option = new Option(String(c), String(c));
  option.selected = c === Math.min(8, MAX_CORES);
  ui.cores.add(option);
}
ui.cores.addEventListener("change", async () => {
  if (thinking) return;
  await resizePool(Number(ui.cores.value));
  render();
});

ui.analysis.addEventListener("change", () => {
  try { localStorage.setItem("hex-analysis", ui.analysis.value); }
  catch { /* no storage: the setting is not remembered */ }
  if (game) render();
});
try {
  const saved = localStorage.getItem("hex-analysis");
  if (["off", "search", "network"].includes(saved)) ui.analysis.value = saved;
} catch { /* no storage */ }

ui.newGame.addEventListener("click", newGame);
ui.size.addEventListener("change", newGame);
ui.undo.addEventListener("click", undo);
ui.pause.addEventListener("click", () => {
  paused = !paused;
  render();
  step();
});
for (const select of ui.players)
  select.addEventListener("change", () => {
    // A player change applies at once: let the new engine play, or wait for
    // the human
    const n = game?.n;
    if (select.value === "AlphaZero" && n && !MODEL_SIZES.includes(n)) {
      lastInfo = `AlphaZero has a trained network for boards ` +
                 `${MODEL_SIZES.join(", ")} only.`;
      select.value = "MCTS";
    }
    if (game) {
      paused = false;
      render();
      step();
    }
  });

newGame();
