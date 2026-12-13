// The page: the board (SVG), the settings, and the game loop. The engines
// run in worker.mjs.

const COLORS = ["Blue", "Red"];
const MODEL_SIZES = [4, 5, 7, 9];  // boards with an AlphaZero model
const SVG_NS = "http://www.w3.org/2000/svg";
const R = 26;                      // hexagon circumradius (SVG units)
const W = Math.sqrt(3) * R;        // hexagon width

const $ = (id) => document.getElementById(id);
const ui = {
  size: $("size"), time: $("time"),
  players: [$("player0"), $("player1")],
  newGame: $("new"), undo: $("undo"), pause: $("pause"),
  board: $("board"), status: $("status"), info: $("info"),
};

// ---- Worker requests --------------------------------------------------------

const worker = new Worker("worker.mjs", { type: "module" });
let nextId = 0;
const pending = new Map();
worker.onmessage = ({ data }) => {
  const { resolve, reject } = pending.get(data.id);
  pending.delete(data.id);
  data.error ? reject(new Error(data.error)) : resolve(data.state);
};
worker.onerror = (e) => showError(e.message || "the engine could not start");
function request(type, args = {}) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, type, ...args });
  });
}

// ---- State ------------------------------------------------------------------

let game = null;      // last state from the worker
let generation = 0;   // incremented by New game: stale answers are ignored
let thinking = false; // an engine is choosing a move
let paused = false;   // engine vs engine games can be paused
let lastInfo = null;  // the last engine move's estimate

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
      if (v === 0) {
        if (playable) {
          hex.addEventListener("click", () => humanPlay(r, c));
          const title = el("title", {}, hex);
          title.textContent = `row ${r}, column ${c}`;
        }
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
              ` in ${(ms / 1000).toFixed(1)} s)`;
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

function render() {
  drawBoard();
  showStatus();
}

// ---- Game loop --------------------------------------------------------------

async function newGame() {
  const gen = ++generation;
  paused = false;
  lastInfo = null;
  thinking = false;
  const n = Number(ui.size.value);
  const azMissing = [0, 1].filter(
      (c) => playerOf(c) === "AlphaZero" && !MODEL_SIZES.includes(n));
  try {
    const s = await request("new", { n });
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
    const s = await request("engine", {
      engine: who,
      timeMs: Number(ui.time.value),
    });
    if (gen !== generation) return;
    thinking = false;
    game = s;
    if (s.move) lastInfo = engineInfo(color, who, s);
    render();
    step();
  } catch (err) {
    if (gen === generation) showError(err.message);
  }
}

async function humanPlay(row, col) {
  if (!humanTurn() || thinking) return;
  const gen = generation;
  const s = await request("play", { row, col });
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
  const s = await request("undo", { count });
  if (gen !== generation) return;
  game = s;
  lastInfo = null;
  render();
  step();
}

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
