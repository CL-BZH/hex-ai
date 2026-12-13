// Runs the Hex engines (hex.wasm) away from the page, so that the page stays
// responsive while an engine thinks. Each message { id, type, ... } is
// answered with { id, state } (or { id, error }).
import { loadHexEngine } from "./hex_engine.mjs";

let hex = null;
const ready = (async () => {
  const response = await fetch("hex.wasm");
  hex = await loadHexEngine(await response.arrayBuffer(),
                            (line) => console.log("[hex] " + line));
})();

// AlphaZero model of an n x n board: fetched the first time it is needed
async function ensureModel(n) {
  if (hex.hasModel(n)) return true;
  const response = await fetch(`models/alphazero_${n}x${n}.bin`);
  if (!response.ok) return false;
  return hex.loadModel(await response.arrayBuffer()) === n;
}

function state(extra = {}) {
  return {
    n: hex.size(),
    cells: hex.cells(),
    toMove: hex.toMove(),
    winner: hex.winner(),
    moves: hex.moves(),
    ...extra,
  };
}

const ENGINES = { Dummy: 0, MC: 1, MCTS: 2, AlphaZero: 3 };

async function handle(msg) {
  await ready;
  switch (msg.type) {
    case "new":
      if (!hex.newGame(msg.n)) throw new Error(`Invalid board size ${msg.n}`);
      return state();
    case "play":
      return state({ played: hex.play(msg.row, msg.col) });
    case "engine": {
      const engine = ENGINES[msg.engine];
      if (engine === undefined) throw new Error(`Unknown engine ${msg.engine}`);
      if (engine === 3 && !(await ensureModel(hex.size())))
        throw new Error(`No AlphaZero model for ${hex.size()}x${hex.size()}`);
      const t0 = performance.now();
      const move = hex.engineMove(engine, msg.timeMs);
      return state({
        move,
        info: { ...hex.lastInfo(), ms: performance.now() - t0 },
      });
    }
    // Search only (several workers search at once, see app.mjs)
    case "search": {
      const engine = ENGINES[msg.engine];
      if (engine === undefined) throw new Error(`Unknown engine ${msg.engine}`);
      if (engine === 3 && !(await ensureModel(hex.size())))
        throw new Error(`No AlphaZero model for ${hex.size()}x${hex.size()}`);
      return hex.search(engine, msg.timeMs);
    }
    // The AlphaZero network's view of the position (null without a model)
    case "network": {
      const n = hex.size();
      if (!(await ensureModel(n))) return null;
      return hex.networkView();
    }
    case "undo":
      hex.undo(msg.count);
      return state();
    case "state":
      return state();
    default:
      throw new Error(`Unknown request ${msg.type}`);
  }
}

// One request at a time, in order
let queue = Promise.resolve();
self.onmessage = (event) => {
  const msg = event.data;
  queue = queue.then(async () => {
    try {
      self.postMessage({ id: msg.id, state: await handle(msg) });
    } catch (err) {
      self.postMessage({ id: msg.id, error: String(err.message ?? err) });
    }
  });
};
