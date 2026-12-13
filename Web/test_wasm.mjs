// Test of the WebAssembly build: node Web/test_wasm.mjs hex.wasm [Models]
// Plays games with every engine and checks the rules (alternating colours,
// a single winner, a connected winning path, undo).
import { readFileSync, existsSync } from "node:fs";
import { loadHexEngine } from "./hex_engine.mjs";

const wasmFile = process.argv[2] ?? "Web/site/hex.wasm";
const modelDir = process.argv[3] ?? "Models";
let failures = 0;
const check = (ok, what) => {
  if (!ok) { ++failures; console.log("FAILED: " + what); }
};

const hex = await loadHexEngine(readFileSync(wasmFile), () => {});

// Rules
check(hex.newGame(5), "new 5x5 game");
check(!hex.newGame(2), "2x2 refused");
hex.newGame(5);
check(hex.toMove() === 0, "Blue starts");
check(hex.play(2, 2), "play (2,2)");
check(!hex.play(2, 2), "occupied cell refused");
check(!hex.play(5, 0), "outside the board refused");
check(hex.toMove() === 1, "then Red");
check(hex.cells()[2][2] === 1, "Blue stone at (2,2)");
check(hex.undo(1) === 0 && hex.cells()[2][2] === 0, "undo");

// Neighbours of a cell on the board (same as the terminal game's)
const neighbours = (n, r, c) =>
    [[-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0]]
        .map(([dr, dc]) => [r + dr, c + dc])
        .filter(([a, b]) => a >= 0 && b >= 0 && a < n && b < n);

// The winner's path must be connected and join its two sides
function checkPath(n, winner, cells, label) {
  const stone = winner + 1;
  const onPath = [];
  for (let r = 0; r < n; ++r)
    for (let c = 0; c < n; ++c)
      if (cells[r][c] & 4) {
        check((cells[r][c] & 3) === stone, `${label}: path in winner colour`);
        onPath.push([r, c]);
      }
  check(onPath.length >= n, `${label}: path long enough`);
  // Blue (0) joins the west and east sides (columns), Red rows... checked
  // both ways: the path must touch two opposite sides
  const rows = onPath.map(([r]) => r), cols = onPath.map(([, c]) => c);
  const spans = (Math.min(...rows) === 0 && Math.max(...rows) === n - 1) ||
                (Math.min(...cols) === 0 && Math.max(...cols) === n - 1);
  check(spans, `${label}: path joins two opposite sides`);
  const key = ([r, c]) => r * n + c;
  const set = new Set(onPath.map(key));
  const seen = new Set([key(onPath[0])]);
  const todo = [onPath[0]];
  while (todo.length) {
    const [r, c] = todo.pop();
    for (const nb of neighbours(n, r, c))
      if (set.has(key(nb)) && !seen.has(key(nb))) {
        seen.add(key(nb));
        todo.push(nb);
      }
  }
  check(seen.size === set.size, `${label}: path connected`);
}

function playGame(n, blue, red, timeMs, label) {
  hex.newGame(n);
  const t0 = performance.now();
  let moves = 0;
  while (hex.winner() < 0 && moves <= n * n) {
    const player = hex.toMove();
    const m = hex.engineMove(player === 0 ? blue : red, timeMs);
    check(m !== null, `${label}: engine move`);
    if (m === null) return;
    ++moves;
  }
  const w = hex.winner();
  check(w === 0 || w === 1, `${label}: a winner`);
  check(hex.moves().length === moves, `${label}: moves recorded`);
  checkPath(n, w, hex.cells(), label);
  const info = hex.lastInfo();
  console.log(`${label}: ${["Blue", "Red"][w]} wins in ${moves} moves ` +
              `(${Math.round(performance.now() - t0)} ms; last move ` +
              `${info.simulations} simulations)`);
}

const names = ["Dummy", "MC", "MCTS", "AlphaZero"];
playGame(7, 0, 0, 1, "Dummy vs Dummy 7x7");
playGame(5, 1, 2, 50, "MC vs MCTS 5x5");
playGame(7, 2, 1, 50, "MCTS vs MC 7x7");
check(hex.engineMove(3, 50) === null || hex.winner() >= 0,
      "AlphaZero without a model");

for (const n of [5, 7, 9]) {
  const file = `${modelDir}/alphazero_${n}x${n}.bin`;
  if (!existsSync(file)) continue;
  check(hex.loadModel(readFileSync(file)) === n, `load ${file}`);
  check(hex.hasModel(n), `model ${n}x${n} loaded`);
  playGame(n, 3, 2, 100, `AlphaZero vs MCTS ${n}x${n}`);
  const info = hex.lastInfo();
  check(info.winChance >= 0 && info.winChance <= 1, "AlphaZero estimate");
}
// Search without playing, with statistics per cell for every searching
// engine (the page adds them up over its workers)
for (const [engine, name] of [[1, "MC"], [2, "MCTS"], [3, "AlphaZero"]]) {
  hex.newGame(5);
  hex.play(2, 2);
  const { move, info } = hex.search(engine, 100);
  check(move !== null && hex.moves().length === 1, `${name}: search only`);
  const c = info.cells;
  check(c !== null && c.visits.length === 25, `${name}: cell statistics`);
  if (!c) continue;
  check(c.visits[2 * 5 + 2] === 0, `${name}: no visits on an occupied cell`);
  const best = c.visits.indexOf(Math.max(...c.visits));
  if (name !== "MC")
    check(best === move.row * 5 + move.col, `${name}: move = most visited`);
  const total = c.visits.reduce((a, b) => a + b, 0);
  check(total > 0, `${name}: visits`);
  check(c.score.every((v, i) => v >= 0 && (name === "MC" || v <= c.visits[i] + 1e-9)),
        `${name}: scores`);
}
// A lost position for AlphaZero (Red): every move looks lost and gets about
// the same visits. Among the most visited, it must choose the best value,
// not the first cell (it used to fill row 0 from left to right)
if (existsSync(`${modelDir}/alphazero_7x7.bin`)) {
  hex.loadModel(readFileSync(`${modelDir}/alphazero_7x7.bin`));
  hex.newGame(7);
  for (const [r, c] of [[3, 3], [0, 0], [3, 4], [6, 6], [4, 2], [0, 6], [2, 5]])
    hex.play(r, c);
  const { move, info } = hex.search(3, 200);
  const v = info.cells.visits, sc = info.cells.score;
  const max = Math.max(...v);
  let bestMean = -1;
  for (let i = 0; i < 49; ++i)
    if (v[i] === max) bestMean = Math.max(bestMean, sc[i] / v[i]);
  const m = move.row * 7 + move.col;
  check(info.winChance < 0.1, "AlphaZero sees the position as lost");
  check(v[m] === max && sc[m] / v[m] === bestMean,
        "AlphaZero, lost: most visited move with the best value");
}
// The network's view: priors of the player to move on the free cells only,
// summing to 1, and a chance of winning
if (existsSync(`${modelDir}/alphazero_7x7.bin`)) {
  hex.newGame(7);
  hex.play(3, 3);
  const view = hex.networkView();  // Red to move (model loaded above)
  check(view !== null && view.prior.length === 49, "network view");
  const sum = view.prior.reduce((a, b) => a + b, 0);
  check(Math.abs(sum - 1) < 1e-6, "network priors sum to 1");
  check(view.prior[3 * 7 + 3] === 0, "no prior on an occupied cell");
  check(view.winChance >= 0 && view.winChance <= 1, "network estimate");
  hex.newGame(6);
  check(hex.networkView() === null, "no network view without a model");
}
hex.newGame(3);
hex.play(0, 0); hex.play(1, 0); hex.play(0, 1); hex.play(2, 0);
const forced = hex.search(2, 100);  // Blue wins at (0, 2)
check(forced.move && forced.move.row === 0 && forced.move.col === 2 &&
      forced.info.cells === null, "MCTS: immediately winning move, no search");
check(hex.loadModel(new TextEncoder().encode("not a model")) === 0,
      "invalid model refused");

console.log(failures ? `${failures} FAILED` : "ALL PASSED");
process.exit(failures ? 1 : 0);
