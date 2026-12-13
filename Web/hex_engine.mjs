// The Hex engines compiled to WebAssembly (hex.wasm, built by Web/build.sh),
// with the few system functions (WASI) they use: printing, the clock,
// random numbers. Works in a browser (in the Web Worker worker.mjs) and in
// Node (Web/test_wasm.mjs).

const ERRNO_SUCCESS = 0;
const ERRNO_BADF = 8;
const ERRNO_NOSYS = 52;

export class HexEngineExit extends Error {}

export async function loadHexEngine(wasmBytes, log = console.log)
{
  let memory = null;
  const view = () => new DataView(memory.buffer);
  const bytes = () => new Uint8Array(memory.buffer);
  const decoder = new TextDecoder();
  const lines = ["", "", ""];  // pending text of stdout and stderr

  const wasi = {
    // Output: stdout and stderr, line by line, to the console
    fd_write(fd, iovs, iovs_len, nwritten) {
      if (fd !== 1 && fd !== 2) return ERRNO_BADF;
      let total = 0;
      for (let i = 0; i < iovs_len; ++i) {
        const ptr = view().getUint32(iovs + 8 * i, true);
        const len = view().getUint32(iovs + 8 * i + 4, true);
        lines[fd] += decoder.decode(bytes().subarray(ptr, ptr + len));
        total += len;
      }
      const parts = lines[fd].split("\n");
      lines[fd] = parts.pop();
      for (const line of parts) log(line);
      view().setUint32(nwritten, total, true);
      return ERRNO_SUCCESS;
    },
    fd_read: () => ERRNO_BADF,
    fd_close: () => ERRNO_BADF,
    fd_seek: () => ERRNO_BADF,
    fd_fdstat_get(fd, stat) {
      if (fd > 2) return ERRNO_BADF;
      // A character device, no rights restrictions
      const v = view();
      v.setUint8(stat, 2);
      v.setUint16(stat + 2, 0, true);
      v.setBigUint64(stat + 8, 0xffffffffffffffffn, true);
      v.setBigUint64(stat + 16, 0xffffffffffffffffn, true);
      return ERRNO_SUCCESS;
    },
    environ_sizes_get(count, size) {
      view().setUint32(count, 0, true);
      view().setUint32(size, 0, true);
      return ERRNO_SUCCESS;
    },
    environ_get: () => ERRNO_SUCCESS,
    // Nanoseconds: wall clock (id 0) or monotonic clock (others)
    clock_time_get(id, precision, time) {
      const ms = id === 0 ? Date.now() : performance.now();
      view().setBigUint64(time, BigInt(Math.round(ms * 1e6)), true);
      return ERRNO_SUCCESS;
    },
    random_get(buf, len) {
      // getRandomValues fills at most 65536 bytes at a time
      for (let off = 0; off < len; off += 65536)
        crypto.getRandomValues(
            bytes().subarray(buf + off, buf + Math.min(len, off + 65536)));
      return ERRNO_SUCCESS;
    },
    proc_exit(code) {
      for (const fd of [1, 2])
        if (lines[fd]) log(lines[fd]);
      throw new HexEngineExit(`Hex engine stopped (exit code ${code})`);
    },
  };
  // Any other system function: not available
  const imports = {
    wasi_snapshot_preview1: new Proxy(wasi, {
      get: (target, name) => target[name] ?? (() => ERRNO_NOSYS),
    }),
  };

  const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
  const e = instance.exports;
  memory = e.memory;
  e._initialize();

  return {
    exports: e,
    newGame: (n) => e.hex_new_game(n) === 1,
    play: (row, col) => e.hex_play(row, col) === 1,
    // engine: 0 Dummy, 1 MC, 2 MCTS, 3 AlphaZero; returns {row, col} or null
    engineMove(engine, timeMs) {
      const m = e.hex_engine_move(engine, timeMs);
      if (m < 0) return null;
      const n = e.hex_size();
      return { row: Math.floor(m / n), col: m % n };
    },
    // The engine's choice without playing it, with its search's statistics
    // per cell (null if it did not search): { move, info }
    search(engine, timeMs) {
      const m = e.hex_engine_search(engine, timeMs);
      const n = e.hex_size(), nn = n * n;
      const ptr = e.hex_info_cells();
      let cells = null;
      if (ptr) {
        const all = new Float64Array(memory.buffer, ptr, 3 * nn);
        cells = {
          visits: Array.from(all.subarray(0, nn)),
          score: Array.from(all.subarray(nn, 2 * nn)),
          opponent: Array.from(all.subarray(2 * nn)),
        };
      }
      return {
        move: m < 0 ? null : { row: Math.floor(m / n), col: m % n },
        info: { ...this.lastInfo(), cells },
      };
    },
    // The AlphaZero network's priors for the player to move (per cell, row *
    // n + column) and its chance of winning, or null (no model, game over)
    networkView() {
      const ptr = e.hex_network_view();
      if (!ptr) return null;
      const nn = e.hex_size() ** 2;
      const all = new Float64Array(memory.buffer, ptr, nn + 1);
      return { prior: Array.from(all.subarray(0, nn)), winChance: all[nn] };
    },
    lastInfo: () => ({
      winChance: e.hex_info_win_chance(),
      simulations: e.hex_info_simulations(),
    }),
    undo: (count) => e.hex_undo(count),
    size: () => e.hex_size(),
    toMove: () => e.hex_to_move(),
    winner: () => e.hex_winner(),
    moves() {
      const n = e.hex_size(), list = [];
      for (let i = 0; i < e.hex_moves_count(); ++i) {
        const m = e.hex_move_at(i);
        list.push({ row: Math.floor(m / n), col: m % n });
      }
      return list;
    },
    // cells[row][col]: 0 empty, 1 Blue, 2 Red; +4 on the winning path
    cells() {
      const n = e.hex_size();
      return Array.from({ length: n }, (_, r) =>
          Array.from({ length: n }, (_, c) => e.hex_cell(r, c)));
    },
    // The content of a model file (Models/alphazero_NxN.bin); returns N
    loadModel(data) {
      const src = new Uint8Array(data);
      const ptr = e.hex_alloc(src.length);
      bytes().set(src, ptr);
      const n = e.hex_load_model(ptr, src.length);
      e.hex_free(ptr);
      return n;
    },
    hasModel: (n) => e.hex_has_model(n) === 1,
  };
}
