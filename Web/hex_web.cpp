/*
 * The Hex game and its engines for the web page (Web/index.html).
 *
 * Compiled to WebAssembly (WASI, without threads: see Web/build.sh) and run
 * in a Web Worker (Web/worker.mjs), which calls the functions below. They
 * keep one game: the board, the moves played and whose turn it is. Rows and
 * columns start at 0; a move is coded as row * n + column.
 *
 * Players: 0 = Blue (connects West and East, starts), 1 = Red (North and
 * South). Engines: 0 = Dummy (random), 1 = Monte Carlo, 2 = MCTS,
 * 3 = AlphaZero (needs the model for the board size, see hex_load_model()).
 */

#include <cstdlib>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "hex_board.h"
#include "hex_machine_alphazero.h"
#include "hex_machine_engine.h"
#include "hex_machine_mc.h"
#include "hex_machine_mcts.h"

#if defined(__wasm__)
#define HEX_EXPORT(name) extern "C" __attribute__((export_name(#name)))
#else
#define HEX_EXPORT(name) extern "C"
#endif

namespace
{
struct Game
{
  uint n{7};
  std::unique_ptr<HexBoard> board{std::make_unique<HexBoard>(7)};
  std::vector<int> moves;           // row * n + column, in the order played
  int winner{-1};                   // -1: none yet
  std::vector<int> path;            // the winner's path (row * n + column)
  HexMachineEngine::MoveInfo info;  // of the last engine move
};

Game game;

// AlphaZero networks loaded by hex_load_model(), by board size
std::map<uint, hexnn::HexNet<float>> networks;

uint to_move()
{
  return game.moves.size() % 2 == 0 ? blue_player : red_player;
}

bool is_free(uint row, uint col)
{
  return game.board->get_node_value(az::node_id(game.n, row, col)) ==
         NodeValue::AVAILABLE;
}

// Play (row, col) for the player to move; false if not possible
bool play(uint row, uint col)
{
  if (game.winner >= 0 || row >= game.n || col >= game.n || !is_free(row, col))
    return false;
  const uint player = to_move();
  bool game_end = false;
  if (!game.board->select(row, col, player, game_end, true)) return false;
  game.moves.push_back(static_cast<int>(row * game.n + col));
  if (game_end)
  {
    game.winner = static_cast<int>(player);
    game.path.clear();
    for (const auto& node : game.board->get_path()->route)
    {
      uint r, c;
      if (game.board->get_onboard_row_column(node.id, r, c))
        game.path.push_back(static_cast<int>(r * game.n + c));
    }
  }
  return true;
}

std::unique_ptr<HexMachineEngine> make_engine(int engine, uint time_ms)
{
  const uint n = game.n;
  switch (engine)
  {
    case 0:
      return std::make_unique<HexMachineDummy>(n);
    case 1:
      return std::make_unique<HexMachineMcIA>(n, 1, true, nullptr, time_ms);
    case 2:
      return std::make_unique<HexMachineMCTS>(
          n, 1, true, nullptr, HexMachineMCTS::SelectionStrategy::VISITS, 200,
          time_ms);
    case 3:
    {
      auto it = networks.find(n);
      if (it == networks.end()) return nullptr;
      return std::make_unique<HexMachineAlphaZero>(n, it->second, 1, 400,
                                                   time_ms);
    }
    default:
      return nullptr;
  }
}
}  // namespace

// New empty board of n x n cells (3 <= n <= 19)
HEX_EXPORT(hex_new_game) int hex_new_game(int n)
{
  if (n < 3 || n > 19) return 0;
  game = Game{};
  game.n = static_cast<uint>(n);
  game.board = std::make_unique<HexBoard>(game.n);
  return 1;
}

// The player to move plays (row, col): 1 if the move is played, 0 if not
// (occupied cell, outside the board or game over)
HEX_EXPORT(hex_play) int hex_play(int row, int col)
{
  if (row < 0 || col < 0) return 0;
  return play(static_cast<uint>(row), static_cast<uint>(col)) ? 1 : 0;
}

// The engine chooses the move of the player to move, thinking for about
// time_ms milliseconds (Dummy: no thinking), without playing it. Returns the
// move (row * n + column), or -1 (game over, or no model for AlphaZero).
// The page runs this search in several workers at once, adds up their
// statistics (hex_info_cells()) and plays the best move with hex_play()
HEX_EXPORT(hex_engine_search) int hex_engine_search(int engine, int time_ms)
{
  if (game.winner >= 0) return -1;
  auto e = make_engine(engine, static_cast<uint>(time_ms > 0 ? time_ms : 1));
  if (!e) return -1;
  uint row = 0, col = 0;
  // An engine may propose an occupied cell (Dummy chooses at random): ask
  // again, as the terminal game does
  for (int tries = 0; tries < 10000; ++tries)
  {
    e->get_position(*game.board, row, col, to_move());
    if (row < game.n && col < game.n && is_free(row, col)) break;
  }
  game.info = e->last_move_info();
  if (row >= game.n || col >= game.n || !is_free(row, col)) return -1;
  return static_cast<int>(row * game.n + col);
}

// The same, and plays the move: returns it, or -1
HEX_EXPORT(hex_engine_move) int hex_engine_move(int engine, int time_ms)
{
  const int move = hex_engine_search(engine, time_ms);
  if (move < 0) return -1;
  const uint n = game.n;
  return play(static_cast<uint>(move) / n, static_cast<uint>(move) % n) ? move
                                                                        : -1;
}

// For the last engine move: its estimated chance of winning in [0, 1]
// (negative if it gives none) and its number of simulations
HEX_EXPORT(hex_info_win_chance) double hex_info_win_chance()
{
  return game.info.win_chance;
}
HEX_EXPORT(hex_info_simulations) double hex_info_simulations()
{
  return static_cast<double>(game.info.simulations);
}

// The last search's statistics per cell, 3 * n * n numbers: the visits
// (or runs), then the scores, then the opponent's scores (MC only, else 0);
// see HexMachineEngine::MoveInfo. A null pointer if the engine did not
// search (an immediately winning move, Dummy)
HEX_EXPORT(hex_info_cells) const double* hex_info_cells()
{
  static std::vector<double> cells;
  const auto& info = game.info;
  const size_t nn = static_cast<size_t>(game.n) * game.n;
  if (info.cell_visits.size() != nn) return nullptr;
  cells.assign(3 * nn, 0.0);
  for (size_t i = 0; i < nn; ++i)
  {
    cells[i] = info.cell_visits[i];
    cells[nn + i] = info.cell_score[i];
    if (info.cell_opponent.size() == nn)
      cells[2 * nn + i] = info.cell_opponent[i];
  }
  return cells.data();
}

// Undo the last 'count' moves (by replaying the others); returns the number
// of moves left
HEX_EXPORT(hex_undo) int hex_undo(int count)
{
  std::vector<int> moves = game.moves;
  const size_t keep =
      count >= static_cast<int>(moves.size()) ? 0 : moves.size() - count;
  const uint n = game.n;
  hex_new_game(static_cast<int>(n));
  for (size_t i = 0; i < keep; ++i) play(moves[i] / n, moves[i] % n);
  return static_cast<int>(game.moves.size());
}

// 0 empty, 1 Blue, 2 Red; plus 4 if the cell is on the winning path
HEX_EXPORT(hex_cell) int hex_cell(int row, int col)
{
  if (row < 0 || col < 0 || row >= static_cast<int>(game.n) ||
      col >= static_cast<int>(game.n))
    return 0;
  NodeValue v = game.board->get_node_value(
      az::node_id(game.n, static_cast<uint>(row), static_cast<uint>(col)));
  int cell = v == NodeValue::B ? 1 : (v == NodeValue::R ? 2 : 0);
  const int code = row * static_cast<int>(game.n) + col;
  for (int p : game.path)
    if (p == code) cell += 4;
  return cell;
}

HEX_EXPORT(hex_size) int hex_size()
{
  return static_cast<int>(game.n);
}
HEX_EXPORT(hex_to_move) int hex_to_move()
{
  return static_cast<int>(to_move());
}
// -1 while the game goes on, else the winner (0 Blue, 1 Red)
HEX_EXPORT(hex_winner) int hex_winner()
{
  return game.winner;
}
HEX_EXPORT(hex_moves_count) int hex_moves_count()
{
  return static_cast<int>(game.moves.size());
}
// The i-th move played (row * n + column)
HEX_EXPORT(hex_move_at) int hex_move_at(int i)
{
  if (i < 0 || i >= static_cast<int>(game.moves.size())) return -1;
  return game.moves[static_cast<size_t>(i)];
}

// Memory for the page to copy a model file into (see hex_load_model())
HEX_EXPORT(hex_alloc) void* hex_alloc(int bytes)
{
  return std::malloc(static_cast<size_t>(bytes));
}
HEX_EXPORT(hex_free) void hex_free(void* p)
{
  std::free(p);
}

// Load an AlphaZero model file's content (as written by alphazero_train) for
// the board size it was trained for; returns that size, or 0 if the data is
// not a model
HEX_EXPORT(hex_load_model) int hex_load_model(const char* data, int bytes)
{
  std::istringstream in(std::string(data, static_cast<size_t>(bytes)));
  // Check the header before reading (no exceptions in the web version)
  if (bytes < 24 || std::string(data, 5) != "HEXAZ") return 0;
  auto net = hexnn::HexNet<float>::read(in, "model");
  const uint n = static_cast<uint>(net.cfg.board_size);
  networks.erase(n);
  networks.emplace(n, std::move(net));
  return static_cast<int>(n);
}

// 1 if an AlphaZero model is loaded for n x n boards
HEX_EXPORT(hex_has_model) int hex_has_model(int n)
{
  return networks.count(static_cast<uint>(n)) ? 1 : 0;
}

// The AlphaZero network's view of the current position, before any search:
// n * n + 1 numbers, the prior of each move of the player to move (row * n +
// column; 0 on occupied cells) and its estimated chance of winning in
// [0, 1]. A null pointer if no model is loaded for the board size or if the
// game is over
HEX_EXPORT(hex_network_view) const double* hex_network_view()
{
  static std::vector<double> view;
  const uint n = game.n;
  auto it = networks.find(n);
  if (it == networks.end() || game.winner >= 0) return nullptr;
  az::NetEvaluator evaluator(it->second);
  const uint player = to_move();
  const auto e = evaluator.evaluate(*game.board, player);
  view.assign(n * n + 1, 0.0);
  double sum = 0;
  for (uint i = 0; i < n * n; ++i)
  {
    // The network works in the frame of the player to move
    auto m = az::to_board_move(n, i, player);
    if (!is_free(m[0], m[1])) continue;
    view[m[0] * n + m[1]] = e.policy[i];
    sum += e.policy[i];
  }
  if (sum > 0)
    for (uint i = 0; i < n * n; ++i) view[i] /= sum;
  view[n * n] = 0.5 * (static_cast<double>(e.value) + 1.0);
  return view.data();
}
