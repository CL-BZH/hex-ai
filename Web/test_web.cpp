// Native test of the web interface (Web/hex_web.cpp), run by 'make web-test'
// from the repository's root: the same functions the page calls through
// WebAssembly.
#include <cstdio>
#include <fstream>
#include <iterator>

#include "hex_web.cpp"

static int failures = 0;
#define CHECK(c, msg)                                     \
  do                                                      \
  {                                                       \
    bool ok_ = (c);                                       \
    std::printf("%s %s\n", ok_ ? "ok:  " : "FAIL:", msg); \
    if (!ok_) ++failures;                                 \
  } while (0)

static int load_model_file(const char* name)
{
  std::ifstream f(name, std::ios::binary);
  std::string data((std::istreambuf_iterator<char>(f)), {});
  if (data.empty()) return 0;
  char* p = static_cast<char*>(hex_alloc(static_cast<int>(data.size())));
  std::copy(data.begin(), data.end(), p);
  int n = hex_load_model(p, static_cast<int>(data.size()));
  hex_free(p);
  return n;
}

// Engine against engine until the end; returns the winner
static int play_out(int blue_engine, int red_engine, int time_ms)
{
  while (hex_winner() < 0)
  {
    int engine = hex_to_move() == 0 ? blue_engine : red_engine;
    if (hex_engine_move(engine, time_ms) < 0) return -2;
  }
  return hex_winner();
}

int main()
{
  CHECK(load_model_file("Models/alphazero_5x5.bin") == 5, "5x5 model loaded");
  CHECK(load_model_file("Models/alphazero_7x7.bin") == 7, "7x7 model loaded");
  CHECK(hex_has_model(5) && hex_has_model(7) && !hex_has_model(6),
        "models known by board size");
  char junk[32] = "not a model at all, really";
  CHECK(hex_load_model(junk, 32) == 0, "other data refused");

  // Every engine as Blue and as Red
  const char* names[] = {"Dummy", "Monte Carlo", "MCTS", "AlphaZero"};
  for (int e = 0; e < 4; ++e)
  {
    hex_new_game(5);
    int w = play_out(e, (e + 1) % 4, 30);
    char msg[100];
    std::snprintf(msg, sizeof(msg), "%s (Blue) vs %s (Red): a winner", names[e],
                  names[(e + 1) % 4]);
    CHECK(w == 0 || w == 1, msg);
  }

  // The engine reports its estimate
  hex_new_game(7);
  hex_play(3, 3);
  CHECK(hex_engine_move(3, 50) >= 0 && hex_info_simulations() > 0 &&
            hex_info_win_chance() >= 0 && hex_info_win_chance() <= 1,
        "AlphaZero move with its estimate");
  CHECK(hex_engine_move(2, 50) >= 0 && hex_info_simulations() > 0,
        "MCTS move with its estimate");

  // Illegal moves, undo
  hex_new_game(5);
  CHECK(hex_play(2, 2) == 1 && hex_play(2, 2) == 0 && hex_play(5, 0) == 0 &&
            hex_play(-1, 0) == 0,
        "occupied cell and outside the board refused");
  CHECK(hex_to_move() == 1 && hex_cell(2, 2) == 1, "Blue's stone, Red to move");
  hex_play(0, 0);
  CHECK(hex_undo(1) == 1 && hex_cell(0, 0) == 0 && hex_to_move() == 1,
        "undo one move");

  // A won game: Blue fills row 2, its path is marked
  hex_new_game(3);
  int moves[][2] = {{1, 0}, {0, 0}, {1, 1}, {0, 1}, {1, 2}};
  for (auto& m : moves) hex_play(m[0], m[1]);
  CHECK(hex_winner() == 0 && hex_cell(1, 0) == 5 && hex_cell(1, 2) == 5 &&
            hex_cell(0, 0) == 2,
        "Blue wins along row 1, path marked");
  CHECK(hex_play(2, 2) == 0 && hex_engine_move(2, 10) == -1,
        "no move after the end");
  CHECK(hex_undo(1) == 4 && hex_winner() == -1 && hex_cell(1, 0) == 1,
        "undo the winning move");

  std::printf(failures ? "%d FAILURE(S)\n" : "ALL PASSED\n", failures);
  return failures ? 1 : 0;
}
