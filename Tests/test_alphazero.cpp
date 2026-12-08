// AlphaZero tests: network gradients, board encoding, tree search.
//   make test
#include <cstdio>

#include "hex_alphazero.h"
#include "hex_neural_network.h"
#include "hex_solver.h"

using namespace az;
int fails = 0;
#define CHECK(c, msg)            \
  do                             \
  {                              \
    if (!(c))                    \
    {                            \
      printf("FAIL: %s\n", msg); \
      ++fails;                   \
    }                            \
    else                         \
      printf("ok:   %s\n", msg); \
  } while (0)

using Net = hexnn::HexNet<double>;
// Compare backward() with central finite differences
void test_gradients()
{
  std::mt19937 gen(7);
  for (auto cfg : {hexnn::NetConfig{3, 4, 1, 5}, hexnn::NetConfig{4, 5, 2, 6},
                   hexnn::NetConfig{3, 3, 0, 4}})
  {
    Net net(cfg);
    net.init(1);
    // make biases nonzero too
    std::normal_distribution<double> nd(0, 0.1);
    for (auto& p : net.params) p += nd(gen);
    auto ws = net.make_workspace();
    int P = net.P;
    // random position: each cell own/opp/empty, at least 2 empty
    std::uniform_int_distribution<int> u(0, 2);
    for (int i = 0; i < P; ++i)
    {
      int s = u(gen);
      if (i < 2) s = 2;
      for (int k = 0; k < 4; ++k) ws.input[i * 4 + k] = 0;
      ws.input[i * 4 + s] = 1;
      ws.input[i * 4 + 3] = 1;
    }
    std::vector<double> pi(P, 0.0);
    double tot = 0;
    for (int i = 0; i < P; ++i)
      if (ws.input[i * 4 + 2] > 0)
      {
        pi[i] = 0.1 + (i % 3);
        tot += pi[i];
      }
    for (auto& x : pi) x /= tot;
    double z = 0.6;
    auto loss = [&]()
    {
      net.forward(ws);
      double l = 0;
      for (int i = 0; i < P; ++i)
        if (pi[i] > 0) l -= pi[i] * std::log(ws.policy[i]);
      return l + (z - ws.value) * (z - ws.value);
    };
    std::vector<double> g(net.num_params(), 0.0);
    net.forward(ws);
    net.backward(ws, pi.data(), z, g);
    double max_rel = 0;
    size_t worst = 0;
    int kinks = 0;
    double gn = 0, nn = 0, maxdiff = 0;
    int nonzero = 0;
    for (size_t i = 0; i < net.num_params(); ++i)
    {
      double old = net.params[i], h = 1e-6;
      net.params[i] = old + h;
      double lp = loss();
      net.params[i] = old - h;
      double lm = loss();
      net.params[i] = old;
      double num = (lp - lm) / (2 * h);
      gn += g[i] * g[i];
      nn += num * num;
      maxdiff = std::max(maxdiff, std::abs(num - g[i]));
      if (std::abs(num) > 1e-9) ++nonzero;
      if (std::abs(num) > 1e-4)
        max_rel = std::max(max_rel, std::abs(num - g[i]) / std::abs(num));
      double err =
          std::abs(num - g[i]) / std::max(1e-6, std::abs(num) + std::abs(g[i]));
      if (err > 1e-3 && std::abs(num - g[i]) > 1e-7)
      {
        ++kinks;
      }
    }
    char msg[200];
    snprintf(msg, sizeof(msg),
             "gradients n=%d C=%d B=%d: %d nonzero, max relative error %.1e",
             cfg.board_size, cfg.channels, cfg.blocks, nonzero, max_rel);
    CHECK(kinks == 0 && max_rel < 1e-4 && nonzero > 0 &&
              std::abs(std::sqrt(gn) - std::sqrt(nn)) < 1e-6,
          msg);
  }
}

HexBoard make(uint n, std::vector<std::array<uint, 3>> stones)
{  // (r,c,player)
  HexBoard b(n);
  for (auto s : stones)
  {
    bool end = false;
    b.select(s[0], s[1], s[2], end);
    if (end)
    {
      printf("setup ended game\n");
      exit(1);
    }
  }
  return b;
}
std::array<uint, 2> best_move(const Search& s, uint n)
{
  auto v = s.visit_counts();
  uint bi = 0;
  for (uint i = 1; i < v.size(); ++i)
    if (v[i] > v[bi]) bi = i;
  return to_board_move(n, bi, s.root_player());
}
void run_case(const char* name, HexBoard b, uint to_move,
              std::array<uint, 2> expect, uint sims, Evaluator& ev)
{
  std::mt19937 gen(3);
  SearchConfig cfg;
  cfg.simulations = sims;
  Search s(b, to_move, ev, cfg, gen);
  s.run(sims);
  auto m = best_move(s, b.get_board_size());
  // Q of the expected child
  double q = 0;
  uint vis = 0;
  for (auto& c : s.root_node().children)
  {
    auto bm = to_board_move(b.get_board_size(), c->move, to_move);
    if (bm == expect)
    {
      q = c->q();
      vis = c->visits;
    }
  }
  char msg[200];
  snprintf(msg, 200, "%s: chose (%u,%u) expected (%u,%u), visits %u/%u, Q=%.2f",
           name, m[0], m[1], expect[0], expect[1], vis, s.root_node().visits,
           q);
  bool ok = (m == expect);
  if (expect[0] == 99)
  {
    HexBoard t(b);
    bool end = false;
    t.select(m[0], m[1], to_move, end);
    ok = end;
    snprintf(msg, 200, "%s: chose (%u,%u), which %s the game", name, m[0], m[1],
             end ? "wins" : "does NOT win");
  }
  CHECK(ok, msg);
}
void test_search()
{
  // --- encoding: transpose for red
  {
    HexBoard b = make(4, {{0, 1, blue_player}, {2, 3, red_player}});
    float pl[16 * 4];
    encode(b, red_player, pl);
    // red to move: own stone at board (2,3) -> canonical (3,2) = index 14;
    // opponent (0,1) -> (1,0) = 4
    CHECK(pl[14 * 4 + 0] == 1 && pl[4 * 4 + 1] == 1 && pl[14 * 4 + 2] == 0,
          "encode red: transposed own/opponent planes");
    encode(b, blue_player, pl);
    CHECK(pl[1 * 4 + 0] == 1 && pl[11 * 4 + 1] == 1, "encode blue: identity");
    bool okmap = true;
    for (uint i = 0; i < 16; ++i)
      for (uint p : {0u, 1u})
      {
        auto m = to_board_move(4, i, p);
        okmap &= to_canonical_index(4, m[0], m[1], p) == i;
      }
    CHECK(okmap, "canonical index <-> board move round trip");
    // red: canonical W-E connection must be a real N-S connection
    HexBoard r =
        make(3, {{0, 1, red_player}, {1, 1, red_player}, {2, 1, red_player}});
    CHECK(r.is_connected(red_player), "red column is N-S connected on board");
    encode(r, red_player, pl);
    CHECK(pl[(1 * 3 + 0) * 4] == 1 && pl[(1 * 3 + 1) * 4] == 1 &&
              pl[(1 * 3 + 2) * 4] == 1,
          "...and appears as a W-E row in red's canonical frame");
  }
  UniformEvaluator uni;
  RolloutEvaluator roll(8, 5);
  // Blue to move, wins at (1,3)
  HexBoard w1 = make(4, {{1, 0, blue_player},
                         {0, 0, red_player},
                         {1, 1, blue_player},
                         {0, 1, red_player},
                         {1, 2, blue_player},
                         {3, 3, red_player}});
  run_case("blue immediate win (uniform)", w1, blue_player, {99, 99}, 100, uni);
  // Red to move, wins at (3,2)
  HexBoard w2 = make(4, {{0, 0, blue_player},
                         {0, 2, red_player},
                         {1, 0, blue_player},
                         {1, 2, red_player},
                         {3, 0, blue_player},
                         {2, 2, red_player},
                         {3, 3, blue_player}});
  run_case("red immediate win (uniform)", w2, red_player, {99, 99}, 100, uni);
  // Red to move, must block blue at (1,0)
  HexBoard b1 = make(4, {{1, 1, blue_player},
                         {2, 0, red_player},
                         {1, 2, blue_player},
                         {3, 3, red_player},
                         {1, 3, blue_player}});
  run_case("red must block (uniform)", b1, red_player, {1, 0}, 400, uni);
  run_case("red must block (rollout)", b1, red_player, {1, 0}, 400, roll);
  // Blue to move, must block red at (0,1)
  HexBoard b2 = make(4, {{0, 2, blue_player},
                         {1, 1, red_player},
                         {3, 3, blue_player},
                         {2, 1, red_player},
                         {0, 0, blue_player},
                         {3, 1, red_player}});
  run_case("blue must block (uniform)", b2, blue_player, {0, 1}, 400, uni);
  run_case("blue must block (rollout)", b2, blue_player, {0, 1}, 400, roll);
}

// The solver itself: known results for 3x3 and 4x4
void test_solver()
{
  Solver s3(3);
  auto w3 = s3.winning_moves(std::vector<int>(9, 0), 1);
  CHECK(w3.size() == 5, "solver 3x3: 5 winning first moves");
  Solver s4(4);
  auto w4 = s4.winning_moves(std::vector<int>(16, 0), 1);
  CHECK((w4 == std::vector<int>{3, 6, 9, 12}),
        "solver 4x4: the winning first moves are the short diagonal");
}

int main()
{
  test_gradients();
  test_search();
  test_solver();
  printf("%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails,
         fails == 1 ? "" : "s");
  return fails != 0;
}
