// AlphaZero tests: network gradients, board encoding, tree search (also
// batched), and in the LibTorch build (make TORCH=1 test) the LibTorch
// network against the C++ one.
//   make test
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>

#include "hex_alphazero.h"
#include "hex_alphazero_trainer.h"
#include "hex_neural_network.h"
#include "hex_solver.h"
#ifdef HEX_USE_TORCH
#include "hex_torch_network.h"
#endif

using namespace az;
int fails = 0;
#undef CHECK  // LibTorch defines one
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
  // The last one with the ReLU heads of the HEXAZ001 models
  for (auto cfg :
       {hexnn::NetConfig{3, 4, 1, 5}, hexnn::NetConfig{4, 5, 2, 6},
        hexnn::NetConfig{3, 3, 0, 4}, hexnn::NetConfig{4, 5, 2, 6, true}})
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
// No virtual loss left in the tree, and every node's visits equal the sum of
// its children's visits plus its own evaluation (or plus the terminal hits)
bool tree_consistent(const az::Node& node)
{
  if (node.pending != 0) return false;
  uint sum = 0;
  for (const auto& c : node.children)
  {
    if (!tree_consistent(*c)) return false;
    sum += c->visits;
  }
  if (node.terminal) return node.children.empty();
  if (!node.expanded) return node.visits == 0;
  // An expanded node was visited once when it was evaluated (the root too)
  return node.visits == sum + 1;
}

void run_case(const char* name, HexBoard b, uint to_move,
              std::array<uint, 2> expect, uint sims, Evaluator& ev,
              uint batch = 1)
{
  std::mt19937 gen(3);
  SearchConfig cfg;
  cfg.simulations = sims;
  cfg.batch_size = batch;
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
  // Every simulation is backed up to the root, and nothing is left pending
  bool consistent =
      s.root_node().visits == sims && tree_consistent(s.root_node());
  if (expect[0] == 99)
  {
    HexBoard t(b);
    bool end = false;
    t.select(m[0], m[1], to_move, end);
    ok = end;
    snprintf(msg, 200, "%s: chose (%u,%u), which %s the game", name, m[0], m[1],
             end ? "wins" : "does NOT win");
  }
  CHECK(ok && consistent, msg);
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

  // The same searches with batches of leaves (virtual loss)
  run_case("blue immediate win (uniform, batch 8)", w1, blue_player, {99, 99},
           100, uni, 8);
  run_case("red must block (uniform, batch 8)", b1, red_player, {1, 0}, 400,
           uni, 8);
  run_case("red must block (rollout, batch 8)", b1, red_player, {1, 0}, 400,
           roll, 8);
  run_case("blue must block (uniform, batch 16)", b2, blue_player, {0, 1}, 400,
           uni, 16);
  run_case("blue must block (rollout, batch 16)", b2, blue_player, {0, 1}, 400,
           roll, 16);
}

// An evaluator that records the size of the batches it receives
struct CountingEvaluator : UniformEvaluator
{
  std::vector<size_t> sizes;
  void evaluate_batch(const std::vector<EvalRequest>& requests,
                      std::vector<Evaluation>& results) override
  {
    sizes.push_back(requests.size());
    Evaluator::evaluate_batch(requests, results);
  }
};

void test_batching()
{
  CountingEvaluator ev;
  std::mt19937 gen(1);
  SearchConfig cfg;
  cfg.batch_size = 8;
  Search s(HexBoard(5), blue_player, ev, cfg, gen);
  s.run(200);
  size_t evaluated = 0, max_size = 0;
  for (auto k : ev.sizes)
  {
    evaluated += k;
    max_size = std::max(max_size, k);
  }
  char msg[200];
  snprintf(msg, sizeof(msg),
           "batched search: 200 simulations in %zu batches of at most %zu "
           "leaves",
           ev.sizes.size(), max_size);
  CHECK(s.root_node().visits == 200 && evaluated == 200 && max_size == 8 &&
            ev.sizes.size() < 40 && tree_consistent(s.root_node()),
        msg);
}

#ifdef HEX_USE_TORCH
// Random positions (random moves from the empty board) and their encoding
std::vector<HexBoard> random_positions(uint n, uint count, std::mt19937& gen,
                                       std::vector<uint>& to_move)
{
  std::vector<HexBoard> boards;
  for (uint k = 0; k < count; ++k)
  {
    HexBoard b(n);
    uint player = blue_player;
    uint moves = std::uniform_int_distribution<uint>(0, n * n / 2)(gen);
    for (uint m = 0; m < moves; ++m)
    {
      uint r, c;
      do
      {
        r = gen() % n;
        c = gen() % n;
      } while (b.get_node_value(node_id(n, r, c)) != NodeValue::AVAILABLE);
      bool end = false;
      b.select(r, c, player, end);
      player = other(player);
      if (end) break;
    }
    boards.push_back(b);
    to_move.push_back(player);
  }
  return boards;
}

// The LibTorch network must compute exactly what the C++ network computes
void test_torch()
{
  std::mt19937 gen(5);
  for (auto cfg :
       {hexnn::NetConfig{5, 8, 2, 16}, hexnn::NetConfig{4, 6, 0, 5},
        hexnn::NetConfig{7, 16, 1, 32}, hexnn::NetConfig{5, 8, 2, 16, true}})
  {
    hexnn::HexNet<float> net(cfg);
    net.init(11);
    std::normal_distribution<float> nd(0, 0.1f);
    for (auto& p : net.params) p += nd(gen);
    hextorch::TorchModel model(net, torch::Device(torch::kCPU));
    const uint n = cfg.board_size, P = n * n, B = 12;

    std::vector<uint> to_move;
    auto boards = random_positions(n, B, gen, to_move);
    std::vector<float> planes(B * P * 4), policy(B * P), value(B);
    for (uint i = 0; i < B; ++i)
      encode(boards[i], to_move[i], planes.data() + i * P * 4);
    model.forward(planes.data(), B, policy.data(), value.data());

    // Forward pass and gradient of the mean loss with the C++ network
    std::vector<float> pi(B * P, 0.0f), z(B);
    std::vector<float> grad(net.num_params(), 0.0f);
    auto ws = net.make_workspace();
    double max_diff = 0;
    for (uint i = 0; i < B; ++i)
    {
      float tot = 0;
      for (uint a = 0; a < P; ++a)
        if (planes[(i * P + a) * 4 + 2] > 0)
        {
          pi[i * P + a] = 0.1f + (a % 3);
          tot += pi[i * P + a];
        }
      for (uint a = 0; a < P; ++a) pi[i * P + a] /= tot;
      z[i] = (i % 2) ? 1.0f : -1.0f;
      std::copy(planes.begin() + i * P * 4, planes.begin() + (i + 1) * P * 4,
                ws.input.begin());
      net.forward(ws);
      for (uint a = 0; a < P; ++a)
        max_diff = std::max(max_diff,
                            double(std::abs(ws.policy[a] - policy[i * P + a])));
      max_diff = std::max(max_diff, double(std::abs(ws.value - value[i])));
      net.backward(ws, pi.data() + i * P, z[i], grad);
    }
    char msg[200];
    snprintf(msg, sizeof(msg),
             "LibTorch forward n=%u C=%d B=%d: max difference %.1e", n,
             cfg.channels, cfg.blocks, max_diff);
    CHECK(max_diff < 1e-5, msg);

    auto tgrad = model.gradient(planes, pi, z);
    double gdiff = 0, gnorm = 0;
    for (size_t k = 0; k < grad.size(); ++k)
    {
      grad[k] /= B;
      gdiff = std::max(gdiff, double(std::abs(grad[k] - tgrad[k])));
      gnorm = std::max(gnorm, double(std::abs(grad[k])));
    }
    snprintf(msg, sizeof(msg),
             "LibTorch gradient n=%u: max difference %.1e (largest %.2f)", n,
             gdiff, gnorm);
    CHECK(tgrad.size() == grad.size() && gdiff < 1e-4 * std::max(1.0, gnorm),
          msg);

    auto back = model.to_hexnet();
    CHECK(back.params == net.params, "LibTorch parameters round trip");
  }

  // Several search threads sharing one BatchServer
  hexnn::HexNet<float> net(hexnn::NetConfig{5, 8, 1, 16});
  net.init(3);
  hextorch::TorchModel model(net, torch::Device(torch::kCPU));
  hextorch::BatchServer server(model);
  std::vector<uint> to_move;
  auto boards = random_positions(5, 40, gen, to_move);
  std::atomic<int> mismatches{0};
  auto worker = [&](uint t)
  {
    hextorch::TorchEvaluator tev(server, 5);
    NetEvaluator nev(net);
    for (uint round = 0; round < 20; ++round)
    {
      std::vector<EvalRequest> req;
      for (uint k = 0; k < 1 + (t + round) % 7; ++k)
      {
        uint i = (t * 13 + round * 7 + k * 3) % boards.size();
        req.push_back({&boards[i], to_move[i]});
      }
      std::vector<Evaluation> res;
      tev.evaluate_batch(req, res);
      for (size_t k = 0; k < req.size(); ++k)
      {
        Evaluation e = nev.evaluate(*req[k].board, req[k].to_move);
        float d = std::abs(e.value - res[k].value);
        for (size_t a = 0; a < e.policy.size(); ++a)
          d = std::max(d, std::abs(e.policy[a] - res[k].policy[a]));
        if (d > 1e-5) ++mismatches;
      }
    }
  };
  std::vector<std::thread> pool;
  for (uint t = 0; t < 6; ++t) pool.emplace_back(worker, t);
  for (auto& th : pool) th.join();
  char msg[200];
  snprintf(msg, sizeof(msg),
           "BatchServer, 6 threads: %llu positions in %llu forward passes, "
           "results equal to the C++ network",
           (unsigned long long)server.evaluated(),
           (unsigned long long)server.batches());
  CHECK(mismatches == 0 && server.batches() < server.evaluated(), msg);
}
#endif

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

// Model files: both formats round trip, and the models of the repository
// (saved before the linear heads) still load with their ReLU heads
void test_model_files()
{
  for (bool head_relu : {false, true})
  {
    hexnn::HexNet<float> net(hexnn::NetConfig{4, 6, 1, 8, head_relu});
    net.init(5);
    const std::string file = "/tmp/hex_az_test_model.bin";
    net.save(file);
    auto back = hexnn::HexNet<float>::load(file);
    std::remove(file.c_str());
    CHECK(back.cfg.head_relu == head_relu && back.params == net.params,
          head_relu ? "model file round trip (HEXAZ001, ReLU heads)"
                    : "model file round trip (HEXAZ002, linear heads)");
  }
  for (const char* m : {"Models/alphazero_4x4.bin", "Models/alphazero_5x5.bin"})
  {
    std::ifstream f(m);
    if (!f) continue;  // run from another folder
    auto cfg = hexnn::HexNet<float>::read_config(m);
    char msg[200];
    snprintf(msg, sizeof(msg), "%s loads with ReLU heads", m);
    CHECK(cfg.head_relu, msg);
  }
}

// Training checkpoints: continuing a checkpoint without any new iteration
// writes the same checkpoint and model again (model, optimiser state, replay
// buffer); continuing with more iterations starts after the saved one
std::string file_bytes(const std::string& name)
{
  std::ifstream f(name, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

void test_checkpoints()
{
  TrainConfig cfg;
  cfg.net = hexnn::NetConfig{3, 4, 1, 8};
  cfg.games = 4;
  cfg.simulations = 10;
  cfg.steps = 3;
  cfg.batch = 8;
  cfg.iterations = 2;
  cfg.eval_every = 0;
  cfg.threads = 1;
  cfg.seed = 3;
  cfg.output = "/tmp/hex_az_test_ck.bin";
  cfg.checkpoint = "/tmp/hex_az_test_ck1";
  std::streambuf* old = std::cout.rdbuf(nullptr);  // silence the trainer
  {
    Trainer t(cfg);
    t.run();
  }
  TrainConfig again = cfg;
  again.continue_from = cfg.checkpoint;
  again.checkpoint = "/tmp/hex_az_test_ck2";
  again.output = "/tmp/hex_az_test_ck2.bin";
  uint start = 0;
  {
    Trainer t(again);
    start = t.start_iteration();
    t.run();
  }
  std::cout.rdbuf(old);
  bool same = file_bytes(cfg.checkpoint) == file_bytes(again.checkpoint) &&
              file_bytes(cfg.output) == file_bytes(again.output) &&
              !file_bytes(cfg.checkpoint).empty();
  for (auto f : {cfg.checkpoint, again.checkpoint, cfg.output, again.output})
    std::remove(f.c_str());
  CHECK(start == 3 && same,
        "checkpoint: continued at iteration 3, same checkpoint and model");
}

int main()
{
  test_gradients();
  test_model_files();
  test_checkpoints();
  test_search();
  test_batching();
  test_solver();
#ifdef HEX_USE_TORCH
  test_torch();
#endif
  printf("%s (%d failure%s)\n", fails ? "FAILED" : "ALL PASSED", fails,
         fails == 1 ? "" : "s");
  return fails != 0;
}
