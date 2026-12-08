// Compare the decisions of an AlphaZero model with perfect play (exact
// solver) on random positions. Only for boards up to 4x4.
//   ./alphazero_oracle MODEL [positions=300] [simulations=100]
#include <cstdio>

#include "hex_alphazero.h"
#include "hex_machine_mcts.h"
#include "hex_solver.h"
int main(int argc, char** argv)
{
  if (argc < 2)
  {
    printf("usage: %s MODEL [positions] [simulations]\n", argv[0]);
    return 1;
  }
  auto net = hexnn::HexNet<float>::load(argv[1]);
  int n = net.cfg.board_size;
  if (n > 4)
  {
    printf("the exact solver only handles boards up to 4x4\n");
    return 1;
  }
  uint positions = argc > 2 ? atoi(argv[2]) : 300,
       sims = argc > 3 ? atoi(argv[3]) : 100;
  Solver solver(n);
  std::mt19937 gen(99);
  az::NetEvaluator ev(net);
  az::UniformEvaluator uni;
  int total = 0, have_win = 0, pol_ok = 0, search_ok = 0,
      mcts_ok = 0, uni_ok = 0, val_ok = 0;
  double rand_frac = 0;
  while (total < (int)positions)
  {
    // random position reached by random play (0..n*n-2 moves), not finished
    HexBoard b(n);
    std::vector<int> cells(n * n, 0);
    uint to_move = blue_player;
    std::uniform_int_distribution<int> len(0, n * n - 3);
    int L = len(gen);
    bool over = false;
    for (int k = 0; k < L && !over; ++k)
    {
      std::vector<int> e;
      for (int i = 0; i < n * n; ++i)
        if (!cells[i]) e.push_back(i);
      int m = e[std::uniform_int_distribution<int>(0, e.size() - 1)(gen)];
      bool end = false;
      b.select(m / n, m % n, to_move, end);
      cells[m] = to_move == blue_player ? 1 : 2;
      if (end) over = true;
      to_move = az::other(to_move);
    }
    if (over) continue;
    int who = to_move == blue_player ? 1 : 2;
    auto wins = solver.winning_moves(cells, who);
    ++total;
    auto e = ev.evaluate(b, to_move);
    bool truly_winning = !wins.empty();
    if ((e.value > 0) == truly_winning) ++val_ok;
    if (wins.empty()) continue;
    ++have_win;
    auto is_win = [&](uint r, uint c)
    {
      int i = r * n + c;
      return std::find(wins.begin(), wins.end(), i) != wins.end();
    };
    int empties = 0;
    for (int v : cells) empties += v == 0;
    rand_frac += double(wins.size()) / empties;
    // raw policy
    uint bi =
        std::max_element(e.policy.begin(), e.policy.end()) - e.policy.begin();
    auto m = az::to_board_move(n, bi, to_move);
    pol_ok += is_win(m[0], m[1]);
    // search with the network
    az::SearchConfig cfg;
    az::Search s(b, to_move, ev, cfg, gen);
    s.run(sims);
    auto cnt = s.visit_counts();
    bi = std::max_element(cnt.begin(), cnt.end()) - cnt.begin();
    m = az::to_board_move(n, bi, to_move);
    search_ok += is_win(m[0], m[1]);
    // search with uniform evaluator (no network)
    az::Search s2(b, to_move, uni, cfg, gen);
    s2.run(sims);
    cnt = s2.visit_counts();
    bi = std::max_element(cnt.begin(), cnt.end()) - cnt.begin();
    m = az::to_board_move(n, bi, to_move);
    uni_ok += is_win(m[0], m[1]);
    // plain MCTS engine, ~same number of playouts per move
    HexMachineMCTS mcts(n, 1, true, nullptr,
                        HexMachineMCTS::SelectionStrategy::VISITS,
                        std::max(1u, sims * 2 / (n * n)));
    uint r, c;
    HexBoard bc(b);
    mcts.get_position(bc, r, c, to_move);
    mcts_ok += is_win(r, c);
  }
  printf(
      "%dx%d, %d random positions, %d where the player to move can force a "
      "win\n",
      n, n, total, have_win);
  printf("  value sign correct (all positions):  %5.1f%%\n",
         100.0 * val_ok / total);
  printf("  winning move found by:\n");
  printf("    random legal move (expected)       %5.1f%%\n",
         100.0 * rand_frac / have_win);
  printf("    raw network policy (argmax)        %5.1f%%\n",
         100.0 * pol_ok / have_win);
  printf("    search, uniform evaluator, %u sims %5.1f%%\n", sims,
         100.0 * uni_ok / have_win);
  printf("    plain MCTS engine (~2x playouts)   %5.1f%%\n",
         100.0 * mcts_ok / have_win);
  printf("    AlphaZero search, %u sims          %5.1f%%\n", sims,
         100.0 * search_ok / have_win);
}
