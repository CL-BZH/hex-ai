#ifndef HEX_ALPHAZERO_H
#define HEX_ALPHAZERO_H

/*
 * AlphaZero for Hex: board encoding, evaluators and the PUCT tree search.
 *
 * Canonical orientation
 * ---------------------
 * Blue connects West-East and Red connects North-South. Transposing the board
 * ((row, col) -> (col, row)) keeps the Hex adjacency and exchanges the two
 * goals. So positions are always shown to the network from the point of view
 * of the player to move, transposed when Red is to move: the player to move
 * always "connects West-East" and one network plays both colors. Moves are
 * indexed in that canonical frame (index = row * n + col) and mapped back to
 * the real board with to_board_move().
 *
 * Values
 * ------
 * An evaluator returns v in [-1, 1] for the player TO MOVE in the position it
 * is given (+1: that player wins).
 * In the tree, every node stores W (sum of values) and N (visits) from the
 * point of view of the player who made the move leading to that node (the
 * same convention as HexMachineMCTS). So, when choosing a move at a node,
 * Q(child) = W/N is already the value for the player choosing, and
 *     PUCT(child) = Q(child) + c_puct * P(child) * sqrt(N(node)) / (1 +
 * N(child)) is maximised with no sign flip. During backup the value changes
 * sign at every level, since the players alternate.
 *
 * Batched search
 * --------------
 * With SearchConfig::batch_size = B > 1, each step of the search selects up
 * to B leaves before evaluating them together with one call to
 * Evaluator::evaluate_batch() (one network forward pass on a batch, which is
 * what makes a GPU worth using). So that the B descents do not all reach the
 * same leaf, every node on the path of a pending leaf counts a "virtual loss"
 * (an extra visit lost by the player who moved there) until the leaf has been
 * evaluated and its real value backed up. If a descent still reaches a leaf
 * that is already waiting for its evaluation, collecting stops and the batch
 * is evaluated as it is. With B = 1 the search is the usual sequential one.
 */

#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hex_board.h"
#include "hex_neural_network.h"

namespace az
{

inline uint other(uint player)
{
  return player == blue_player ? red_player : blue_player;
}

// Node id of a board cell (see HexBoard: one layer of outside cells)
inline uint node_id(uint n, uint row, uint col)
{
  return (row + 1) * (n + 2) + col + 1;
}

// Canonical move index -> (row, col) on the real board
inline std::array<uint, 2> to_board_move(uint n, uint index, uint to_move)
{
  uint r = index / n, c = index % n;
  if (to_move == red_player) std::swap(r, c);
  return {r, c};
}

// (row, col) on the real board -> canonical move index
inline uint to_canonical_index(uint n, uint row, uint col, uint to_move)
{
  if (to_move == red_player) std::swap(row, col);
  return row * n + col;
}

/*
 * Write the 4 input planes (cell-major, see hex_neural_network.h) of the
 * position seen by 'to_move' into 'planes' (size n * n * 4).
 */
template <typename T>
void encode(const HexBoard& board, uint to_move, T* planes)
{
  const uint n = board.get_board_size();
  for (uint r = 0; r < n; ++r)
  {
    for (uint c = 0; c < n; ++c)
    {
      // canonical cell (r, c) is board cell (r, c) or (c, r)
      uint br = r, bc = c;
      if (to_move == red_player) std::swap(br, bc);
      NodeValue v = board.get_node_value(node_id(n, br, bc));
      T* x = planes + (r * n + c) * hexnn::input_planes;
      x[0] = (v == static_cast<NodeValue>(to_move)) ? 1 : 0;
      x[1] = (v == static_cast<NodeValue>(other(to_move))) ? 1 : 0;
      x[2] = (v == NodeValue::AVAILABLE) ? 1 : 0;
      x[3] = 1;
    }
  }
}

/*
 * 180 degree rotation: (r, c) -> (n-1-r, n-1-c). It keeps both players'
 * goals, so it is a symmetry of every position (used for data augmentation).
 */
inline uint rotate180(uint n, uint index)
{
  return n * n - 1 - index;
}

// ---------------------------------------------------------------- Evaluators

struct Evaluation
{
  std::vector<float> policy;  // canonical frame, n*n, sums to 1 over empty
  float value;                // for the player to move
};

// A position to evaluate: the board and the player to move
struct EvalRequest
{
  const HexBoard* board;
  uint to_move;
};

struct Evaluator
{
  virtual ~Evaluator() = default;
  virtual Evaluation evaluate(const HexBoard& board, uint to_move) = 0;

  // Evaluate several positions at once. The default evaluates them one by
  // one; evaluators that run on a GPU override it with a single batched pass.
  virtual void evaluate_batch(const std::vector<EvalRequest>& requests,
                              std::vector<Evaluation>& results)
  {
    results.resize(requests.size());
    for (size_t i = 0; i < requests.size(); ++i)
      results[i] = evaluate(*requests[i].board, requests[i].to_move);
  }
};

/*
 * Where the network runs: "native" (hex_neural_network.h on the CPU) or, in
 * the LibTorch build (make TORCH=1, see hex_torch_network.h), "cpu", "cuda"
 * or "cuda:N". Throws for any other name, or for a LibTorch device in a build
 * without LibTorch.
 */
inline void check_device(const std::string& device)
{
  bool cuda_n = device.rfind("cuda:", 0) == 0 && device.size() > 5 &&
                device.find_first_not_of("0123456789", 5) == std::string::npos;
  if (device != "native" && device != "cpu" && device != "cuda" && !cuda_n)
    throw std::runtime_error("unknown device '" + device +
                             "' (native, cpu, cuda or cuda:N)");
#ifndef HEX_USE_TORCH
  if (device != "native")
    throw std::runtime_error("device '" + device +
                             "' needs the LibTorch build (make TORCH=1)");
#endif
}

// The neural network. evaluate() is thread-safe if each thread uses its own
// NetEvaluator (they can share the same network, which is only read).
struct NetEvaluator : Evaluator
{
  explicit NetEvaluator(const hexnn::HexNet<float>& net)
      : net(net), ws(net.make_workspace())
  {
  }

  Evaluation evaluate(const HexBoard& board, uint to_move) override
  {
    encode(board, to_move, ws.input.data());
    net.forward(ws);
    return {ws.policy, ws.value};
  }

  const hexnn::HexNet<float>& net;
  hexnn::HexNet<float>::Workspace ws;
};

// Uniform priors and value 0: the search then only sees the end of games
// (used in tests to check the search itself)
struct UniformEvaluator : Evaluator
{
  Evaluation evaluate(const HexBoard& board, uint to_move) override
  {
    const uint n = board.get_board_size();
    std::vector<float> planes(n * n * hexnn::input_planes);
    encode(board, to_move, planes.data());
    Evaluation e{std::vector<float>(n * n, 0.0f), 0.0f};
    float k = 0;
    for (uint i = 0; i < n * n; ++i) k += planes[i * hexnn::input_planes + 2];
    for (uint i = 0; i < n * n; ++i)
      if (planes[i * hexnn::input_planes + 2] > 0) e.policy[i] = 1.0f / k;
    return e;
  }
};

// Uniform priors and the average result of random playouts as value: the
// search then behaves like a plain MCTS (used in tests)
struct RolloutEvaluator : UniformEvaluator
{
  explicit RolloutEvaluator(uint rollouts = 8, uint seed = 1)
      : rollouts(rollouts), gen(seed)
  {
  }

  Evaluation evaluate(const HexBoard& board, uint to_move) override
  {
    Evaluation e = UniformEvaluator::evaluate(board, to_move);
    double sum = 0;
    for (uint i = 0; i < rollouts; ++i)
    {
      HexBoard b(board);
      std::vector<uint> filled;
      b.rand_fill_board(to_move, gen, filled);
      sum += b.is_connected(to_move) ? 1.0 : -1.0;
    }
    e.value = static_cast<float>(sum / rollouts);
    return e;
  }

  uint rollouts;
  std::mt19937 gen;
};

// ---------------------------------------------------------------- Search

struct SearchConfig
{
  uint simulations{200};
  double c_puct{1.5};
  // Root noise (self-play only): P = (1 - eps) P + eps Dir(alpha)
  bool root_noise{false};
  double dirichlet_alpha{0.3};
  double dirichlet_eps{0.25};
  // Leaves evaluated together (see "Batched search" above); 1: no batching
  uint batch_size{1};
};

struct Node
{
  uint move{0};  // canonical index in the frame of the player who moved here
  float prior{0};
  uint visits{0};
  double value_sum{0};  // for the player who moved to this node
  uint pending{0};      // virtual losses: descents waiting for an evaluation
  bool expanded{false};
  bool terminal{false};  // the move to this node won the game
  std::vector<std::unique_ptr<Node>> children;

  double q() const
  {
    return visits ? value_sum / visits : 0.0;
  }

  // Visits and Q counting the virtual losses (used during selection only)
  uint effective_visits() const
  {
    return visits + pending;
  }
  double effective_q() const
  {
    uint n = visits + pending;
    return n ? (value_sum - pending) / n : 0.0;
  }
};

/*
 * One search tree. The tree is built for the position 'root_board' with
 * 'root_to_move' to play, and can be continued with more simulations.
 */
class Search
{
public:
  Search(const HexBoard& root_board, uint root_to_move, Evaluator& evaluator,
         const SearchConfig& cfg, std::mt19937& gen)
      : board(root_board),
        to_move(root_to_move),
        n(root_board.get_board_size()),
        evaluator(evaluator),
        cfg(cfg),
        gen(gen),
        root(std::make_unique<Node>())
  {
  }

  // Run simulations until 'count' have been done or the deadline is reached
  // (at least one is always done). With cfg.batch_size > 1 the simulations
  // are done in batches of up to batch_size leaves.
  void run(uint count, std::chrono::steady_clock::time_point deadline =
                           std::chrono::steady_clock::time_point::max())
  {
    uint done = 0;
    while (done < count)
    {
      done +=
          simulate_batch(std::min(std::max(1u, cfg.batch_size), count - done));
      if (std::chrono::steady_clock::now() >= deadline) break;
    }
  }

  // Visit counts of the root moves (canonical frame of the root player)
  std::vector<float> visit_counts() const
  {
    std::vector<float> counts(n * n, 0.0f);
    for (const auto& child : root->children)
      counts[child->move] = static_cast<float>(child->visits);
    return counts;
  }

  const Node& root_node() const
  {
    return *root;
  }

  uint root_player() const
  {
    return to_move;
  }

private:
  HexBoard board;
  uint to_move;
  uint n;
  Evaluator& evaluator;
  SearchConfig cfg;
  std::mt19937& gen;
  std::unique_ptr<Node> root;

  // Create the children of 'node' (position 'b', 'player' to move) with the
  // priors of the evaluation 'e'
  void expand(Node* node, const HexBoard& b, uint player, bool is_root,
              Evaluation& e)
  {
    if (is_root && cfg.root_noise) add_noise(e.policy, b, player);
    for (uint i = 0; i < n * n; ++i)
    {
      auto [r, c] = to_board_move(n, i, player);
      if (b.get_node_value(node_id(n, r, c)) != NodeValue::AVAILABLE) continue;
      auto child = std::make_unique<Node>();
      child->move = i;
      child->prior = e.policy[i];
      node->children.push_back(std::move(child));
    }
    node->expanded = true;
  }

  void add_noise(std::vector<float>& policy, const HexBoard& b, uint player)
  {
    std::gamma_distribution<double> gamma(cfg.dirichlet_alpha, 1.0);
    std::vector<double> noise(n * n, 0.0);
    double sum = 0;
    for (uint i = 0; i < n * n; ++i)
    {
      auto [r, c] = to_board_move(n, i, player);
      if (b.get_node_value(node_id(n, r, c)) != NodeValue::AVAILABLE) continue;
      noise[i] = gamma(gen);
      sum += noise[i];
    }
    if (sum <= 0) return;
    for (uint i = 0; i < n * n; ++i)
      policy[i] = static_cast<float>((1 - cfg.dirichlet_eps) * policy[i] +
                                     cfg.dirichlet_eps * noise[i] / sum);
  }

  Node* select_child(Node* node) const
  {
    const double sqrt_n =
        std::sqrt(static_cast<double>(node->effective_visits()));
    Node* best = nullptr;
    double best_score = -1e300;
    for (auto& child : node->children)
    {
      double u = child->effective_q() + cfg.c_puct * child->prior * sqrt_n /
                                            (1.0 + child->effective_visits());
      if (u > best_score)
      {
        best_score = u;
        best = child.get();
      }
    }
    return best;
  }

  // Add 'value' (for the player who moved to the last node of 'path') to the
  // nodes of 'path', changing sign at every level, and remove the virtual
  // losses the descent had added
  static void backup(const std::vector<Node*>& path, double value)
  {
    for (auto it = path.rbegin(); it != path.rend(); ++it)
    {
      (*it)->pending -= 1;
      (*it)->visits += 1;
      (*it)->value_sum += value;
      value = -value;
    }
  }

  static void cancel(const std::vector<Node*>& path)
  {
    for (Node* node : path) node->pending -= 1;
  }

  // A selected leaf waiting for its evaluation
  struct Leaf
  {
    std::vector<Node*> path;
    HexBoard board;
    uint player;  // to move at the leaf
  };

  /*
   * Select up to 'max_leaves' leaves (with virtual losses), evaluate the new
   * ones in one batch, expand them and back up their values. Returns the
   * number of simulations done (at least 1).
   */
  uint simulate_batch(uint max_leaves)
  {
    std::vector<Leaf> leaves;
    uint done = 0;
    while (done + leaves.size() < max_leaves)
    {
      HexBoard b(board);
      uint player = to_move;  // player to move at 'node'
      Node* node = root.get();
      std::vector<Node*> path{node};

      // Selection. A node gets its virtual loss once the descent has left it,
      // so that its own visit count is not inflated while choosing its child
      // (with batch_size 1 the search is then exactly the sequential one).
      while (node->expanded && !node->terminal)
      {
        Node* child = select_child(node);
        node->pending += 1;
        node = child;
        auto [r, c] = to_board_move(n, node->move, player);
        bool game_end = false;
        if (!b.select(r, c, player, game_end))
          throw std::runtime_error("AlphaZero search: illegal move in tree");
        if (game_end) node->terminal = true;
        player = other(player);
        path.push_back(node);
      }
      node->pending += 1;

      if (node->terminal)
      {
        backup(path, 1.0);  // the player who moved there has just won
        ++done;
      }
      else if (node->pending > 1)
      {
        // This leaf is already in the batch: evaluate the batch now
        cancel(path);
        break;
      }
      else
      {
        leaves.push_back({std::move(path), std::move(b), player});
      }
    }
    if (leaves.empty()) return done;

    std::vector<EvalRequest> requests;
    requests.reserve(leaves.size());
    for (const auto& leaf : leaves)
      requests.push_back({&leaf.board, leaf.player});
    std::vector<Evaluation> evals;
    evaluator.evaluate_batch(requests, evals);

    for (size_t i = 0; i < leaves.size(); ++i)
    {
      Leaf& leaf = leaves[i];
      Node* node = leaf.path.back();
      expand(node, leaf.board, leaf.player, node == root.get(), evals[i]);
      // The evaluation is for the player to move at the leaf, the opponent
      // of the player who moved there
      backup(leaf.path, -evals[i].value);
    }
    return done + static_cast<uint>(leaves.size());
  }
};

}  // namespace az

#endif  // HEX_ALPHAZERO_H
