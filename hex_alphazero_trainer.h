#ifndef HEX_ALPHAZERO_TRAINER_H
#define HEX_ALPHAZERO_TRAINER_H

/*
 * AlphaZero training loop: self-play -> replay buffer -> gradient descent.
 *
 * Each iteration:
 *  1. Self-play: the current network plays 'games' games against itself (in
 *     parallel threads). At every move a search is run from the position
 *     (with Dirichlet noise on the root priors for exploration) and the move
 *     is sampled from the visit counts (temperature 1) for the first
 *     'temperature_moves' moves, then the most visited move is played.
 *     Each position gives a training example (s, pi, z):
 *       s : input planes (canonical frame of the player to move)
 *       pi: normalised visit counts of the root moves (the search's policy)
 *       z : +1 if the player to move in s won the game, -1 otherwise
 *     plus its 180 degree rotation (a symmetry of Hex).
 *  2. The examples go into a replay buffer holding the most recent ones.
 *  3. Training: 'steps' mini-batches of 'batch' examples drawn at random
 *     from the buffer, Adam update on the average loss of the batch
 *     (gradients of the batch computed in parallel threads).
 *  4. The network is saved, and every 'eval_every' iterations it plays
 *     against the plain MCTS engine to measure progress.
 *
 * Device ('device'):
 *   native  the hand-written network of hex_neural_network.h on the CPU
 *   cpu     LibTorch on the CPU            } only in a build with
 *   cuda    LibTorch on the GPU (cuda:N)   } 'make TORCH=1'
 * With LibTorch, the self-play threads send their search batches to one
 * BatchServer (hex_torch_network.h), which evaluates the requests of all the
 * threads in a single forward pass: use many more threads than cores (the
 * threads mostly wait for the GPU) and a search batch of 8-16 leaves.
 */

#include <atomic>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

#include "hex_alphazero.h"
#include "hex_machine_mcts.h"
#ifdef HEX_USE_TORCH
#include "hex_torch_network.h"
#endif

namespace az
{

struct TrainConfig
{
  hexnn::NetConfig net;
  uint iterations{50};
  uint games{50};         // self-play games per iteration
  uint simulations{100};  // search simulations per move in self-play
  uint temperature_moves{4};
  uint buffer_size{20000};  // examples kept in the replay buffer
  uint steps{100};          // training mini-batches per iteration
  uint batch{64};
  double lr{1e-3};
  double weight_decay{1e-4};
  uint threads{std::max(1u, std::thread::hardware_concurrency())};
  std::string device{"native"};  // native, cpu or cuda[:N] (see above)
  uint search_batch{0};          // leaves per evaluation, 0: 1 native, LibTorch
                                 // min(16, simulations / 16)
  uint eval_every{5};
  uint eval_games{10};         // against MCTS, colors alternate
  uint eval_simulations{200};  // AlphaZero simulations per move in eval
  uint eval_mcts_factor{40};   // MCTS iterations_factor in eval
  double hours{0};  // time budget: no iteration is started that would end
                    // after it (0: no limit)
  std::string output{"alphazero_model.bin"};
  std::string resume;  // model file to start from (empty: random network)
  // Checkpoint (model, optimiser state, replay buffer, iteration number),
  // written every 'checkpoint_every' iterations and when the training stops
  // (empty: none), and checkpoint to continue from (empty: start)
  std::string checkpoint;
  uint checkpoint_every{10};
  std::string continue_from;
  uint seed{0};  // 0: random
};

struct Example
{
  std::vector<float> planes;  // n*n*4
  std::vector<float> pi;      // n*n
  float z;
};

class Trainer
{
public:
  explicit Trainer(const TrainConfig& cfg)
      : cfg(cfg),
        net(cfg.resume.empty() ? hexnn::HexNet<float>(cfg.net)
                               : hexnn::HexNet<float>::load(cfg.resume)),
        adam(net.num_params(), cfg.lr, cfg.weight_decay),
        seed_gen(cfg.seed ? cfg.seed : std::random_device{}())
  {
    if (!cfg.continue_from.empty())
      read_checkpoint(cfg.continue_from);
    else if (cfg.resume.empty())
      net.init(seed_gen());
    n = net.cfg.board_size;
    check_device(cfg.device);
#ifdef HEX_USE_TORCH
    if (cfg.device != "native")
    {
      torch_model = std::make_unique<hextorch::TorchModel>(
          net, hextorch::parse_device(cfg.device), cfg.lr, cfg.weight_decay);
      if (adam.t > 0) torch_model->set_adam_state(adam.m, adam.v, adam.t);
      server = std::make_unique<hextorch::BatchServer>(*torch_model);
    }
#endif
    // Default batch: 1 natively; with LibTorch 16, but at most a sixteenth of
    // the simulations, since the virtual losses of a batch spread the visits
    // (with 50 simulations, batches of 16 leave nearly uniform visit counts)
    search_batch = cfg.search_batch ? cfg.search_batch
                   : cfg.device == "native"
                       ? 1
                       : std::clamp(cfg.simulations / 16, 1u, 16u);
  }

  void run()
  {
    std::cout << "AlphaZero training on " << n << "x" << n << " board, "
              << "network: " << net.cfg.channels << " channels, "
              << net.cfg.blocks << " residual blocks, " << net.num_params()
              << " parameters, " << cfg.threads << " threads, device "
              << device_name() << ", search batch " << search_batch << "\n";
    if (first_iteration > 1)
      std::cout << "Continuing from " << cfg.continue_from << ": "
                << first_iteration - 1 << " iterations done, buffer "
                << buffer.size() << " examples\n";
    const auto start = std::chrono::steady_clock::now();
    uint last = first_iteration - 1;  // last iteration done
    for (uint it = first_iteration; it <= cfg.iterations; ++it)
    {
      batch_statistics();  // start counting the self-play evaluations now
      auto t0 = std::chrono::steady_clock::now();
      auto [moves, blue_wins] = self_play();
      auto t1 = std::chrono::steady_clock::now();
      std::string batching = batch_statistics();
      auto [pl, vl] = train();
      auto t2 = std::chrono::steady_clock::now();
      net.save(cfg.output);

      std::cout << "iter " << std::setw(3) << it << " | games " << cfg.games
                << ", avg length " << std::fixed << std::setprecision(1)
                << double(moves) / cfg.games << ", Blue wins "
                << std::setprecision(0) << 100.0 * blue_wins / cfg.games
                << "% | buffer " << buffer.size() << " | loss policy "
                << std::setprecision(3) << pl << " value " << vl
                << " | self-play " << secs(t0, t1) << "s" << batching
                << ", train " << secs(t1, t2) << "s" << std::endl;

      if (cfg.eval_every && (it % cfg.eval_every == 0 || it == cfg.iterations))
        evaluate();
      last = it;
      if (!cfg.checkpoint.empty() && cfg.checkpoint_every &&
          it % cfg.checkpoint_every == 0 && it < cfg.iterations)
        write_checkpoint(cfg.checkpoint, it);

      // Time budget: stop if one more iteration (as long as the average one
      // so far) would end after it
      if (cfg.hours > 0 && it < cfg.iterations)
      {
        double elapsed = secs(start, std::chrono::steady_clock::now());
        uint done = it - first_iteration + 1;  // in this run
        if (elapsed + elapsed / done > cfg.hours * 3600)
        {
          std::cout << "Time budget of " << std::defaultfloat << cfg.hours
                    << " h reached: stopped " << "after " << it
                    << " iterations (" << std::fixed << std::setprecision(0)
                    << elapsed / 60 << " min)" << std::endl;
          break;
        }
      }
    }
    net.save(cfg.output);
    std::cout << "Model saved to " << cfg.output << std::endl;
    if (!cfg.checkpoint.empty())
    {
      write_checkpoint(cfg.checkpoint, last);
      std::cout << "Checkpoint (iteration " << last << ") saved to "
                << cfg.checkpoint << std::endl;
    }
  }

  /*
   * Checkpoint file: "HEXCKPT1", the last iteration done, the model (as in a
   * model file), the Adam state (step count, first and second moments in the
   * order of the parameters: the same for the C++ and the LibTorch
   * optimisers, so a checkpoint can continue on any device), and the replay
   * buffer (planes as bytes, they are 0 or 1). Written to a temporary file
   * first, so that an interrupted write never leaves a broken checkpoint.
   */
  void write_checkpoint(const std::string& filename, uint iteration)
  {
    std::vector<double> m = adam.m, v = adam.v;
    int64_t t = adam.t;
#ifdef HEX_USE_TORCH
    if (torch_model) torch_model->get_adam_state(m, v, t);
#endif
    const std::string tmp = filename + ".tmp";
    {
      std::ofstream f(tmp, std::ios::binary);
      if (!f) throw std::runtime_error("Cannot write " + tmp);
      f.write(checkpoint_magic, sizeof(checkpoint_magic));
      put(f, static_cast<uint32_t>(iteration));
      net.write(f);
      put(f, t);
      put(f, static_cast<uint64_t>(m.size()));
      f.write(reinterpret_cast<const char*>(m.data()),
              m.size() * sizeof(double));
      f.write(reinterpret_cast<const char*>(v.data()),
              v.size() * sizeof(double));
      const size_t P = n * n, S = P * hexnn::input_planes;
      put(f, static_cast<uint64_t>(buffer.size()));
      std::vector<uint8_t> bytes(S);
      for (const Example& e : buffer)
      {
        for (size_t k = 0; k < S; ++k) bytes[k] = e.planes[k] > 0.5f;
        f.write(reinterpret_cast<const char*>(bytes.data()), S);
        f.write(reinterpret_cast<const char*>(e.pi.data()), P * sizeof(float));
        put(f, e.z);
      }
      if (!f) throw std::runtime_error("Error while writing " + tmp);
    }
    if (std::rename(tmp.c_str(), filename.c_str()) != 0)
      throw std::runtime_error("Cannot rename " + tmp + " to " + filename);
  }

  // Iteration the training starts at (after a checkpoint: the next one)
  uint start_iteration() const
  {
    return first_iteration;
  }

  // Play 'cfg.eval_games' games against the MCTS engine (colors alternate)
  // and print the score
  void evaluate()
  {
    uint az_wins = 0;
    for (uint g = 0; g < cfg.eval_games; ++g)
    {
      uint az_color = (g % 2 == 0) ? blue_player : red_player;
      HexMachineMCTS mcts(n, 1, true, nullptr,
                          HexMachineMCTS::SelectionStrategy::VISITS,
                          cfg.eval_mcts_factor);
      std::mt19937 gen(seed_gen());
      auto evaluator = make_evaluator();
      SearchConfig scfg;
      scfg.batch_size = search_batch;
      HexBoard board(n);
      uint to_move = blue_player;
      while (true)
      {
        uint r, c;
        if (to_move == az_color)
        {
          Search s(board, to_move, *evaluator, scfg, gen);
          s.run(cfg.eval_simulations);
          auto counts = s.visit_counts();
          uint best =
              std::max_element(counts.begin(), counts.end()) - counts.begin();
          auto m = to_board_move(n, best, to_move);
          r = m[0];
          c = m[1];
        }
        else
        {
          mcts.get_position(board, r, c, to_move);
        }
        bool end = false;
        if (!board.select(r, c, to_move, end))
          throw std::runtime_error("evaluation: illegal move");
        if (end)
        {
          if (to_move == az_color) ++az_wins;
          break;
        }
        to_move = other(to_move);
      }
    }
    std::cout << "  eval vs MCTS (iterations_factor " << cfg.eval_mcts_factor
              << ", AlphaZero " << cfg.eval_simulations
              << " simulations): AlphaZero won " << az_wins << "/"
              << cfg.eval_games << std::endl;
  }

  const hexnn::HexNet<float>& network() const
  {
    return net;
  }

private:
  TrainConfig cfg;
  hexnn::HexNet<float> net;
  hexnn::Adam<float> adam;
  std::mt19937 seed_gen;
  uint n;
  std::deque<Example> buffer;
  std::mutex buffer_mutex;
  uint search_batch;
  uint first_iteration{1};
  static constexpr char checkpoint_magic[8]{'H', 'E', 'X', 'C',
                                            'K', 'P', 'T', '1'};

  template <typename T>
  static void put(std::ostream& f, const T& x)
  {
    f.write(reinterpret_cast<const char*>(&x), sizeof(T));
  }
  template <typename T>
  static T get(std::istream& f)
  {
    T x{};
    f.read(reinterpret_cast<char*>(&x), sizeof(T));
    return x;
  }

  // Restores what write_checkpoint() wrote (the network replaces 'net')
  void read_checkpoint(const std::string& filename)
  {
    std::ifstream f(filename, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read " + filename);
    char m[sizeof(checkpoint_magic)];
    f.read(m, sizeof(m));
    if (!f || std::memcmp(m, checkpoint_magic, sizeof(m)) != 0)
      throw std::runtime_error(filename + " is not a training checkpoint");
    first_iteration = get<uint32_t>(f) + 1;
    net = hexnn::HexNet<float>::read(f, filename);
    adam = hexnn::Adam<float>(net.num_params(), cfg.lr, cfg.weight_decay);
    adam.t = get<int64_t>(f);
    if (get<uint64_t>(f) != net.num_params())
      throw std::runtime_error(filename + ": optimiser state does not match");
    f.read(reinterpret_cast<char*>(adam.m.data()),
           adam.m.size() * sizeof(double));
    f.read(reinterpret_cast<char*>(adam.v.data()),
           adam.v.size() * sizeof(double));
    const size_t n2 = net.cfg.board_size * net.cfg.board_size;
    const size_t S = n2 * hexnn::input_planes;
    uint64_t count = get<uint64_t>(f);
    std::vector<uint8_t> bytes(S);
    buffer.clear();
    for (uint64_t k = 0; k < count && f; ++k)
    {
      Example e;
      f.read(reinterpret_cast<char*>(bytes.data()), S);
      e.planes.assign(bytes.begin(), bytes.end());
      e.pi.resize(n2);
      f.read(reinterpret_cast<char*>(e.pi.data()), n2 * sizeof(float));
      e.z = get<float>(f);
      buffer.push_back(std::move(e));
    }
    if (!f) throw std::runtime_error("Truncated checkpoint " + filename);
    // Keep the newest examples if the buffer is now smaller
    while (buffer.size() > cfg.buffer_size) buffer.pop_front();
  }
#ifdef HEX_USE_TORCH
  std::unique_ptr<hextorch::TorchModel> torch_model;
  std::unique_ptr<hextorch::BatchServer> server;
  uint64_t last_batches{0}, last_evaluated{0};
#endif

  std::string device_name() const
  {
#ifdef HEX_USE_TORCH
    if (torch_model) return "LibTorch " + torch_model->device.str();
#endif
    return "native CPU";
  }

  // Evaluator for one thread
  std::unique_ptr<Evaluator> make_evaluator()
  {
#ifdef HEX_USE_TORCH
    if (server) return std::make_unique<hextorch::TorchEvaluator>(*server, n);
#endif
    return std::make_unique<NetEvaluator>(net);
  }

  // Average number of positions per forward pass since the last call
  std::string batch_statistics()
  {
#ifdef HEX_USE_TORCH
    if (server)
    {
      uint64_t b = server->batches() - last_batches;
      uint64_t e = server->evaluated() - last_evaluated;
      last_batches = server->batches();
      last_evaluated = server->evaluated();
      std::ostringstream os;
      os << std::fixed << std::setprecision(1) << " (" << e << " evaluations, "
         << (b ? double(e) / b : 0.0) << " per batch)";
      return os.str();
    }
#endif
    return "";
  }

  static double secs(std::chrono::steady_clock::time_point a,
                     std::chrono::steady_clock::time_point b)
  {
    return std::chrono::duration<double>(b - a).count();
  }

  // One self-play game. Returns the examples and the winner.
  std::pair<std::vector<Example>, uint> play_game(std::mt19937& gen)
  {
    auto evaluator = make_evaluator();
    SearchConfig scfg;
    scfg.simulations = cfg.simulations;
    scfg.batch_size = search_batch;
    scfg.root_noise = true;
    scfg.dirichlet_alpha = 10.0 / (n * n);

    struct Record
    {
      std::vector<float> planes, pi;
      uint player;
    };
    std::vector<Record> records;

    HexBoard board(n);
    uint to_move = blue_player;
    uint winner = blue_player;
    for (uint move = 0;; ++move)
    {
      Search s(board, to_move, *evaluator, scfg, gen);
      s.run(cfg.simulations);
      std::vector<float> counts = s.visit_counts();
      float total = std::accumulate(counts.begin(), counts.end(), 0.0f);

      Record rec;
      rec.planes.resize(n * n * hexnn::input_planes);
      encode(board, to_move, rec.planes.data());
      rec.pi.resize(n * n);
      for (uint i = 0; i < n * n; ++i) rec.pi[i] = counts[i] / total;
      rec.player = to_move;
      records.push_back(std::move(rec));

      uint chosen;
      if (move < cfg.temperature_moves)
      {
        std::discrete_distribution<uint> d(counts.begin(), counts.end());
        chosen = d(gen);
      }
      else
      {
        chosen =
            std::max_element(counts.begin(), counts.end()) - counts.begin();
      }
      auto [r, c] = to_board_move(n, chosen, to_move);
      bool end = false;
      if (!board.select(r, c, to_move, end))
        throw std::runtime_error("self-play: illegal move");
      if (end)
      {
        winner = to_move;
        break;
      }
      to_move = other(to_move);
    }

    std::vector<Example> examples;
    for (auto& rec : records)
    {
      float z = rec.player == winner ? 1.0f : -1.0f;
      // The example and its 180 degree rotation
      Example rot{std::vector<float>(rec.planes.size()),
                  std::vector<float>(n * n), z};
      for (uint i = 0; i < n * n; ++i)
      {
        uint j = rotate180(n, i);
        rot.pi[j] = rec.pi[i];
        for (int k = 0; k < hexnn::input_planes; ++k)
          rot.planes[j * hexnn::input_planes + k] =
              rec.planes[i * hexnn::input_planes + k];
      }
      examples.push_back({std::move(rec.planes), std::move(rec.pi), z});
      examples.push_back(std::move(rot));
    }
    return {std::move(examples), winner};
  }

  // Returns (total number of moves, number of games won by Blue)
  std::pair<uint, uint> self_play()
  {
    std::atomic<uint> next{0}, total_moves{0}, blue_wins{0};
    auto worker = [&](uint seed)
    {
      std::mt19937 gen(seed);
      while (next.fetch_add(1) < cfg.games)
      {
        auto [examples, winner] = play_game(gen);
        total_moves += examples.size() / 2;
        if (winner == blue_player) ++blue_wins;
        std::lock_guard<std::mutex> lock(buffer_mutex);
        for (auto& e : examples) buffer.push_back(std::move(e));
        while (buffer.size() > cfg.buffer_size) buffer.pop_front();
      }
    };
    std::vector<std::thread> pool;
    for (uint t = 0; t < cfg.threads; ++t)
      pool.emplace_back(worker, seed_gen());
    for (auto& th : pool) th.join();
    return {total_moves.load(), blue_wins.load()};
  }

  // Returns the average (policy loss, value loss) over the training steps
  std::pair<double, double> train()
  {
    if (buffer.empty()) return {0, 0};
#ifdef HEX_USE_TORCH
    if (torch_model) return train_torch();
#endif
    const uint T = cfg.threads;
    std::vector<std::vector<float>> grads(T,
                                          std::vector<float>(net.num_params()));
    std::vector<double> pl(T), vl(T);
    double total_pl = 0, total_vl = 0;
    std::uniform_int_distribution<size_t> pick(0, buffer.size() - 1);
    std::vector<size_t> batch(cfg.batch);

    for (uint step = 0; step < cfg.steps; ++step)
    {
      for (auto& b : batch) b = pick(seed_gen);
      auto worker = [&](uint t)
      {
        std::fill(grads[t].begin(), grads[t].end(), 0.0f);
        pl[t] = vl[t] = 0;
        auto ws = net.make_workspace();
        for (size_t k = t; k < batch.size(); k += T)
        {
          const Example& e = buffer[batch[k]];
          std::copy(e.planes.begin(), e.planes.end(), ws.input.begin());
          net.forward(ws);
          auto [p, v] = net.backward(ws, e.pi.data(), e.z, grads[t]);
          pl[t] += p;
          vl[t] += v;
        }
      };
      std::vector<std::thread> pool;
      for (uint t = 1; t < T; ++t) pool.emplace_back(worker, t);
      worker(0);
      for (auto& th : pool) th.join();

      for (uint t = 1; t < T; ++t)
        for (size_t i = 0; i < grads[0].size(); ++i) grads[0][i] += grads[t][i];
      for (auto& g : grads[0]) g /= batch.size();
      adam.step(net.params, grads[0]);
      for (uint t = 0; t < T; ++t)
      {
        total_pl += pl[t];
        total_vl += vl[t];
      }
    }
    double count = double(cfg.steps) * cfg.batch;
    return {total_pl / count, total_vl / count};
  }

#ifdef HEX_USE_TORCH
  // Same as train() with LibTorch (AdamW on the whole batch at once); the
  // C++ network 'net' is then updated, to be saved
  std::pair<double, double> train_torch()
  {
    const size_t P = n * n, S = P * hexnn::input_planes;
    std::uniform_int_distribution<size_t> pick(0, buffer.size() - 1);
    std::vector<float> planes(cfg.batch * S), pi(cfg.batch * P), z(cfg.batch);
    double total_pl = 0, total_vl = 0;
    for (uint step = 0; step < cfg.steps; ++step)
    {
      for (uint k = 0; k < cfg.batch; ++k)
      {
        const Example& e = buffer[pick(seed_gen)];
        std::copy(e.planes.begin(), e.planes.end(), planes.begin() + k * S);
        std::copy(e.pi.begin(), e.pi.end(), pi.begin() + k * P);
        z[k] = e.z;
      }
      auto [p, v] = torch_model->train_step(planes, pi, z);
      total_pl += p;
      total_vl += v;
    }
    net = torch_model->to_hexnet();
    double count = double(cfg.steps) * cfg.batch;
    return {total_pl / count, total_vl / count};
  }
#endif
};

}  // namespace az

#endif  // HEX_ALPHAZERO_TRAINER_H
