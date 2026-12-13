#ifndef HEX_MACHINE_ALPHAZERO_H
#define HEX_MACHINE_ALPHAZERO_H

/*
 * AlphaZero engine: PUCT tree search (hex_alphazero.h) guided by a trained
 * policy/value network (hex_neural_network.h), loaded from a model file
 * written by the 'alphazero_train' program.
 *
 * With several threads, each thread runs an independent search from the
 * current position (root parallelization) and the visit counts of the root
 * moves are added up before choosing the most visited move.
 *
 * 'device' chooses how the network runs: "native" (hex_neural_network.h on
 * the CPU) or, in the LibTorch build (make TORCH=1), "cpu" or "cuda[:N]".
 * With LibTorch the searches of all the threads send their batches of leaves
 * (see 'batch' and hex_alphazero.h) to one BatchServer, which evaluates them
 * together on the device.
 */

#include <iomanip>
#include <iostream>
#include <memory>

#include "hex_alphazero.h"
#include "hex_machine_engine.h"
#ifdef HEX_USE_TORCH
#include "hex_torch_network.h"
#endif

struct HexMachineAlphaZero : HexMachineEngine
{
#ifndef HEX_NO_FILES  // reads the model file (not in the WebAssembly build)
  HexMachineAlphaZero(uint board_size, const std::string& model_file,
                      uint threads = 1, bool quiet_mode = false,
                      HexStatistics* stats_ptr = nullptr,
                      uint simulations = 400, uint time_ms = 0,
                      double c_puct = 1.5, const std::string& device = "native",
                      uint batch = 0)
      : HexMachineEngine(board_size, MachineType::AlphaZero, threads,
                         stats_ptr),
        net(hexnn::HexNet<float>::load(model_file)),
        quiet_mode(quiet_mode),
        simulations(simulations),
        time_ms(time_ms)
  {
    if (static_cast<uint>(net.cfg.board_size) != board_size)
    {
      std::stringstream err;
      err << "The model " << model_file << " was trained for a "
          << net.cfg.board_size << "x" << net.cfg.board_size << " board, not "
          << board_size << "x" << board_size;
      throw std::runtime_error{err.str()};
    }
    search_cfg.c_puct = c_puct;
    az::check_device(device);
#ifdef HEX_USE_TORCH
    if (device != "native")
    {
      torch_model = std::make_unique<hextorch::TorchModel>(
          net, hextorch::parse_device(device));
      server = std::make_unique<hextorch::BatchServer>(*torch_model);
    }
#endif
    search_cfg.batch_size = batch ? batch : (device == "native" ? 1 : 8);
  }
#endif

  // The same with a network already loaded (e.g. from memory in the web
  // version, see Web/hex_web.cpp); native device only
  HexMachineAlphaZero(uint board_size, hexnn::HexNet<float> network,
                      uint threads = 1, uint simulations = 400,
                      uint time_ms = 0, double c_puct = 1.5)
      : HexMachineEngine(board_size, MachineType::AlphaZero, threads, nullptr),
        net(std::move(network)),
        quiet_mode(true),
        simulations(simulations),
        time_ms(time_ms)
  {
    if (static_cast<uint>(net.cfg.board_size) != board_size)
      throw std::runtime_error{"The model was trained for another board size"};
    search_cfg.c_puct = c_puct;
    search_cfg.batch_size = 1;
  }

  std::string get_name() const override
  {
    return label.empty() ? "AlphaZero" : label;
  }

  void get_position(HexBoard& board, uint& board_row, uint& board_column,
                    uint machine_player_id) override
  {
    auto start{std::chrono::high_resolution_clock::now()};
    auto deadline = time_ms > 0 ? std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(time_ms)
                                : std::chrono::steady_clock::time_point::max();
    uint budget = time_ms > 0 ? std::numeric_limits<uint>::max()
                              : std::max(1u, simulations / threads);

    const uint n = board_size;
    std::vector<float> counts(n * n, 0.0f);
    std::vector<double> values(n * n, 0.0);   // summed child values
    std::vector<double> priors(n * n, -1.0);  // -1: not a legal move
    double value_sum = 0;
    uint visits = 0;
    hex_mt::mutex mtx;

    auto worker = [&](uint seed)
    {
      std::mt19937 gen(seed);
      auto evaluator = make_evaluator();
      az::Search search(board, machine_player_id, *evaluator, search_cfg, gen);
      search.run(budget, deadline);
      auto c = search.visit_counts();
      hex_mt::lock_guard<hex_mt::mutex> lock(mtx);
      for (uint i = 0; i < n * n; ++i) counts[i] += c[i];
      for (const auto& child : search.root_node().children)
      {
        value_sum += child->value_sum;
        visits += child->visits;
        values[child->move] += child->value_sum;
        priors[child->move] = child->prior;
      }
    };

    std::vector<uint> seeds(threads);
    for (auto& seed : seeds) seed = rd();
    hex_mt::run_parallel(threads, [&](unsigned t) { worker(seeds[t]); });

    // The most visited move; ties broken by the value, then by the prior.
    // Ties are common in a lost position: every move then looks lost (Q near
    // -1), so the search tries each of them once (an unvisited move counts
    // as 0) and the visits are all equal. The value then keeps the engine
    // playing the move that resists best, instead of the first one.
    auto better = [&](uint i, uint j)
    {
      if (counts[i] != counts[j]) return counts[i] > counts[j];
      const double qi = counts[i] > 0 ? values[i] / counts[i] : -2.0;
      const double qj = counts[j] > 0 ? values[j] / counts[j] : -2.0;
      if (qi != qj) return qi > qj;
      return priors[i] > priors[j];
    };
    uint best = 0;
    for (uint i = 0; i < n * n; ++i)
      if (priors[i] >= 0 && (priors[best] < 0 || better(i, best))) best = i;
    auto move = az::to_board_move(n, best, machine_player_id);
    board_row = move[0];
    board_column = move[1];
    // Children store values from the root player's point of view
    last_info = MoveInfo{};
    last_info.win_chance = visits ? 0.5 * (value_sum / visits + 1.0) : -1.0;
    last_info.simulations = visits;
    last_info.cell_visits.assign(n * n, 0.0);
    last_info.cell_score.assign(n * n, 0.0);
    for (uint i = 0; i < n * n; ++i)
    {
      // Values in [-1, 1] to expected wins: (value + visits) / 2
      auto m = az::to_board_move(n, i, machine_player_id);
      last_info.cell_visits[m[0] * n + m[1]] = counts[i];
      last_info.cell_score[m[0] * n + m[1]] = 0.5 * (values[i] + counts[i]);
    }

    auto stop{std::chrono::high_resolution_clock::now()};
    if (!quiet_mode)
    {
      // Children store values from the root player's point of view
      double q = visits ? value_sum / visits : 0.0;
      std::cout << PlayersColors::color(machine_player_id)
                << " AlphaZero: " << visits << " simulations in " << threads
                << " thread(s), move (" << board_row << "," << board_column
                << "), estimated chance of winning "
                << static_cast<int>(50.0 * (q + 1.0)) << "%" << std::endl;
      print_duration(start, stop);
    }
    else if (stats != nullptr)
    {
      auto duration{
          std::chrono::duration_cast<std::chrono::microseconds>(stop - start)};
      stats->record_move_time(
          get_name() + "_" +
              std::string(machine_player_id == blue_player ? "Blue" : "Red"),
          duration);
    }
  }

private:
  std::unique_ptr<az::Evaluator> make_evaluator()
  {
#ifdef HEX_USE_TORCH
    if (server)
      return std::make_unique<hextorch::TorchEvaluator>(*server, board_size);
#endif
    return std::make_unique<az::NetEvaluator>(net);
  }

  hexnn::HexNet<float> net;
#ifdef HEX_USE_TORCH
  std::unique_ptr<hextorch::TorchModel> torch_model;
  std::unique_ptr<hextorch::BatchServer> server;
#endif
  bool quiet_mode;
  uint simulations;
  uint time_ms;
  az::SearchConfig search_cfg;
};

#endif  // HEX_MACHINE_ALPHAZERO_H
