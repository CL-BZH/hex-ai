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
 */

#include <iomanip>
#include <iostream>
#include <thread>

#include "hex_alphazero.h"
#include "hex_machine_engine.h"

struct HexMachineAlphaZero : HexMachineEngine
{
  HexMachineAlphaZero(uint board_size, const std::string& model_file,
                      uint threads = 1, bool quiet_mode = false,
                      HexStatistics* stats_ptr = nullptr,
                      uint simulations = 400, uint time_ms = 0,
                      double c_puct = 1.5)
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
    double value_sum = 0;
    uint visits = 0;
    std::mutex mtx;

    auto worker = [&](uint seed)
    {
      std::mt19937 gen(seed);
      az::NetEvaluator evaluator(net);
      az::Search search(board, machine_player_id, evaluator, search_cfg, gen);
      search.run(budget, deadline);
      auto c = search.visit_counts();
      std::lock_guard<std::mutex> lock(mtx);
      for (uint i = 0; i < n * n; ++i) counts[i] += c[i];
      for (const auto& child : search.root_node().children)
      {
        value_sum += child->value_sum;
        visits += child->visits;
      }
    };

    std::vector<std::thread> pool;
    for (uint t = 1; t < threads; ++t) pool.emplace_back(worker, rd());
    worker(rd());
    for (auto& th : pool) th.join();

    uint best = 0;
    for (uint i = 1; i < n * n; ++i)
      if (counts[i] > counts[best]) best = i;
    auto move = az::to_board_move(n, best, machine_player_id);
    board_row = move[0];
    board_column = move[1];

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
  hexnn::HexNet<float> net;
  bool quiet_mode;
  uint simulations;
  uint time_ms;
  az::SearchConfig search_cfg;
};

#endif  // HEX_MACHINE_ALPHAZERO_H
