/*
 * Train an AlphaZero network for Hex by self-play.
 *
 *   ./alphazero_train -s 5 -i 40 -o Models/alphazero_5x5.bin
 *
 * On a GPU (LibTorch build, see the Makefile):
 *   ./alphazero_train -s 7 --device cuda -t 32 -o Models/alphazero_7x7.bin
 *
 * The model file can then be used by the game:
 *   ./hex -s 5 -m "ALPHAZERO{model:Models/alphazero_5x5.bin}"
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include "hex_alphazero_trainer.h"

static void usage(const char* prog)
{
  az::TrainConfig d;
  std::cout
      << "Usage: " << prog << " [OPTIONS]\n"
      << "Train an AlphaZero policy/value network for Hex by self-play.\n\n"
      << "Network (ignored with --resume, which keeps the model's shape):\n"
      << "  -s, --size N           board size (default " << d.net.board_size
      << ")\n"
      << "      --channels N       channels of the residual trunk (default "
      << d.net.channels << ")\n"
      << "      --blocks N         residual blocks (default " << d.net.blocks
      << ")\n"
      << "      --value-hidden N   hidden units of the value head (default "
      << d.net.value_hidden << ")\n\n"
      << "Training:\n"
      << "  -i, --iterations N     iterations (default " << d.iterations
      << ")\n"
      << "  -g, --games N          self-play games per iteration (default "
      << d.games << ")\n"
      << "      --sims N           simulations per move in self-play "
         "(default "
      << d.simulations << ")\n"
      << "      --temp-moves N     moves sampled with temperature 1 "
         "(default "
      << d.temperature_moves << ")\n"
      << "      --buffer N         replay buffer size in examples (default "
      << d.buffer_size << ")\n"
      << "      --steps N          mini-batches per iteration (default "
      << d.steps << ")\n"
      << "      --batch N          mini-batch size (default " << d.batch
      << ")\n"
      << "      --lr X             Adam learning rate (default " << d.lr
      << ")\n"
      << "  -t, --threads N        threads (default " << d.threads << ")\n"
      << "      --device D         native (default), or with the LibTorch "
         "build (make TORCH=1):\n"
      << "                         cpu, cuda or cuda:N (GPU: use many more "
         "threads than\n"
      << "                         cores, e.g. -t 32, the threads mostly "
         "wait for the GPU)\n"
      << "      --search-batch N   leaves evaluated together by each search "
         "(default:\n"
      << "                         1 native, min(16, sims / 16) LibTorch)\n"
      << "      --hours H          time budget: stops before an iteration "
         "that would end\n"
      << "                         after H hours (default: no limit)\n"
      << "      --seed N           random seed (default: random)\n\n"
      << "Evaluation against MCTS:\n"
      << "      --eval-every N     every N iterations, 0 to disable (default "
      << d.eval_every << ")\n"
      << "      --eval-games N     games, colors alternate (default "
      << d.eval_games << ")\n"
      << "      --eval-sims N      AlphaZero simulations per move (default "
      << d.eval_simulations << ")\n"
      << "      --eval-mcts N      MCTS iterations_factor (default "
      << d.eval_mcts_factor << ")\n\n"
      << "Files:\n"
      << "  -o, --output FILE      model file, saved after every iteration "
         "(default "
      << d.output << ")\n"
      << "  -r, --resume FILE      start from the weights of a model file "
         "(new replay\n"
      << "                         buffer and optimiser state)\n"
      << "      --checkpoint FILE  checkpoint (model, optimiser state, replay "
         "buffer,\n"
      << "                         iteration number), written every "
      << d.checkpoint_every << " iterations\n"
      << "                         and when the training stops\n"
      << "      --checkpoint-every N\n"
      << "      --continue FILE    continue exactly where a checkpoint "
         "stopped: -i is\n"
      << "                         then the total number of iterations; "
         "the network\n"
      << "                         options are ignored\n";
}

int main(int argc, char* argv[])
{
  az::TrainConfig cfg;
  try
  {
    for (int i = 1; i < argc; ++i)
    {
      std::string a = argv[i];
      auto value = [&]() -> std::string
      {
        if (i + 1 >= argc) throw std::runtime_error(a + " requires a value");
        return argv[++i];
      };
      auto num = [&]() { return static_cast<uint>(std::stoul(value())); };
      if (a == "-h" || a == "--help")
      {
        usage(argv[0]);
        return 0;
      }
      else if (a == "-s" || a == "--size")
        cfg.net.board_size = num();
      else if (a == "--channels")
        cfg.net.channels = num();
      else if (a == "--blocks")
        cfg.net.blocks = num();
      else if (a == "--value-hidden")
        cfg.net.value_hidden = num();
      else if (a == "-i" || a == "--iterations")
        cfg.iterations = num();
      else if (a == "-g" || a == "--games")
        cfg.games = num();
      else if (a == "--sims")
        cfg.simulations = num();
      else if (a == "--temp-moves")
        cfg.temperature_moves = num();
      else if (a == "--buffer")
        cfg.buffer_size = num();
      else if (a == "--steps")
        cfg.steps = num();
      else if (a == "--batch")
        cfg.batch = num();
      else if (a == "--lr")
        cfg.lr = std::stod(value());
      else if (a == "-t" || a == "--threads")
        cfg.threads = std::max(1u, num());
      else if (a == "--device")
        cfg.device = value();
      else if (a == "--search-batch")
        cfg.search_batch = num();
      else if (a == "--hours")
        cfg.hours = std::stod(value());
      else if (a == "--seed")
        cfg.seed = num();
      else if (a == "--eval-every")
        cfg.eval_every = num();
      else if (a == "--eval-games")
        cfg.eval_games = num();
      else if (a == "--eval-sims")
        cfg.eval_simulations = num();
      else if (a == "--eval-mcts")
        cfg.eval_mcts_factor = num();
      else if (a == "-o" || a == "--output")
        cfg.output = value();
      else if (a == "-r" || a == "--resume")
        cfg.resume = value();
      else if (a == "--checkpoint")
        cfg.checkpoint = value();
      else if (a == "--checkpoint-every")
        cfg.checkpoint_every = num();
      else if (a == "--continue")
        cfg.continue_from = value();
      else
        throw std::runtime_error("unknown option " + a + " (see --help)");
    }
    if (!cfg.resume.empty() && !cfg.continue_from.empty())
      throw std::runtime_error("--resume and --continue exclude each other");
    if (cfg.net.board_size < 3 || cfg.net.board_size > 19)
      throw std::runtime_error("board size must be between 3 and 19");

    az::Trainer trainer(cfg);
    trainer.run();
  }
  catch (const std::exception& e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
