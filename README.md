# hex-ai
This repository contains code I wrote for the course [C++ For C Programmers, Part B](https://www.coursera.org/learn/c-plus-plus-b) delivered by the University of California Santa Cruz on Coursera.

The purpose is to implement the [Hex game](https://en.wikipedia.org/wiki/Hex_(board_game)) where two human players can play against each other or a human plays against the machine or the machine plays against itself.

For the machine to play, I implemented 5 methods in what I call machine engines:  
The engines are named:
- `HexMachineDummy` - Random moves
- `HexMachineBF` - Brute-force search
- `HexMachineMcIA` - Monte Carlo simulation
- `HexMachineMCTS` - Monte Carlo Tree Search
- `HexMachineAlphaZero` - Tree search guided by a neural network trained by self-play (see the [AlphaZero](#alphazero) section)

> Examples are given in `main.cpp` on how to select the machine engine(s).

I will explain each of them below in the **Code explanations** section.

## Compilation
### Clean
```bash
make clean
```

### Build
```bash
make         # builds the game (hex) and the AlphaZero trainer (alphazero_train)
make test    # AlphaZero tests (network gradients, encoding, tree search)
```

To run AlphaZero on a GPU, build with LibTorch (see [AlphaZero on a GPU](#alphazero-on-a-gpu)):
```bash
make TORCH=1   # uses the installed PyTorch (pip install torch)
```

### Options
The default build is optimised (`-O2`). Defining `_DEBUG` in the Makefile makes every move cross-check the Union-Find result against a Dijkstra search, which is useful when changing the board logic but slows the engines down by about two orders of magnitude.

In the Makefile:  
If you wish to use ncurses instead of the default terminal uncomment the lines:  
```bash
#CPPFLAGS += -D_NCURSES  
#LIBS += -lncurses  
```

If you want to enable brute-force fallback for Monte Carlo when few positions remain, uncomment:
```bash
#CPPFLAGS += -D_BF_SUP=20
```

Here are examples of 6x6 boards at the end of some games without and with ncurses.

#### Without ncurses
```text
Blue Player won! (the b's show the winning path)
   0   1   2   3   4   5   6
 0 R - B - B - R - R - b - b 0
    \ / \ / \ / \ / \ / \ / \
   1 R - B - B - R - b - R - . 1
      \ / \ / \ / \ / \ / \ / \
     2 B - . - R - R - b - R - R 2
        \ / \ / \ / \ / \ / \ / \
       3 R - . - b - b - R - B - R 3
          \ / \ / \ / \ / \ / \ / \
         4 . - b - . - . - R - . - B 4
            \ / \ / \ / \ / \ / \ / \
           5 . - b - R - B - R - B - R 5
              \ / \ / \ / \ / \ / \ / \
             6 b - . - R - R - . - B - B 6
                0   1   2   3   4   5   6
```

In a terminal the plain version draws the stones in color: Blue in blue, Red in red, the winning path in reverse video, and the row numbers (Blue's West and East sides) in blue and the column numbers (Red's North and South sides) in red. Colors are only used when the output is a terminal, not a file or a pipe, and setting the `NO_COLOR` environment variable turns them off.

![terminal_colors_example](./Images/terminal_colors.png "Colors in a plain terminal")

#### With ncurses
![ncurses_board_example](./Images/ncurses_board_example.png "With ncurses")

> **Note**:
The code for the **User Interface** is in `hex_ui.h`. The game can also be played in a web browser, see [In a Browser](#in-a-browser).

## To Play
Everything is set on the command line (see [Command Line Options](#command-line-options) below, or `./hex -h`); without options, `./hex` starts a game between two human players on a 7x7 board.

The players are given in the order of the colors, Blue (who starts) first: `-m ENGINE` is a human playing Blue against the engine, `-m "(ENGINE, HUMAN)"` a human playing Red, and `-r` draws the colors at random. A move is entered as its row and column, e.g. `2 3` then <enter>.

Below is an example, a human playing Blue against the provided 5x5 AlphaZero model (2 threads, 300 ms per move); the human's move `2 2` is typed after the prompt:
```text
./hex -s 5 -t 2 -m "AZ{model:Models/alphazero_5x5.bin,time_ms:300}"

*** Hex Game Configuration ***
Board size: 5x5
Blue Player: Human
Red Player:  AlphaZero (threads: 2)
Quiet mode: no
******************************

You play Blue. You start.
To win you must create a path between West and East.
Your opponent must build a path between North and South.

   0   1   2   3   4
 0 . - . - . - . - . 0
    \ / \ / \ / \ / \
   1 . - . - . - . - . 1
      \ / \ / \ / \ / \
     2 . - . - . - . - . 2
        \ / \ / \ / \ / \
       3 . - . - . - . - . 3
          \ / \ / \ / \ / \
         4 . - . - . - . - . 4
            0   1   2   3   4
Blue player selects a position (Example for row 0 column 1 enter: 0 1 <enter> ):
2 2
   0   1   2   3   4
 0 . - . - . - . - . 0
    \ / \ / \ / \ / \
   1 . - . - . - . - . 1
      \ / \ / \ / \ / \
     2 . - . - B - . - . 2
        \ / \ / \ / \ / \
       3 . - . - . - . - . 3
          \ / \ / \ / \ / \
         4 . - . - . - . - . 4
            0   1   2   3   4
Red AlphaZero: 2854 simulations in 2 thread(s), move (3,0), estimated chance of winning 0%
Duration : 0 s 301016 us
   0   1   2   3   4
 0 . - . - . - . - . 0
    \ / \ / \ / \ / \
   1 . - . - . - . - . 1
      \ / \ / \ / \ / \
     2 . - . - B - . - . 2
        \ / \ / \ / \ / \
       3 R - . - . - . - . 3
          \ / \ / \ / \ / \
         4 . - . - . - . - . 4
            0   1   2   3   4
...
```
Blue wins 5x5 by taking the center, and the network knows it: after `2 2` it gives Red a 0% chance of winning.

### Command Line Options
The program supports several command-line options for automated testing and benchmarking:

```bash
# Human (Blue) vs Dummy AI
./hex -m DUMMY

# Dummy AI (Blue) vs human (Red)
./hex -m "(DUMMY, HUMAN)"

# Dummy vs Brute Force
./hex -m "(DUMMY, BRUTE_FORCE)"

# Brute Force vs Monte Carlo
./hex -m "(BRUTE_FORCE, MC)"

# Monte-Carlo vs Monte-Carlo Tree Search
# with selection strategy for MCTS set to WIN_RATE
./hex -m "(MC, MCTS{strategy:WIN_RATE})"

# 5 games with different AIs: (MC and MCTS)
# with 4 threads for MC and 7 threads for MCTS
./hex -g 5 -t 4 -m "(MCTS{threads:7}, MONTE_CARLO)"

# Human vs Monte-Carlo AI on 11x11 board, 4 threads
./hex -s 11 -m "MC{threads:4}"

# Benchmark: 100 AI vs AI games on 7x7 board
./hex -s 7 -g 100 -q -m "(MCTS, MONTE_CARLO)"

# Fair benchmark: same thinking time per move (500 ms) and colors swapped
# at every game
./hex -s 7 -g 20 -q -a -m "(MCTS{time_ms:500}, MC{time_ms:500})"

# Compare two configurations of the same engine (names appear in the stats)
./hex -s 7 -g 20 -q -a -m "(MCTS{time_ms:300,name:VL}, MCTS{time_ms:300,virtual_loss:0,name:noVL})"
```

Available options:
- `-s, --size SIZE` - Board size (default: 7)
- `-t, --threads THREADS` - Default threads for AI (default: hardware_concurrency)
- `-g, --games GAMES` - Number of games to play (default: 1)
- `-q, --quiet` - Quiet mode - disable most output (statistics only)
- `-a, --alternate` - Swap colors at every game (games 1, 3, ... as given, games 2, 4, ... swapped). Blue always moves first, which is a big advantage in Hex, so use this with an even number of games when comparing engines
- `-r, --random-order` - Randomly choose the colors at each game (cannot be combined with `-a`)
- `-m, --machines CONFIG` - Machine configuration (default: HUMAN,HUMAN)
   Examples:
   - MC                    (Human vs Monte Carlo AI)
   - MCTS                  (Human vs MCTS AI)
   - DUMMY                 (Human vs Dummy AI)
   - BRUTE_FORCE           (Human vs Brute Force AI)
   - (MC, MCTS)            (MC AI vs MCTS AI)
   - (MCTS{strategy:WIN_RATE}, MC{threads:4})
   - (MCTS{strategy:WIN_RATE,time_ms:1000}, MC{time_ms:1000})

   Engine parameters (inside braces, separated by commas):
   - any engine: `threads:N`, `name:NAME` (name used in messages and statistics, no `_`)
   - MCTS: `strategy:VISITS|WIN_RATE`, `iterations_factor:N` (default 200), `time_ms:N` (thinking time per move, overrides `iterations_factor`), `virtual_loss:N` (default 1, 0 disables it)
   - MC: `time_ms:N` (thinking time per move, overrides the bell-curve number of runs)
- `-h, --help` - Show help message

In quiet mode, the program collects detailed statistics about engine performance including win rates, move times, and efficiency metrics, which are exported to CSV for analysis.

Below is a screen record of a party on a 9x9 board with the machine playing against itself with the 2 engines being objects of type `HexMachineMcIA`.  
![video](./Video/screen_record_hex9.gif)

## In a Browser
The engines also run in a web page, compiled to WebAssembly: <https://cl-bzh.github.io/hex-ai/> (published by the workflow `.github/workflows/web.yml` at every push to `main`). Choose the board size, who plays Blue and Red (a human, Dummy, MC, MCTS or AlphaZero, so a human against an engine, two humans, or two engines) and the engines' thinking time; click a cell to play. After each engine move, the page gives the engine's estimated chance of winning and the number of simulations (playouts for MC) it ran. AlphaZero plays on the board sizes it has a model for: 4, 5, 7 and 9.

![web_page](./Images/web_page.png "The web page: a human (Blue) against AlphaZero (Red) on 7x7")

The **Analysis** setting shows what the engines think:
- *Engine's search*: on the board, right after an engine's move, the shading shows its search: for MCTS and AlphaZero the share of the simulations given to each move (they play the most visited one), for MC its estimated chance of winning with each move (every move gets about the same number of playouts, and MC plays the best estimate). The five most important cells are labelled, and the tooltip gives every cell's numbers.
- *AlphaZero network* (boards 4, 5, 7 and 9): the shading shows the network's prior for the player to move, in any game (also between humans): where it would play before any search, which is where AlphaZero's search starts looking, with the network's estimate of that player's chance of winning. It changes after every move, so it also works as a hint for a human player.
- In both modes, below the board, a chart follows Blue's chance of winning as each engine estimates it after its moves, one line per engine (with a table of the same numbers). The two lines can disagree for a long time: in the game below, AlphaZero (Red) saw its win at move 6, while MCTS (Blue) realized it only gradually, over the next ten moves.

![web_analysis](./Images/web_analysis.png "Analysis: MCTS (Blue) against AlphaZero (Red) on 7x7")

The page searches on several cores (the *Cores* setting, by default all of them up to 8): each core runs its own copy of the engines (a Web Worker with its own WebAssembly instance and its own copy of the game), all of them search the same position independently, and their statistics are added up move by move: the visits and expected wins for MCTS and AlphaZero, which then play the most visited move, and the path qualities for MC, which plays the move with the best estimate. This is how the C++ AlphaZero engine combines its threads (independent searches added at the root; the C++ MCTS shares one tree between its threads instead), so the number of simulations grows with the number of cores. WebAssembly threads sharing one tree would need the page to be served with cross-origin isolation headers, which GitHub Pages does not send.

On one core the engines search less than `./hex` with several threads. Per core and per second, on an empty 9x9 board: about 60 000 to 80 000 MCTS simulations, 10 000 to 13 000 MC playouts and 60 to 75 AlphaZero simulations (one network evaluation each); about 3 000 AlphaZero simulations on 5x5 and 200 on 7x7. With 2 cores, the page ran 140 000 MCTS simulations, 24 000 MC playouts and 105 AlphaZero simulations in one second on 9x9.

To build and test it locally (needs [Zig](https://ziglang.org)'s C++ compiler, `pip install ziglang`, and Node):
```bash
make web-test                       # builds Web/site/ and runs the tests
python3 -m http.server -d Web/site  # then open http://localhost:8000
```
The files are in `Web/`:
- `hex_web.cpp`: the functions the page calls (new game, play, engine search and its statistics per cell, the network's priors and estimate, undo, board, model loading).
- `build.sh`: compiles it with the engines to `hex.wasm` (WASI, no threads: `HEX_SINGLE_THREAD`, no files: `HEX_NO_FILES`) and copies the page and the models into `Web/site/`.
- `hex_engine.mjs`: loads `hex.wasm` with the few system functions it needs (clock, random numbers, console output).
- `worker.mjs`: runs the engines in a Web Worker (one per core), so that the page stays responsive while an engine thinks.
- `index.html`, `style.css`, `app.mjs`: the page, the board (SVG) and the game.
- `analysis.mjs`: the analysis view (shading of the last search or of the network's priors, chart and table of the estimates).
- `test_web.cpp` (native) and `test_wasm.mjs` (Node, on `hex.wasm`): games between all the engines, checking the rules, the winning path and undo.

## Code Explanations
The code for the colored graph I use in this project can be found in my repository [Undirected-Graph-Algorithms](https://github.com/CL-BZH/Undirected-Graph-Algorithms).  

The file `hex.h` contains the class `Hex` that is the entry point for running the Hex game.  
As can be seen in `main.cpp`, to instantiate an `Hex` object one must provide an `HexBoard` object and an `HexMachineEngine` object *(see explanations below)*.  
There can be 0, 1 or 2 human players.  
The method `prompt_player()` is called when it is the turn of the *(blue or red)* human player to play.
The method `machine_play()` is called when it is the turn of the *(blue or red)* machine player to play.

The `HexBoard` class is defined in the file `hex_board.h` and the `HexMachineEngine` class is defined in the file `hex_machine_engine.h`.  
The `HexBoard` object is in charge of the board for the Hex game.
Some of the main methods are:
- `select()`
- `draw_board()`
- `has_won()`

*(there are some more helper functions)*  

`select()` is in charge of the reservation of a cell on the board. It will prompt the player to select a position until she/he selects an empty cell on the board.  
`draw_board()` is in charge of drawing the board on the terminal.  
`has_won()` controls if the current player built a path from one side to the other. It uses the Dijkstra shortest path algorithm implemented in `shortestpath.h`. The algorithm is ran on a colored graph that represents the board.  
> Explanation on why I use a shortest path algorithm to find a winner will be given below.  

During the game (and in the engines' simulations) the end of the game is detected with a **Union-Find** structure per player (`unionfind.h`): each player's stones are merged with their same-colored neighbors and with two virtual nodes standing for the player's two borders, so the player has won as soon as the two virtual nodes are in the same set. The shortest paths are only needed to display the winning path and to compute the Monte Carlo *quality* score.

Implementation notes on performance (the engines copy the board a lot):
- the neighbors of each cell are precomputed once and shared by all copies of a board;
- the colored graph used by Dijkstra is a cache built from the cells' owners only when `has_won()` needs it, so copies that never call `has_won()` (e.g. all MCTS playouts) never build it;
- the Union-Find structures are plain arrays indexed by node id. Since a Union-Find cannot "un-merge", releasing cells (`release_board_node(s)()`) rebuilds the owner's structure from the stones still on the board.

The `HexMachineEngine` class is the interface for machine engines.  
All machine engines inherit from `HexMachineEngine` and they define the algorithms that the **machine player** (i.e. the computer) uses to play the game. Currently there are four engines:

### 1. HexMachineDummy
`HexMachineDummy` implements the 'dummy' machine where positions on the board are randomly chosen. This serves as a baseline for comparison with more sophisticated engines.

### 2. HexMachineBF (Brute-Force)
`HexMachineBF` is the 'Brute-Force' engine. This one should be used only on small boards or once there are only few available cells on the board.  
*(e.g. On a 8 cores' computer selecting the first position of a 5x5 board would take about 12 minutes, and about 5 minutes for the second position)*  

> **How it works**:  
The 'Brute-Force' engine generates all the possible states of a given board.  
That is, if there are `n` available cells on the board then all combinations of `k` cells to be given to the current player will be generated. With  
> 
> $$k = \left\lfloor\frac{n+1}{2}\right\rfloor$$
>
> For each combination, the cells that were not selected are given to the opponent.  
Then each cell is given a `quality` score that is the sum of `quality` scores obtained from each combination.  
**For one combination**, the `quality` is set to 0 if there is no path connecting the 2 edges otherwise it is equal to the sum of the inverse of the length of shortest path(s) that connect two opposite edges *(see `has_won()` in `hex_board.h` )*.  

The combinations are generated in parallel across multiple threads using a recursive `n_choose_k()` function that efficiently distributes the workload.

### 3. HexMachineMcIA (Monte Carlo)
`HexMachineMcIA` uses Monte-Carlo simulation to decide which move is the best for a given state of the board.  

> **How it works**  
For each available position:
> * Select that position temporarily
> * If this position creates a winning path, return it immediately
> * Otherwise, spawn threads to run Monte Carlo simulations:
>   - Randomly fill the remaining board positions
>   - Compute quality scores based on shortest path lengths
>   - Calculate average quality for current player and opponent
> * Compute winning probability: `player_quality / (player_quality + opponent_quality)`
> * Select position with highest winning probability

The number of Monte Carlo runs is dynamically adjusted using a bell curve of the number of available cells, centered at 7/8 of the cells (i.e. just after the opening, when there are still many candidate moves) and floored at 100 runs per candidate. Alternatively a fixed thinking time per move can be given (`MC{time_ms:N}`); it is then shared equally between the candidate moves.

> **Note**:  
There is an option to switch to **brute-force** once the number of free positions is below a certain limit (`_BF_SUP`).

### 4. HexMachineMCTS (Monte Carlo Tree Search)
`HexMachineMCTS` implements Monte Carlo Tree Search (MCTS). Flat Monte Carlo evaluates each candidate move with random games, so its estimate of a move assumes that *both* players continue at random. MCTS instead grows a search tree from the current position: for the moves that look promising it also looks at the opponent's best replies, then at its own best answers to them, and so on, and it spends its simulations where they matter.

> **See it run**: the [MCTS Visualizer](https://CL-BZH.github.io/MCTS-Visualizer/) ([repository](https://github.com/CL-BZH/MCTS-Visualizer)) shows the four phases step by step on a small two-player game, and [`Docs/mcts.pdf`](Docs/mcts.pdf) is a visual guide to MCTS applied to Hex (LaTeX source in `Docs/mcts.tex`).

**The four phases.** Each iteration (one *simulation*) goes through:
1. **Selection**: from the root (the current position), go down the tree, at each node choosing the child with the highest UCB1 score (below), until reaching a node that still has untried moves.
2. **Expansion**: add a child for one untried move (chosen at random).
3. **Simulation** (playout): finish the game with random moves from the new node. In Hex a random playout is equivalent to filling the empty cells at random and checking who is connected (there are no draws and stones are never removed), so the board is filled in one go and the winner is read from the Union-Find structure.
4. **Backpropagation**: go back up to the root, adding one visit to each node on the path, and the result to the win count of the nodes played by the winner.

After the last simulation the move played is the most visited child of the root (`strategy:VISITS`, the default), or the one with the best win rate (`strategy:WIN_RATE`).

**Two players: each one maximises its own result.** Every node stores its visits $n_i$ and wins $w_i$ *from the point of view of the player who made the move leading to it*. A child $i$ of a node visited $N$ times is scored with
$$\text{ucb}_i = \frac{w_i}{n_i} + c\,\sqrt{\frac{\ln N}{n_i}}$$
so at a node where Blue is to move, the choice maximises Blue's win rate, and at a node where Red is to move, it maximises Red's (the sampling counterpart of minimax, often called negamax). The first term exploits the moves that have done well, the second explores the moves that have been tried little. The exploration constant is currently fixed to $c=\sqrt{2}$ (see `get_exploration_constant()`); tuning it to the board size is left as future work.

**How each engine models the opponent**:

| Engine | Inside the search | Beyond the search |
|---|---|---|
| Monte Carlo (`HexMachineMcIA`) | no tree: each candidate move is evaluated directly | both players play at random |
| MCTS (`HexMachineMCTS`) | the opponent plays to win (UCB1) | random playout |
| AlphaZero (`HexMachineAlphaZero`) | the opponent plays to win (PUCT, guided by the network) | no playout: the value network estimates the result of play as good as its own |

Implementation:
- **Tree parallelization**: all threads work on a single shared tree; expansion of a node is protected by a per-node mutex, and visit/win counters are updated atomically (`std::atomic` and a custom `AtomicDouble`)
- **Virtual loss**: when a thread goes down through a node, that node temporarily counts one extra visit with no win (`virtual_loss`, default 1). Other threads then see a lower win rate there and explore other branches instead of all following the same path; the virtual loss is removed before the real result is backpropagated
- **Configurable budget**: the number of iterations is `board_size² × iterations_factor` scaled by the fraction of empty cells (`iterations_factor` defaults to 200 and can be set with `MCTS{iterations_factor:N}`), or the search runs for a fixed time per move (`MCTS{time_ms:N}`)
- **Rewards**: binary win/loss outcomes

When MCTS and flat Monte Carlo are given the same thinking time per move, MCTS is clearly stronger: on 7x7 with 500 ms per move and colors swapped at every game, MCTS won 18 games out of 20 (9 out of 10 with each color):
```bash
./hex -s 7 -g 20 -q -a -t 2 -m "(MCTS{time_ms:500}, MC{time_ms:500})"
```
With the default budgets (no `time_ms`) flat Monte Carlo thinks much longer per move than MCTS, so compare engines with `time_ms` and `-a`.

## Statistics and Analysis
The framework includes comprehensive statistics collection (`hex_statistics.h`) that tracks:
- Win rates for each engine and starting position
- Average move times
- Number of moves per game
- Efficiency metrics (win rate per second of thinking time)

In quiet mode (`-q` flag), statistics are exported to CSV format for further analysis. A Jupyter notebook is provided for visualizing and comparing engine performance.

## Performance Characteristics
- **Dummy**: Fastest, random moves
- **Brute-Force**: Exact (exhaustive) evaluation of every possible filling of the board, i.e. the limit of the Monte Carlo engine with infinitely many runs. It is *not* a minimax search, so it does not play perfectly; exponentially slow, only practical for very small boards
- **Monte Carlo**: Good balance of speed and quality, parallelizable
- **MCTS**: Builds a search tree, so it takes the opponent's best replies into account; strongest when given the same time as Monte Carlo
- **AlphaZero**: Needs a trained model for the board size; each simulation costs a network evaluation (about 3,600 per second on one core for the 5x5 model, many more on a GPU with batched evaluations), but the network's priors and values make each simulation far more useful than a random playout

## AlphaZero
`HexMachineAlphaZero` replaces the random playouts of MCTS by a neural network that, for a position, returns
- a **policy** $p(a\mid s)$: a probability for each empty cell, used as prior to guide the search;
- a **value** $v(s)\in[-1,1]$: the expected result for the player to move.

The network is trained only by playing against itself (self-play), as in [AlphaZero](https://arxiv.org/abs/1712.01815). Everything is plain C++20, with no machine learning library; LibTorch is only needed to run the network on a GPU ([AlphaZero on a GPU](#alphazero-on-a-gpu)).

### Usage
```bash
make
# Train a 5x5 model (25 to 45 minutes on 2 cores with these settings)
./alphazero_train -s 5 -i 60 -g 60 --sims 120 --temp-moves 6 --steps 150 \
                  --buffer 30000 -o Models/my_5x5.bin
./alphazero_train --help              # all options (network size, Adam, evaluation, ...)
./alphazero_train -r Models/my_5x5.bin -o Models/my_5x5.bin -i 20   # continue training

# Play against it, or let it play against MCTS
./hex -s 5 -m "ALPHAZERO{model:Models/alphazero_5x5.bin}"
./hex -s 5 -g 20 -q -a -t 1 -m "(AZ{model:Models/alphazero_5x5.bin,time_ms:30}, MCTS{time_ms:30})"
```
Engine parameters: `model` (required), `simulations` (default 400), `time_ms` (overrides `simulations`), `c_puct` (default 1.5), `threads` (independent searches whose root visit counts are added), `device` (`native`, or with the LibTorch build `cpu`, `cuda`, `cuda:N`) and `batch` (leaves evaluated together by a search, default 1 with `native` and 8 with LibTorch).
A model only plays on the board size it was trained for. Four models are provided in `Models/`: `alphazero_4x4.bin`, `alphazero_5x5.bin`, `alphazero_7x7.bin` and `alphazero_9x9.bin`.

### Files
| File | Content |
|---|---|
| `hex_neural_network.h` | The network (forward and backward passes) and the Adam optimiser |
| `hex_alphazero.h` | Board encoding, evaluators and the PUCT tree search (sequential or batched) |
| `hex_torch_network.h` | LibTorch version of the network, and the server that batches the evaluations of all the search threads (only in the `make TORCH=1` build) |
| `hex_machine_alphazero.h` | The game engine (`HexMachineEngine` interface) |
| `hex_alphazero_trainer.h`, `alphazero_train.cpp` | Self-play training |
| `Tests/test_alphazero.cpp` | `make test`: gradient check, encoding and search tests (also batched), solver sanity checks; with `TORCH=1`, the LibTorch network against the C++ one |
| `Tests/hex_solver.h`, `Tests/alphazero_oracle.cpp` | Exact solver for boards up to 4x4, and `make alphazero_oracle`: compares a model's moves with perfect play |

### How it works
**One network for both colors.** Blue connects West-East and Red North-South. Transposing the board, $(r,c)\mapsto(c,r)$, preserves the Hex adjacency and exchanges the two goals. So the position is always given to the network from the point of view of the player to move, transposed when Red is to move: the player to move always connects West-East.

**Input.** 4 planes per cell: stones of the player to move, stones of the opponent, empty cells, and a constant plane of ones (outside the board the input is zero, so this plane lets the network see the borders).

**Network.** A small residual network. Its convolutions are *hexagonal*: the kernel covers a cell and its 6 neighbours on the Hex board (7 weights per input/output channel pair) instead of a 3x3 square. The trunk (one convolution then residual blocks) is followed by a policy head (1x1 convolution, fully connected layer, softmax over the empty cells) and a value head (1x1 convolution, two fully connected layers, $\tanh$). The provided 5x5 model has 32 channels and 2 residual blocks (32,831 parameters). The gradients are computed by hand and checked against finite differences by `make test`.

The 1x1 convolutions that start the two heads are linear. In the first models (file format `HEXAZ001`, which includes the provided 4x4 and 5x5 models, still read as before) each was followed by a ReLU. With only 2 (policy) and 1 (value) channels and no normalisation, these ReLUs can all die early in training: the first 7x7 GPU training (64 channels, 4 blocks, searches in batches of 16 leaves) ended with every one of them at 0, so its value was a constant and its policy did not depend on the position (value loss stuck at 1.000 for 200 iterations). AlphaZero avoids this with batch normalisation; here the projections are simply linear (file format `HEXAZ002`).

**Search (PUCT).** Each node stores $N$ (visits) and $W$ (sum of values) from the point of view of the player who made the move leading to it, as in `HexMachineMCTS`. At a node visited $N$ times the search goes to the child maximizing
$$Q(a) + c_{puct}\,P(a)\,\frac{\sqrt{N}}{1+N(a)},\qquad Q(a)=\frac{W(a)}{N(a)}$$
where $P(a)$ is the network's prior. A new leaf is evaluated by the network, whose value $v$ is for the player to move there, i.e. $-v$ for the player who moved to the leaf; a winning move gives $+1$. The value then changes sign at each level during the backup. The move played is the most visited one.

**Training.** Each iteration:
1. *Self-play*: the current network plays games against itself. At each move a search runs (with Dirichlet noise on the root priors), and for the first moves the move is sampled in proportion to the visit counts so that games differ. Each position gives an example $(s,\pi,z)$: the position, the normalised visit counts $\pi$ (the search's improved policy) and the final result $z=\pm1$ for the player to move. The example is also added rotated by 180 degrees, a symmetry of Hex.
2. The examples go into a replay buffer holding the most recent ones.
3. *Training*: mini-batches drawn from the buffer, loss $-\sum_a \pi(a)\log p(a\mid s) + (z-v(s))^2$, Adam with weight decay.
4. The model is saved, and regularly evaluated against `HexMachineMCTS`.

### AlphaZero on a GPU
Each simulation of the search needs one network evaluation, and a GPU is only useful if it evaluates many positions at once. Two things make the batches:

1. **Batched search** (`hex_alphazero.h`). With a batch size $B>1$ a search descends the tree up to $B$ times before evaluating the leaves it reached in one call. So that the descents spread over different leaves, every node on the path of a leaf waiting for its evaluation counts a *virtual loss* (one more visit, lost for the player who moved there), removed when the real value is backed up. If a descent still reaches a leaf already in the batch, the batch is evaluated as it is. With $B=1$ this is exactly the sequential search.
2. **Batch server** (`hex_torch_network.h`). All the search threads (self-play games, or the `threads` of the engine) send their batches to one server thread, which runs a single forward pass for all the requests waiting (as soon as every thread is waiting, or after 2 ms). With many threads the GPU then sees batches of hundreds of positions.

The LibTorch network is the same network as `hex_neural_network.h` (same layers, same parameter order), so model files are interchangeable: a model trained on a GPU is played by the plain C++ build and the other way round. `make TORCH=1 test` checks that both give the same policy, value and gradients (to about $10^{-6}$).

```bash
make TORCH=1                      # LibTorch from the installed PyTorch (as on Kaggle and Colab)
make TORCH=1 LIBTORCH=/path/to/libtorch   # or the unzipped C++ LibTorch from pytorch.org
make TORCH=1 test

# Training: many threads (they mostly wait for the GPU), batches of 16 leaves per search
# (--hours: stop before an iteration that would end after this time budget)
./alphazero_train -s 7 --device cuda -t 32 --search-batch 16 -i 200 --hours 2 \
    --channels 64 --blocks 4 -o Models/my_7x7.bin --checkpoint my_7x7.ckpt
# Later (another session, another week): continue exactly where it stopped,
# up to 400 iterations in total (same replay buffer, optimiser state, counter)
./alphazero_train -s 7 --device cuda -t 32 -i 400 --hours 2 \
    --continue my_7x7.ckpt -o Models/my_7x7.bin --checkpoint my_7x7.ckpt
# Playing
./hex -s 7 -m "AZ{model:Models/my_7x7.bin,device:cuda,threads:4,time_ms:500}"
```
`--device` / `device:` is `native` (the plain C++ network, the default), `cpu` (LibTorch on the CPU) or `cuda` / `cuda:N`. Switching between `make` and `make TORCH=1` rebuilds everything. In the LibTorch build each training iteration also prints the number of evaluations and the average number of positions per forward pass.

Batching also pays off without a GPU: on the 2-core machine used for the tests, a short 4x4 training (25 iterations of 40 games, 80 simulations per move) took 98 s with the plain C++ network (2 threads), 145 s with LibTorch on the CPU without batching (2 threads), and 23 s with LibTorch on the CPU with 16 threads and batches of 16 leaves (112 positions per forward pass on average). With such short trainings the quality of the model varies a lot from one run to the next (the search found a winning move in 75% to 98% of the solver's positions, with either network), so these runs only show that the LibTorch training learns as the C++ one does.

### Results
On **4x4** the exact solver gives the perfect move, so the model can be checked against perfect play: in 219 random positions where the player to move can force a win, a winning move is chosen by
| Player | Winning move found |
|---|---|
| random legal move | 43% |
| PUCT search without network (uniform priors, value 0), 100 simulations | 48% |
| plain MCTS engine (about 200 playouts) | 80% |
| network alone (most probable move, no search) | 87% |
| AlphaZero search, 100 simulations | 96% |

On **5x5** the provided model (`Models/alphazero_5x5.bin`, trained with `alphazero_train` and the settings shown in [Usage](#usage): 60 iterations, about 45 minutes on 2 cores of a Kaggle CPU session) won its evaluations against MCTS with a fixed budget of 1,000 iterations per move 9 or 10 times out of 10 from iteration 20 on.

On **7x7** the provided model (`Models/alphazero_7x7.bin`, 64 channels, 4 residual blocks, 240,055 parameters) was trained on a Kaggle T4 GPU with the LibTorch build: 923 iterations of 100 self-play games at 400 simulations per move in the 4.5 h budget (about 17 s per iteration, 230 positions per GPU batch). It lost all its evaluations against MCTS (about 2,000 iterations per move) up to iteration 20, won 7/10 at iteration 30 and 9 or 10/10 from iteration 40 on.

On **9x9** the provided model (`Models/alphazero_9x9.bin`, 64 channels, 6 residual blocks, 365,399 parameters) was trained the same way in two Kaggle sessions, the second one continuing the first from its checkpoint: 513 iterations of 100 self-play games at 400 simulations per move in about 8 h (1.1 h + 7 h; about 50 s per iteration, 215 positions per GPU batch, a replay buffer of 150,000 positions). It lost its first evaluations against MCTS (about 3,200 iterations per move), won 4/10 at iteration 50, and 8 to 10/10 from iteration 70 on.

**Measured at equal time per move**: C++ engines, 5x5, 200 ms per move each, one thread each, colors swapped at every game, 100 games per pair (95% Wilson intervals):

| Engine | Opponent | Win rate | 95% interval | As Blue | As Red |
|---|---|---|---|---|---|
| AlphaZero | MCTS | 57% | 47-66% | 50/50 | 7/50 |
| AlphaZero | Monte Carlo | 89% | 81-94% | 50/50 | 39/50 |
| MCTS | Monte Carlo | 78% | 69-85% | 47/50 | 31/50 |

Two more independent runs of the notebook on Kaggle (each with a new training of the network and new games) gave:

| Run | AlphaZero vs MCTS | AlphaZero vs Monte Carlo | MCTS vs Monte Carlo |
|---|---|---|---|
| 1 (table above) | 57% (Red 7/50) | 89% (Red 39/50) | 78% (Red 31/50) |
| 2 | 58% (Red 8/50) | 86% (Red 36/50) | 76% (Red 27/50) |
| 3 | 50% (Red 0/50) | 79% (Red 29/50) | 78% (Red 30/50) |

Each training settles on its own opening (the network of run 1 plays the center, the one of run 3 prefers the cells next to it on the middle row) and AlphaZero never lost as Blue in these 300 games; against MCTS the difference depends on whether the network finds MCTS's mistakes as Red.

On 5x5 the first player wins with correct play, so the *As Red* column is the telling one: it counts the games where an engine punished a losing mistake of its opponent. AlphaZero never lost as Blue, and as Red it beat MCTS 7 times while MCTS never beat it; both tree searches beat Monte Carlo as Red most of the time. AlphaZero is clearly stronger than Monte Carlo and stronger than MCTS, though the 47-66% interval shows that 100 games barely separate the two tree searches on a board this small.

**On 7x7**, with the GPU-trained model playing on one CPU core like the other engines (the network is evaluated by the plain C++ build), 200 ms per move, 400 games per pair:

| Engine | Opponent | Win rate | 95% interval | As Blue | As Red |
|---|---|---|---|---|---|
| AlphaZero | MCTS | 70% | 66-75% | 200/200 | 81/200 |
| AlphaZero | Monte Carlo | 92% | 89-94% | 200/200 | 168/200 |
| MCTS | Monte Carlo | 81% | 77-84% | 180/200 | 143/200 |

![Win rates on 7x7](Docs/strength_comparison_7x7.png)

AlphaZero won all its 400 games as Blue, and as Red it beat MCTS in 81 games out of 200 (MCTS never won as Red against it). On 5x5 it punished MCTS as Red only 7 times out of 50: on a larger board MCTS's playouts are less reliable, its losing mistakes as Blue more frequent, and the network finds them. MCTS itself is no longer sure to win as Blue against Monte Carlo (it lost 20 of these 200 games). With 400 games the intervals no longer overlap: AlphaZero > MCTS > Monte Carlo.

**On 9x9**, same conditions (200 ms per move on one CPU core, 400 games per pair):

| Engine | Opponent | Win rate | 95% interval | As Blue | As Red |
|---|---|---|---|---|---|
| AlphaZero | MCTS | 98% | 96-99% | 199/200 | 192/200 |
| AlphaZero | Monte Carlo | 100% | 99-100% | 200/200 | 200/200 |
| MCTS | Monte Carlo | 100% | 99-100% | 200/200 | 199/200 |

![Win rates on 9x9](Docs/strength_comparison_9x9.png)

On 9x9 the colors hardly matter any more: the gap between the engines is far larger than the first player's advantage, which only shows when both sides play nearly perfectly (as on 5x5). AlphaZero won 192 of its 200 games as Red against MCTS. With 81 cells, 200 ms gives MCTS too few playouts per move to evaluate the positions well. AlphaZero does even fewer simulations: one evaluation of the 9x9 network takes about 10 ms on one core, so it searches only about 20 positions per move, yet the network's priors and values are enough to win 98% of the games. At these win rates the comparison has reached its limit: separating the engines further would need stronger opponents or longer games. AlphaZero used 8 to 10% more time per move than its 200 ms (216-219 ms): its search checks the clock after each simulation, so the evaluation running at the deadline (about 10 ms) is finished after it.

### Measuring the strength
[`Notebooks/strength_comparison.ipynb`](Notebooks/strength_comparison.ipynb) trains the C++ and the Python AlphaZero and measures all the engines against each other at equal time per move (colors swapped at every game, results by color with 95% confidence intervals). It runs on Kaggle or Colab (with or without a GPU) and prints result tables ready to paste here. For boards larger than 5x5 (7x7 by default) it splits the work so that a GPU quota is spent on training only: a GPU session trains the C++ AlphaZero (`CPP_MODE = 'train'`), and a CPU session plays the games with the model committed in `Models/` (`CPP_MODE = 'games'`); the Python engines are off by default (`RUN_PYTHON`). The Python results, and why the Python AlphaZero of that run lost (two flaws of its self-play, fixed since), are in [`Alphazero-python/README.md`](Alphazero-python/README.md#strength-comparison-55-hex-measured).

### Limitations
- Boards larger than 5x5 need a GPU for the training (the 7x7 model took 4.5 h on a T4, the 9x9 one 8 h) and a bigger network.
- In self-play the first player wins almost every game (as it should on small boards), so the value head mostly sees won positions for Blue; on random 4x4 positions it predicts the winner correctly 77% of the time. Positions from a wider range of play (or the swap rule) would help.
- The search tree is not reused from one move to the next.
- The batched search changes the search a little (virtual losses steer the descents of a batch away from each other), so with `native` the default batch size is 1. The CUDA build has been used on Kaggle (PyTorch 2.11 with CUDA 13, Tesla T4) for the 7x7 and 9x9 models.

----
## To Do
- AlphaZero: time-odds matches (how much more time MCTS needs to match it), a faster network evaluation on the CPU, reuse the search tree between moves (and think during the opponent's time)
- Add the swap rule (to remove the first-player advantage)
- Add opening book support
- Implement transposition tables for graph isomorphism

