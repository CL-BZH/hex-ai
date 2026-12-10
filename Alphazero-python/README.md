# AlphaZero for Hex: A Complete Educational Implementation

A comprehensive Python implementation of multiple AI approaches for playing the board game Hex, from simple Monte Carlo methods to state-of-the-art AlphaZero reinforcement learning.

## Table of Contents

- [Introduction](#introduction)
- [The Game of Hex](#the-game-of-hex)
- [AI Algorithms Implemented](#ai-algorithms-implemented)
- [Algorithm Comparison](#algorithm-comparison)
- [Neural Network Architecture](#neural-network-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Understanding the Code](#understanding-the-code)
- [Training AlphaZero](#training-alphazero)
- [Performance Analysis](#performance-analysis)
- [Educational Resources](#educational-resources)
- [Future Improvements](#future-improvements)

---

## Introduction

This project implements and compares three fundamentally different AI approaches for playing Hex:

1. **Pure Monte Carlo** - The simplest approach
2. **Monte Carlo Tree Search (MCTS)** - An improved tree-based method
3. **AlphaZero** - State-of-the-art deep reinforcement learning

The goal is educational: to understand how these algorithms work, why neural networks make AI stronger, and how modern game-playing systems achieve superhuman performance.

---

## The Game of Hex

### Rules

Hex is a two-player connection game played on a rhombic board (typically 5×5 to 19×19):

- **Blue player** aims to connect the left and right sides
- **Red player** aims to connect the top and bottom sides
- Players alternate placing stones on empty hexagons
- The first player to connect their sides wins
- **No draws are possible** - proven mathematically

### Why Hex is Interesting for AI

1. **Simple rules, deep strategy** - Easy to learn, difficult to master
2. **Large branching factor** - Many legal moves at each turn
3. **No draw states** - Every game has a winner
4. **Connection-based** - Requires understanding spatial relationships
5. **First-player advantage** - But manageable with swap rule

### Mathematical Properties

- **Strategy-stealing argument**: The first player has a winning strategy (proved by John Nash)
- **PSPACE-complete**: Determining the winner of an arbitrary Hex position is computationally hard
- **Connection properties**: Rich mathematical structure around virtual connections

---

## AI Algorithms Implemented

### 1. Pure Monte Carlo

**Philosophy**: "Try everything and see what works"

#### Algorithm

```
For each legal move:
    1. Make the move
    2. Run N random simulations to game end
    3. Count wins
    4. Calculate win rate = wins / N

Choose move with highest win rate
```

#### Characteristics

- **No tree building** - Each move evaluated independently
- **Equal simulations** - Every move gets exactly N simulations
- **No memory** - Doesn't reuse information between moves
- **Simple implementation** - ~50 lines of code

#### When It Works

- Very small boards (3×3, 4×4)
- As a baseline for comparison
- Educational purposes

#### Why It's Inefficient

Consider 5 legal moves with 1000 total simulations:

```
Pure Monte Carlo (uniform allocation):
  Move A: 200 simulations (bad move - wasted 200!)
  Move B: 200 simulations (bad move - wasted 200!)
  Move C: 200 simulations (mediocre)
  Move D: 200 simulations (good)
  Move E: 200 simulations (best)

Efficiency: Only 40% of simulations on good moves
```

---

### 2. Monte Carlo Tree Search (MCTS)

**Philosophy**: "Focus on promising moves"

MCTS is explained in the [main README](../README.md#4-hexmachinemcts-monte-carlo-tree-search) (four phases, UCB1, how two players are handled, how each engine models the opponent); the [MCTS Visualizer](https://CL-BZH.github.io/MCTS-Visualizer/) shows it step by step, and [`Docs/mcts.pdf`](../Docs/mcts.pdf) applies it to Hex.

#### Naive MCTS Implementation

`NaiveMCTS` in `hex_alphazero.py` is that algorithm; "naive" refers to its **random playouts**, not to the shape of its tree:

- **Tree depth**: the tree grows as deep as the simulations take it; each simulation adds one child (`_expand`)
- **Opponent model**: inside the tree the opponent plays to win. Each node stores its value from the point of view of the player who made the move leading to it (`_random_simulation` returns +1 when that player wins), `_backpropagate` changes the sign at each level, and `_select_child` maximises the value of the player choosing at that node. Below the tree, the random playout assumes that both players play randomly
- **Budget**: `num_simulations` simulations per move (for `PureMonteCarlo`, `num_simulations` games *per candidate move*)

At the root, for example:
```
Iteration 1: Try move A → runs simulation → A looks good
Iteration 2: UCB1 says "try A again" → A still good
Iteration 3: UCB1 says "explore B now" → B looks bad
Iteration 4: UCB1 says "try A again" → A gets more confident
...
Result: Most simulations spent on move A
```
The same happens at every node of the tree, where the opponent's replies to A are tried and the best ones get most of the simulations. That is what makes MCTS stronger than Pure Monte Carlo, which evaluates each move with random play only (it assumes a random opponent everywhere).

---

### 3. AlphaZero: Neural MCTS

**Philosophy**: "Use deep learning to guide search"

#### The Revolution

AlphaZero combines three powerful ideas:

```
┌─────────────────┐
│ Minimax         │  (Optimal play assumption)
│ Tree Search     │
└────────┬────────┘
         │
         ├──────────> ┌──────────────────┐
         │            │  AlphaZero MCTS  │
┌────────┴────────┐   └──────────────────┘
│ Monte Carlo     │
│ Evaluation      │
└────────┬────────┘
         │
┌────────┴────────┐
│ Multi-Armed     │
│ Bandit (UCB)    │
└─────────────────┘
```

#### Key Differences from Naive MCTS

| Feature | Naive MCTS | AlphaZero MCTS |
|---------|-----------|----------------|
| **Simulation** | Random playout | Neural network evaluation |
| **Move selection** | UCB1 | PUCT (UCB with prior) |
| **Training** | None | Self-play reinforcement learning |
| **Opponent model** | Plays to win inside the tree, random in the playouts | Plays to win inside the tree; leaves valued as if both play like the network |
| **Tree depth** | Multi-level | Multi-level |
| **Domain knowledge** | None | Learned patterns |

#### PUCT Formula

```
PUCT(node) = Q(node) + c × P(node) × √(N_parent) / (1 + N_node)
             ↑              ↑
         Value from NN   Policy from NN
```

Where `P(node)` is the **prior probability** from the policy network.

#### No Random Simulation!

Traditional MCTS:
```python
value = random_playout(state)  # Slow, weak
# Takes 50-200 moves to complete
# Result is noisy (random play is bad)
```

AlphaZero:
```python
value = neural_network.evaluate(state)  # Fast, strong!
# Takes 1 forward pass (~1ms)
# Result is informed (learned evaluation)
```

**Impact**: AlphaZero can achieve the same strength with **10-100× fewer simulations**!

---

## Algorithm Comparison

### Computational Complexity

| Algorithm | Tree Building | Simulations/Move | Memory | Per-Simulation Cost |
|-----------|--------------|------------------|---------|-------------------|
| Pure Monte Carlo | ❌ None | 500-5000 | Minimal | Low |
| Naive MCTS | ✅ Multi-level | 500-5000 | Low | Low |
| AlphaZero | ✅ Multi-level | 100-800 | High | Medium (NN forward pass) |

### Strength Comparison (5×5 Hex, measured)

Measured with [`Notebooks/strength_comparison.ipynb`](../Notebooks/strength_comparison.ipynb) on a Kaggle CPU session (2026-12-10): about 1 s per move for each engine (simulations per move calibrated for each run), colors swapped at every game, 60 games per pair, 95% Wilson intervals. AlphaZero: 64 channels, 4 residual blocks, 40 training iterations of 30 self-play games.

**With the current self-play** (second run; simulations per move: Pure MC 218 per candidate move, Naive MCTS 2856, AlphaZero 624; model in [`Models/python_alphazero_5x5.pth`](../Models/python_alphazero_5x5.pth)):

| Engine | Opponent | Win rate | 95% interval | As Blue | As Red | s/move (engine) | s/move (opponent) |
|---|---|---|---|---|---|---|---|
| AlphaZero | Naive MCTS | 50% | 38-62% | 27/30 | 3/30 | 0.98 | 1.09 |
| AlphaZero | Pure MC | 62% | 49-73% | 27/30 | 10/30 | 0.96 | 1.22 |
| Naive MCTS | Pure MC | 53% | 41-65% | 20/30 | 12/30 | 1.10 | 1.25 |

AlphaZero now wins nearly all its games as Blue (the first player, who wins on 5×5 with correct play) and is at least as strong as the two other engines, but 60 games do not separate it from Naive MCTS. Its network is still weak on its own: the policy of the empty board is no longer uniform (it is symmetric under the 180° rotation, which the network had to learn), but the value of the position after Blue takes the center is +0.15 for Red where it should be strongly negative. The strength comes mostly from the search (about 600 simulations per move); a longer training (more iterations, a bigger network with a GPU) should help. Pure MC used about 20% more time than its budget, which favours it.

**With the earlier self-play** (first run; simulations per move: Pure MC 211, Naive MCTS 2655, AlphaZero 530):

| Engine | Opponent | Win rate | 95% interval | As Blue | As Red | s/move (engine) | s/move (opponent) |
|---|---|---|---|---|---|---|---|
| AlphaZero | Naive MCTS | 25% | 16-37% | 13/30 | 2/30 | 1.08 | 1.14 |
| AlphaZero | Pure MC | 40% | 29-53% | 19/30 | 5/30 | 1.09 | 1.30 |
| Naive MCTS | Pure MC | 58% | 46-70% | 21/30 | 14/30 | 1.16 | 1.34 |

(Pure MC used about 30% more time than its budget, which favours it.)

**This AlphaZero had learned nothing about the opening**: its network gave exactly the same probability (0.04) to every cell of the empty board and a value of about 0 to the empty board, where the first player wins. Two flaws of the self-play, fixed since that run, explain it:

1. The first 3 moves of every self-play game were random and stored with a **uniform policy target**. The empty board was always one of these positions, so the network learned exactly that: no preference in the opening, which is where a small board is decided. The random opening moves are no longer stored, and the targets are always the search's visit counts.
2. The root noise was drawn from Dirichlet(0.03), the value AlphaZero used for Go (361 moves). With a few dozen moves it puts almost all the noise on **one random move per search**, which then collects many visits, pollutes the policy target and is often played. The parameter is now 10 / (number of legal moves), AlphaZero's rule of thumb. Moves are also sampled from the visit counts only for the first `board_size + 1` moves (then the most visited move is played), so that the results of the games say something about the positions.

The same training budget on **4×4** (30 iterations of 40 games, 100 simulations, 64 channels, 4 blocks), before and after the fixes:

| | Before | After |
|---|---|---|
| Policy mass on the 4 winning first moves (uniform: 25%) | 25% | **77%** |
| Value of the empty board for Blue (should be positive) | -0.02 | **+0.61** |
| Value after Blue's winning first move, Red to move (should be negative) | -0.44 | **-0.92** |
| Blue wins in self-play (Blue wins with correct play) | 32-48% | **85-95%** |

With these fixes, the second 5×5 run above gives the AlphaZero 27 wins out of 30 as Blue against Naive MCTS, instead of 13.

### Time Complexity Analysis

For a game with branching factor `b`, depth `d`, and `n` simulations:

| Algorithm | Time per Move | Explanation |
|-----------|--------------|-------------|
| Pure MC | `O(b × n × d)` | Evaluate all `b` moves with `n` sims each |
| Naive MCTS | `O(n × d)` | `n` simulations, focused on good moves |
| AlphaZero | `O(n × (b + C_NN))` | `n` simulations, each evaluating the network once (cost `C_NN`) and creating the children of the new node; no playout |

---

## Neural Network Architecture

### Overview

AlphaZero uses a **ResNet** (Residual Network) with two output heads:

```
Input: 3×5×5 board state
  ↓
[Convolutional Layer]
  ↓
[Residual Block 1] ──┐
  ↓                   │ Skip connection
[Residual Block 2] <─┘
  ↓
[Residual Block 3] ──┐
  ↓                   │
[Residual Block 4] <─┘
  ↓
[Residual Block 5] ──┐
  ↓                   │
      ...          <─┘
  ↓
┌─────────────────┴─────────────────┐
│                                   │
▼                                   ▼
[Policy Head]                 [Value Head]
Move probabilities            Win probability
(25 values for 5×5)          (1 value: -1 to +1)
```

### Input Representation

The board is encoded as **3 channels** (3×5×5 tensor):

```python
Channel 0: Current player's stones  [1 = my stone,  0 = other]
Channel 1: Opponent's stones        [1 = opp stone, 0 = other]
Channel 2: Empty cells              [1 = empty,     0 = occupied]
```

**Example for 5×5 board**:
```
Blue's turn, some stones placed:

Board view:        Channel 0 (Blue):  Channel 1 (Red):   Channel 2 (Empty):
B . . . R          1 0 0 0 0          0 0 0 0 1          0 1 1 1 0
. . R . .          0 0 0 0 0          0 0 1 0 0          1 1 0 1 1
. B . . .          0 1 0 0 0          0 0 0 0 0          1 0 1 1 1
. . . . B          0 0 0 0 1          0 0 0 0 0          1 1 1 1 0
R . . . .          0 0 0 0 0          1 0 0 0 0          0 1 1 1 1
```

This representation is **perspective-invariant**: always shows current player in channel 0.

### Residual Blocks Explained

#### The Problem Residual Blocks Solve

Traditional deep networks suffer from **vanishing gradients**:

```
Network: Input → Layer1 → Layer2 → ... → Layer20 → Output

Gradient flow during backpropagation:
∂Loss/∂Layer1 = ∂Loss/∂Layer20 × ∂Layer20/∂Layer19 × ... × ∂Layer2/∂Layer1
                 ↑
           Gets exponentially smaller!

Result: Early layers don't learn effectively
```

#### The Residual Solution

Add a **skip connection** (shortcut):

```
      Input (x)
         ↓
    ┌─────────────┐
    │   Conv 1    │
    │   BatchNorm │
    │   ReLU      │
    │   Conv 2    │
    │   BatchNorm │
    └─────┬───────┘
          │
        Add  ←──── Skip Connection (x)
          │
        ReLU
          │
       Output
```

**Mathematically**:
```
Traditional: F(x) = Layers(x)
Residual:    F(x) = Layers(x) + x
                              ↑
                    Identity mapping preserved!
```

#### Why It Works

**Gradient flow**:
```python
∂Loss/∂x = ∂Loss/∂F × ∂F/∂x
         = ∂Loss/∂F × (∂Layers/∂x + 1)
                                    ↑
                          Always has this term!
```

The "+1" term means gradients can **always** flow through, even if the layers learn poorly.

#### Learning Flexibility

```python
If Layers(x) = 0:  # Layers do nothing
    F(x) = 0 + x = x  # Identity mapping (skip connection passes through)

If Layers(x) ≠ 0:  # Layers learn something useful
    F(x) = Layers(x) + x  # Adds to the input
```

Network can learn:
- **Identity**: Just pass the input through (do nothing)
- **Refinement**: Make small adjustments to input
- **Transformation**: Make larger changes if needed

### Network Components

#### 1. Convolutional Layers

Extract spatial patterns:

```
3×3 Convolution recognizes patterns like:

Bridges:        Threats:        Connections:
B . B           . R .           B B .
. . .    →      B . B    →      . . B
. . .           . R .           . . .
```

#### 2. Batch Normalization

Normalizes activations for stable training:

```python
BN(x) = γ × (x - μ) / σ + β

Ensures: Mean ≈ 0, Variance ≈ 1
Result: Faster, more stable training
```

#### 3. ReLU Activation

```python
ReLU(x) = max(0, x)

Why? 
- Non-linear (enables learning complex patterns)
- Fast to compute
- Doesn't saturate for positive values
```

#### 4. Policy Head

Outputs probability distribution over moves:

```
Residual Tower (128 channels)
         ↓
    Conv 1×1 (2 channels)
         ↓
    Flatten
         ↓
Fully Connected (25 outputs for 5×5)
         ↓
    Softmax
         ↓
P(move_1), P(move_2), ..., P(move_25)
```

**Output example**:
```
Position (0,0): 0.05
Position (0,1): 0.15
Position (1,1): 0.35  ← Highest! Network thinks this is best
Position (2,2): 0.08
...
Sum = 1.0
```

#### 5. Value Head

Outputs position evaluation:

```
Residual Tower (128 channels)
         ↓
    Conv 1×1 (1 channel)
         ↓
    Flatten
         ↓
Fully Connected (64 neurons)
         ↓
    ReLU
         ↓
Fully Connected (1 neuron)
         ↓
    Tanh
         ↓
Value ∈ [-1, +1]
```

**Output interpretation**:
```
+1.0: Current player winning
 0.0: Balanced position
-1.0: Current player losing
```

### Why Two Heads?

**Policy head** tells MCTS **where to search**:
```python
"Try position (1,1) first - it looks promising!"
```

**Value head** tells MCTS **how good the position is**:
```python
"This position is worth +0.7 (winning)"
```

Together:
```
MCTS explores promising moves (policy) 
and evaluates positions accurately (value)
without random simulations!
```

---

## Installation

### Requirements

```bash
Python 3.8+
numpy
torch (PyTorch)
matplotlib
```

### Setup

```bash
# Clone repository
git clone <repository-url>
cd hex-alphazero

# Install dependencies
pip install numpy torch matplotlib

# Or using conda
conda create -n hex python=3.8
conda activate hex
conda install numpy pytorch matplotlib
```

### Quick Test

```bash
python hex_alphazero.py
```

---

## Quick Start

### 1. Play a Quick Game

```python
from hex_alphazero import *

# Create a 5×5 game
game = HexGame(board_size=5)

# Visualize empty board
game.display_board()

# Make some moves
game.make_move((1, 1))  # Blue plays
game.make_move((1, 2))  # Red plays
game.display_board()
```

### 2. Pure Monte Carlo vs Naive MCTS

```python
# Create players
pure_mc = PureMonteCarloPlayer(num_simulations=500)
naive_mcts = NaiveMCTSPlayer(num_simulations=500)

# Run tournament
play_tournament(pure_mc, naive_mcts, num_games=10, visualize=True)
```

### 3. Test AlphaZero (Pre-trained)

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load trained model
trainer = AlphaZeroTrainer(board_size=5, device=device)
trainer.load_checkpoint("hex_alphazero_final.pth")

# Create player
alphazero = AlphaZeroPlayer(trainer.network, num_simulations=200, device=device)

# Play against naive MCTS
naive_mcts = NaiveMCTSPlayer(num_simulations=2000)
play_tournament(alphazero, naive_mcts, num_games=10, visualize=True)
```

### 4. Compare All Three

```python
compare_all_players()
```

---

## Understanding the Code

### Project Structure

```
hex_alphazero.py
│
├── HEX GAME CONSTANTS AND GEOMETRY
│   └── Hexagon visualization parameters
│
├── 1. HEX GAME IMPLEMENTATION
│   ├── HexGame class
│   │   ├── Board representation
│   │   ├── Legal move generation
│   │   ├── Win detection (BFS path finding)
│   │   └── Visualization
│   │
│   └── Key methods:
│       ├── make_move()
│       ├── check_win()
│       └── get_board_representation()
│
├── 2. NEURAL NETWORK
│   ├── ResidualBlock
│   │   └── Skip connection implementation
│   │
│   └── HexNetwork
│       ├── Convolutional input
│       ├── Residual tower
│       ├── Policy head
│       └── Value head
│
├── 3. MCTS NODE
│   └── Tree node data structure
│
├── 4. MCTS WITH NEURAL NETWORK
│   └── MCTS class
│       ├── search()
│       ├── _select_child() (PUCT)
│       ├── _expand_and_evaluate() (NN)
│       └── _backpropagate()
│
├── 5. NAIVE MCTS
│   └── NaiveMCTS class
│       ├── Deep tree (one node added per simulation)
│       ├── UCB1 selection
│       └── Random simulation
│
├── 6. PURE MONTE CARLO
│   └── PureMonteCarlo class
│       └── Independent move evaluation
│
├── 7. SELF-PLAY DATA GENERATION
│   └── play_game()
│
├── 8. TRAINING LOOP
│   └── AlphaZeroTrainer
│       ├── Self-play generation
│       ├── Network training
│       └── Checkpoint management
│
├── 9. PLAYER CLASSES
│   ├── AlphaZeroPlayer
│   ├── NaiveMCTSPlayer
│   ├── PureMonteCarloPlayer
│   └── HumanPlayer
│
├── 10. GAME VISUALIZATION
│   └── GameVisualizer
│
├── 11. TOURNAMENT SYSTEM
│   └── play_tournament()
│
└── 12. EXAMPLE USAGE
    └── Main execution
```

### Key Classes Deep Dive

#### HexGame

**Purpose**: Complete game logic

```python
game = HexGame(board_size=5)
game.make_move((2, 2))  # Blue plays center
legal_moves = game.get_legal_moves()  # Returns list of (row, col)
winner = game.check_win(PLAYER_BLUE)  # Returns True/False
```

**Win detection**: Uses BFS (Breadth-First Search)
```python
def check_win(player):
    # Blue: connects left (col=0) to right (col=4)
    # Red: connects top (row=0) to bottom (row=4)
    start_cells = # Left edge (Blue) or Top edge (Red)
    end_cells = # Right edge (Blue) or Bottom edge (Red)
    return path_exists(player, start_cells, end_cells)
```

#### MCTS

**Purpose**: Tree search guided by neural network

```python
mcts = MCTS(network, num_simulations=100)
move_probs, value = mcts.search(game_state)
# move_probs: probability distribution over moves
# value: estimated win probability
```

**Four phases per simulation**:
1. **Selection**: Navigate tree with PUCT
2. **Expansion**: Add new node
3. **Evaluation**: Neural network predicts policy + value
4. **Backpropagation**: Update all ancestors

#### AlphaZeroTrainer

**Purpose**: Self-play reinforcement learning

```python
trainer = AlphaZeroTrainer(board_size=5)
trainer.train(
    num_iterations=100,
    games_per_iteration=50,
    num_simulations=400
)
```

**Training cycle**:
```
1. Self-play: Generate 50 games
   ├── Each position stores (state, MCTS_policy, outcome)
   └── MCTS_policy is better than raw NN policy!

2. Training: Update network
   ├── Policy loss: Match MCTS distribution
   └── Value loss: Predict game outcome

3. Improvement: Better NN → Better MCTS → Better self-play
```

---

## Training AlphaZero

### Training Pipeline

```
┌─────────────────────────────────────────┐
│  1. Self-Play (Generate Training Data)  │
│     • Play N games using current NN     │
│     • MCTS guides move selection        │
│     • Store (state, policy, outcome)    │
└──────────────────┬──────────────────────┘
                   ↓
┌──────────────────────────────────────────┐
│  2. Training (Learn from Experience)     │
│     • Sample batches from replay buffer  │
│     • Policy loss: Match MCTS policy     │
│     • Value loss: Predict game outcome   │
│     • Update network weights             │
└──────────────────┬───────────────────────┘
                   ↓
┌───────────────────────────────────────────┐
│  3. Evaluation (Test Improvement)         │
│     • Play new NN vs old NN               │
│     • Keep if win rate > 55%              │
│     • Reject if worse                     │
└──────────────────┬────────────────────────┘
                   ↓
              [Repeat 100s of iterations]
```

### Training Configuration

**For 5×5 Hex**:
```python
trainer.train(
    num_iterations=100,        # 100-500 for good results
    games_per_iteration=50,    # 50-100 games per iteration
    num_simulations=400,       # MCTS sims per move
    batch_size=32,             # Training batch size
    epochs_per_iteration=10    # Training epochs
)
```

**Expected time** (CPU):
- 5×5 board: ~2-4 hours for 100 iterations
- Per iteration: ~2-3 minutes (50 games + training)

**Expected time** (GPU):
- 5×5 board: ~30-60 minutes for 100 iterations
- Per iteration: ~30-60 seconds

### Training Progress

**Early iterations (1-10)**:
```
Policy loss: 3.5 → 2.8  (High, learning basic moves)
Value loss:  0.8 → 0.6  (High, learning position values)
Play quality: Random-ish, makes obvious mistakes
```

**Mid training (10-50)**:
```
Policy loss: 2.8 → 2.0  (Improving)
Value loss:  0.6 → 0.4  (Better evaluation)
Play quality: Basic tactics, some strategy
```

**Late training (50-100+)**:
```
Policy loss: 2.0 → 1.5  (Converging)
Value loss:  0.4 → 0.25 (Good evaluation)
Play quality: Strong positional play, few mistakes
```

### The Virtuous Cycle

```
Better NN → Better MCTS → Better Self-Play → Better Training Data → Better NN
   ↑                                                                      │
   └──────────────────────────────────────────────────────────────────────┘
```

**Why it works**:
1. **MCTS improves NN policy**: Visit counts are better than raw policy
2. **NN improves MCTS**: Better evaluation means stronger search
3. **Self-play generates diverse data**: Explores many game positions
4. **No human data needed**: Learns from scratch!

### Monitoring Training

```python
# Check training progress
print(f"Iteration {i}: Policy Loss = {policy_loss:.3f}, Value Loss = {value_loss:.3f}")

# Test against previous version
old_network = load_checkpoint(f"checkpoint_iter_{i-10}.pth")
new_network = current_network
win_rate = test_networks(new_network, old_network, num_games=50)
print(f"New network win rate: {win_rate:.1%}")
```

---

## Performance Analysis

> **Note**: the figures in this section are illustrative, not measured (some are implausible: Pure Monte Carlo should beat a random player far more often than 35-43% of the time). Measured results are in [Strength Comparison](#strength-comparison-55-hex-measured).

### Simulation Budget vs Strength

**5×5 Hex board**:

| Simulations/Move | Pure MC | Naive MCTS | AlphaZero |
|------------------|---------|------------|-----------|
| 100 | 35% WR | 45% WR | 70% WR |
| 500 | 40% WR | 60% WR | 85% WR |
| 2000 | 42% WR | 70% WR | 92% WR |
| 5000 | 43% WR | 75% WR | 95% WR |

**WR** = Win rate against random baseline

**Key takeaway**: AlphaZero with 100 sims beats Naive MCTS with 2000 sims!

### Time Budget Analysis

**Fixed time: 10 seconds per move**

```
Pure Monte Carlo:
  • 5000 simulations @ 2ms each = 10 seconds
  • Win rate: 43%

Naive MCTS:
  • 5000 simulations @ 2ms each = 10 seconds  
  • Win rate: 75%

AlphaZero:
  • 400 simulations @ 25ms each = 10 seconds
  • Win rate: 92%
```

**Why AlphaZero wins**: 
- Each simulation costs more (NN forward pass)
- But each simulation is **50-100× more valuable**
- Net result: Much stronger with same time budget

### Scaling to Larger Boards

**11×11 Hex** (tournament standard):

| Method | Sims Needed | Training Time | Strength |
|--------|-------------|---------------|----------|
| Pure MC | 50,000+ | None | Weak |
| Naive MCTS | 20,000+ | None | Intermediate |
| AlphaZero | 800-1,600 | 1-2 weeks (GPU) | Expert+ |

**19×19 Hex** (human standard):

| Method | Feasibility | Reason |
|--------|------------|--------|
| Pure MC | ❌ Impractical | Need 500K+ sims for decent play |
| Naive MCTS | ⚠️ Barely | Need 100K+ sims, very slow |
| AlphaZero | ✅ Practical | 1,600 sims, strong play |

### Memory Requirements

**During play**:
```
Pure MC:         ~1 MB   (no tree)
Naive MCTS:      ~10 MB  (shallow tree)
AlphaZero MCTS:  ~50 MB  (deeper tree + NN)
AlphaZero NN:    ~5 MB   (network weights)
```

**During training**:
```
Replay buffer:   ~100 MB (10,000 positions)
Network:         ~5 MB   
Training batch:  ~1 MB
Total:           ~150-200 MB
```

### Computational Requirements

**CPU Training** (5×5 board):
```
Time per iteration: ~2-3 minutes
100 iterations:     ~3-5 hours
Hardware:           Any modern CPU
```

**GPU Training** (5×5 board):
```
Time per iteration: ~30-60 seconds
100 iterations:     ~1 hour
Hardware:           GTX 1060 or better
```

**GPU Training** (11×11 board):
```
Time per iteration: ~5-10 minutes
500 iterations:     ~2-3 days
Hardware:           RTX 3070 or better
```

---

## Educational Resources

### Understanding MCTS

**Recommended reading order**:

1. **Pure Monte Carlo** (this implementation)
   - Start here to understand basic Monte Carlo evaluation
   - See why uniform sampling is inefficient

2. **UCB1 and Multi-Armed Bandits**
   - Learn the exploration/exploitation trade-off on the simplest case: choosing between several slot machines with unknown payoffs
   - UCB1 adds to each average reward an exploration bonus that shrinks as the arm is tried more often

3. **MCTS**
   - UCB1 applied at every node of a growing tree: see the [main README](../README.md#4-hexmachinemcts-monte-carlo-tree-search), the [MCTS Visualizer](https://CL-BZH.github.io/MCTS-Visualizer/) and [`Docs/mcts.pdf`](../Docs/mcts.pdf)
   - Run `NaiveMCTS` with `log_tree=True` to follow the tree as it grows

4. **AlphaZero**
   - The random playout is replaced by a learned value, and UCB1 by PUCT with learned priors
   - Read `AlphaZeroMCTS` next to the [AlphaZero section](../README.md#alphazero) of the main README, which describes the C++ version of the same algorithm

### References

- P. Auer, N. Cesa-Bianchi, P. Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning, 2002 (UCB1)
- L. Kocsis, C. Szepesvári, *Bandit Based Monte-Carlo Planning*, ECML 2006 (UCT: UCB1 applied to trees)
- C. Browne et al., *A Survey of Monte Carlo Tree Search Methods*, IEEE Transactions on Computational Intelligence and AI in Games, 2012
- D. Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017, [arXiv:1712.01815](https://arxiv.org/abs/1712.01815) (AlphaZero)
- T. Anthony, Z. Tian, D. Barber, *Thinking Fast and Slow with Deep Learning and Tree Search*, NeurIPS 2017 (Expert Iteration, applied to Hex)

---

## Future Improvements

- **Batched self-play**: play many games at once and evaluate their positions in one batch, so that a GPU is really used (today the search evaluates one position at a time)
- **Tree reuse**: keep the subtree of the move played instead of starting each search from scratch
- **Swap rule**: remove the first player's advantage, so that self-play is not dominated by first-player wins
- **Larger boards** (7x7, 9x9), which need the points above to be trained in a reasonable time
- **Measured results**: replace the illustrative figures of this README with the tables produced by [`Notebooks/strength_comparison.ipynb`](../Notebooks/strength_comparison.ipynb)
