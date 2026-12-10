"""
================================================================================
HEX ALPHAZERO - COMPLETE EDUCATIONAL IMPLEMENTATION
================================================================================

This file implements 3 Monte Carlo approaches for playing Hex, from simplest
to most sophisticated:

┌─────────────────┬──────────────┬────────────────┬─────────────┐
│   Algorithm     │  Tree Depth  │   Simulation   │  Selection  │
├─────────────────┼──────────────┼────────────────┼─────────────┤
│ 1. Pure MC      │  None        │  Random        │  None       │
│ 2. Naive MCTS   │  Deep (grows)│  Random        │  UCB1       │
│ 3. AlphaZero    │  Deep (grows)│  NN (no sim!)  │  PUCT+NN    │
└─────────────────┴──────────────┴───────────────┴─────────────┘

EDUCATIONAL PROGRESSION:
========================
Pure MC →  Naive MCTS → AlphaZero
               ↓          ↓
          Adds UCB1   Adds NN

TERMINOLOGY CLARIFICATION:
==========================
- "Naive" = Random simulation policy (not smart)
- "MCTS" = Monte Carlo Tree Search (grows deep tree)

FILE STRUCTURE:
===============
1. Hex Game Implementation
2. Neural Network (ResNet)
3. MCTS Node
4. Pure Monte Carlo
5. Naive MCTS
6. AlphaZero MCTS
7. Training Loop
8. Player Classes
9. Visualization & Logging
10. Comparison Utilities

================================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from collections import deque, Counter
import random
from copy import deepcopy
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
from datetime import datetime
import time
import os

# =============================================================================
# HEX GAME CONSTANTS AND GEOMETRY
# =============================================================================

# Hexagon rendering constants
HEX_SIDE_LENGTH = 1.0
HEX_VERTICAL_SPACING = np.sqrt(3) / 2  # ≈ 0.866
HEX_HORIZONTAL_OFFSET = 0.5

HEX_VERTICES = np.array([
    [0, 0.57735], [0.5, 0.288675], [0.5, -0.288675],
    [0, -0.57735], [-0.5, -0.288675], [-0.5, 0.288675]
])

# Player constants
PLAYER_BLUE = 1    # Connects left to right
PLAYER_RED = -1    # Connects top to bottom

# =============================================================================
# 1. HEX GAME IMPLEMENTATION
# =============================================================================

class HexGame:
    """Hex game with standard rules - see previous implementation"""

    def __init__(self, board_size=5):
        self.board_size = board_size
        self.board = np.zeros((board_size, board_size), dtype=int)
        self.current_player = PLAYER_BLUE
        self.game_over = False
        self.winner = None
        self.empty_board = True

    def clone(self):
        new_game = HexGame(self.board_size)
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        new_game.empty_board = self.empty_board
        return new_game

    def get_legal_moves(self):
        if self.game_over:
            return []
        return [(i, j) for i in range(self.board_size)
                for j in range(self.board_size) if self.board[i, j] == 0]

    def make_move(self, move):
        row, col = move
        if self.board[row, col] != 0:
            raise ValueError(f"Invalid move {move}")

        self.board[row, col] = self.current_player

        if self.check_win(self.current_player):
            self.game_over = True
            self.winner = self.current_player

        self.empty_board = False

        self.current_player = -self.current_player

    def is_empty(self):
        return self.empty_board

    def check_win(self, player):
        if player == PLAYER_BLUE:
            start = [(i, 0) for i in range(self.board_size)]
            end = [(i, self.board_size-1) for i in range(self.board_size)]
        else:
            start = [(0, j) for j in range(self.board_size)]
            end = [(self.board_size-1, j) for j in range(self.board_size)]
        return self._path_exists(player, start, end)

    def _path_exists(self, player, start_cells, end_cells):
        visited = set()
        queue = deque()
        for cell in start_cells:
            if self.board[cell[0], cell[1]] == player:
                queue.append(cell)
                visited.add(cell)

        while queue:
            row, col = queue.popleft()
            if (row, col) in end_cells:
                return True
            for nr, nc in self._get_neighbors(row, col):
                if (nr, nc) not in visited and self.board[nr, nc] == player:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return False

    def _get_neighbors(self, row, col):
        neighbors = [
            (row-1, col), (row-1, col+1),
            (row, col-1), (row, col+1),
            (row+1, col-1), (row+1, col)
        ]
        return [(r, c) for r, c in neighbors
                if 0 <= r < self.board_size and 0 <= c < self.board_size]

    # def get_board_representation(self):
    #     board_3d = np.zeros((4, self.board_size, self.board_size), dtype=np.float32)

    #     board_3d[0] = (self.board == PLAYER_BLUE).astype(np.float32)
    #     board_3d[1] = (self.board == PLAYER_RED).astype(np.float32)
    #     board_3d[2] = (self.board == 0).astype(np.float32)
    #     # Channel 3: Player identity (which direction to connect)
    #     # 1.0 if I'm Blue (connect horizontally), 0.0 if I'm Red (connect vertically)
    #     board_3d[3] = np.full((self.board_size, self.board_size),
    #                           1.0 if self.current_player == PLAYER_BLUE else 0.0,
    #                           dtype=np.float32)
    #     return board_3d

    # def get_board_representation(self):
    #     board_3d = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
    #     board_3d[0] = (self.board == self.current_player).astype(np.float32)
    #     board_3d[1] = (self.board == -self.current_player).astype(np.float32)
    #     board_3d[2] = (self.board == 0).astype(np.float32)
    #     return board_3d

    def get_board_representation(self):
        board_3d = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)

        if self.current_player == PLAYER_BLUE:
            # Blue: normal orientation (connect left-right)
            board_3d[0] = (self.board == PLAYER_BLUE).astype(np.float32)
            board_3d[1] = (self.board == PLAYER_RED).astype(np.float32)
        else:
            # Red: TRANSPOSE so vertical becomes horizontal
            board_3d[0] = (self.board.T == PLAYER_RED).astype(np.float32)
            board_3d[1] = (self.board.T == PLAYER_BLUE).astype(np.float32)

        # Empty positions
        board_3d[2] = (board_3d[0] + board_3d[1] == 0).astype(np.float32)
        return board_3d

    def move_to_index(self, move):
        return move[0] * self.board_size + move[1]

    def index_to_move(self, index):
        return (index // self.board_size, index % self.board_size)

    def __str__(self):
        """
        Overrides the print behavior for the HexGame class instance.
        """
        # Dictionary to map numerical values to characters
        mapping = {1: 'B', -1: 'R', 0: '.'}
        board_str = []
        size = self.board.shape[0]

        # Add top border/labels
        #top_labels = "\n  " + " ".join([chr(ord('a') + i) for i in range(size)]) + "\n"
        top_labels = "\n " + "  ".join([f" {i}" for i in range(size)]) + "\n"
        board_str.append(top_labels)

        for i, row in enumerate(self.board):
            # Add indentation to offset rows (essential for Hex visual style)
            indent = " " * (i + 1)
            row_str_list = []

            for cell_val in row:
                row_str_list.append(mapping[cell_val])

            # Format the row string: add spaces between elements,
            # add row number labels at the start and end, and connect with slashes
            row_str = f"{i}{indent}{' / '.join(row_str_list)} /\n"
            board_str.append(row_str)

        # Add bottom border/labels
        #bottom_labels = indent + " " + " ".join([chr(ord('a') + i) for i in range(size)]) + "\n"
        #board_str.append(bottom_labels)

        return "".join(board_str)

# =============================================================================
# 2. NEURAL NETWORK
# =============================================================================

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Standard 3x3 convs work for Hex if the input is treated as a tilted rhombus
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return F.relu(out)


class HexNetwork(nn.Module):
    def __init__(self, board_size=5, num_res_blocks=10, num_channels=128):
        super().__init__()
        self.board_size = board_size

        # 1. Initial Representation
        # Input: 3 channels (Current Player, Opponent, Empty)
        self.conv_input = nn.Conv2d(3, num_channels, kernel_size=3, padding=1, bias=False)
        self.bn_input = nn.BatchNorm2d(num_channels)

        # 2. Deep Feature Extraction (The Backbone)
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_res_blocks)
        ])

        # 3. Policy Head (Where to play?)
        # We keep spatial resolution high until the very end
        self.policy_conv = nn.Conv2d(num_channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)

        # 4. Value Head (Who is winning?)
        self.value_conv = nn.Conv2d(num_channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, num_channels)
        self.value_fc2 = nn.Linear(num_channels, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Backbone
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)

        # Policy Head: Returns Log-Probabilities
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)
        log_policy = F.log_softmax(p, dim=1)

        # Value Head: Returns scalar in [-1, 1]
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return log_policy, value


# =============================================================================
# 3. MCTS NODE
# =============================================================================

class MCTSNode:
    """
    Node in MCTS tree

    Used by both Naive MCTS and AlphaZero MCTS.
    """

    def __init__(self, game_state, parent=None, move=None, prior=0):
        self.game_state = game_state
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0
        self.is_expanded = False

    def is_leaf(self):
        """Check if node is leaf (not expanded yet)"""
        return not self.is_expanded

    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count

    def __repr__(self):
        # Print game state, action, visits, wins, ...
        return f"Node(S: {self.game_state}, A: {self.move}, V: {self.visit_count}, "\
            f"W: {self.value_sum:.1f}"

# =============================================================================
# 4. PURE MONTE CARLO
# =============================================================================

class PureMonteCarlo:
    """
    Pure Monte Carlo - The Simplest Approach
    =========================================

    NO TREE AT ALL!

    Algorithm:
    ----------
    For each legal move:
        1. Make the move
        2. Run N random games to completion
        3. Count wins
        4. Calculate win rate = wins / N

    Return move with highest win rate

    Characteristics:
    ----------------
    ✗ No tree
    ✗ No learning from previous simulations
    ✗ Equal budget for all moves (inefficient!)
    ✓ Simple to implement
    ✓ Good baseline
    """

    def __init__(self, num_simulations=1000):
        self.num_simulations = num_simulations

    def get_move(self, game_state):
        legal_moves = game_state.get_legal_moves()
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            return legal_moves[0]

        move_stats = {}

        for move in legal_moves:
            wins = 0
            for _ in range(self.num_simulations):
                sim_game = game_state.clone()
                sim_game.make_move(move)
                result = self._random_playout(sim_game, game_state.current_player)
                if result == 1.0:
                    wins += 1

            move_stats[move] = wins / self.num_simulations

        return max(move_stats.keys(), key=lambda m: move_stats[m])

    def _random_playout(self, game_state, original_player):
        while not game_state.game_over:
            legal_moves = game_state.get_legal_moves()
            if not legal_moves:
                break
            game_state.make_move(random.choice(legal_moves))

        if game_state.winner == original_player:
            return 1.0
        else:
            return -1.0

# =============================================================================
# 5. NAIVE MCTS
# =============================================================================

class NaiveMCTS:
    """
    Naive MCTS - Traditional MCTS with Random Rollouts
    ===================================================

    TREE GROWS DEEP!

    Four Phases (repeated N times):
    --------------------------------
    1. SELECTION: Navigate tree using UCB1
    2. EXPANSION: Add ONE new child to the leaf
    3. SIMULATION: Play randomly to game end
    4. BACKPROPAGATION: Update all nodes in path
    """

    def __init__(self, num_simulations=1000, exploration_constant=1.4,
                 log_tree=False, log_file=None):
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant
        self.log_tree = log_tree
        self.log_file = log_file
        self.tree_log = []

    def search(self, game_state):
        """
        Main MCTS search with deep tree building

        Returns:
            (move_probs, root_value): Probabilities and position value
        """
        root = MCTSNode(game_state.clone())

        if self.log_tree:
            self._log_state(root, 0)

        # Run simulations - tree grows incrementally
        for sim in range(1, self.num_simulations + 1):
            node = root
            search_path = [node]

            # PHASE 1: SELECTION
            while node.is_expanded:
                move, node = self._select_child(node)
                if node is None:
                    raise ValueError(f"node {node} has no child!")
                search_path.append(node)

                # If we reached a terminal node, break
                if node.game_state.game_over:
                    break

            # PHASE 2: EXPANSION
            leaf_node = node

            # If game is over at this leaf, no expansion needed
            if not leaf_node.game_state.game_over:
                # Expand: add one child
                child = self._expand(leaf_node)
                if child is not None:
                    search_path.append(child)
                    leaf_node = child
                else:
                    raise ValueError(f"leaf node {leaf_node} has no child!")

            # PHASE 3: SIMULATION
            value = self._random_simulation(leaf_node.game_state.clone(),
                                            leaf_node.game_state.current_player)

            # PHASE 4: BACKPROPAGATION
            self._backpropagate(search_path, value)

            if self.log_tree and (sim <= 10 or sim % 50 == 0):
                self._log_state(root, sim)

        if self.log_tree and self.log_file:
            self._save_log(game_state.board_size)

        return self._get_move_probs(root)

    def _select_child(self, node):
        """
        UCB1 selection: Choose child with highest UCB1 score
        UCB1 formula: Q + c * sqrt(ln(N_parent) / N_child)
        """
        if node.game_state.game_over:
            return None, node

        best_score = -float('inf')
        best_move, best_child = None, None

        # Calculate UCB1 for each child
        for move, child in node.children.items():
            # If child has never been visited, give it maximum priority
            if child.visit_count == 0:
                ucb1_score = float('inf')
                return move, child
            else:
                q_value = child.value()

                # U: exploration term
                parent_visits = node.visit_count if node.visit_count > 0 else 1
                u_value = (self.exploration_constant *
                          np.sqrt(np.log(parent_visits) / (child.visit_count + 1e-8)))

                ucb1_score = q_value + u_value

            if ucb1_score > best_score:
                best_score = ucb1_score
                best_move, best_child = move, child

        return best_move, best_child

    def _expand(self, node):
        """
        Expand a leaf node by adding ONE random child
        This is where tree GROWS incrementally!
        """
        if node.game_state.game_over:
            return node  # Terminal node, no expansion possible

        # Get legal moves that haven't been expanded yet
        legal_moves = node.game_state.get_legal_moves()
        unexpanded_moves = [move for move in legal_moves
                           if move not in node.children]

        if not unexpanded_moves:
            # All moves have been expanded
            node.is_expanded = True
            return node

        # Choose one random unexpanded move to expand
        move = random.choice(unexpanded_moves)

        # Create new child state
        child_state = node.game_state.clone()
        child_state.make_move(move)

        # Create child node
        child = MCTSNode(child_state, parent=node, move=move, prior=1.0)
        node.children[move] = child

        # Mark node as expanded if all moves have children
        if len(node.children) == len(legal_moves):
            node.is_expanded = True

        return child

    def _random_simulation(self, game_state, leaf_node_next_player):
        """
        Random playout from current position to terminal state

        Returns:
            value: +1 if leaf node player (at start of simulation) wins,
                   -1 if leaf node player loses
        """
        # Play random moves until game ends
        while not game_state.game_over:
            legal_moves = game_state.get_legal_moves()
            if not legal_moves:
                break
            game_state.make_move(random.choice(legal_moves))

        # Determine winner from the leaf node player's perspective
        if game_state.winner == leaf_node_next_player:
            return -1.0  # Player that 'owns' the leaf node lost
        else:
            return 1.0

    def _backpropagate(self, search_path, value):
        """
        Update all nodes in path from leaf to root
        IMPORTANT: Value flips at each level because players alternate!
        """
        current_value = value
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum += current_value
            current_value = -current_value

    def _get_move_probs(self, root, temperature=1.0):
        """Convert visit counts to move probabilities"""
        moves, visits = [], []
        legal_moves = root.game_state.get_legal_moves()

        for move in legal_moves:
            if move in root.children:
                child = root.children[move]
                moves.append(move)
                visits.append(child.visit_count)
            else:
                moves.append(move)
                visits.append(0)

        # Apply temperature
        if temperature == 0:
            probs = np.zeros(len(moves))
            if visits:
                probs[np.argmax(visits)] = 1.0
        else:
            visits = np.array(visits, dtype=np.float32)
            visits = visits + 1e-8
            visits = visits ** (1.0 / temperature)
            probs = visits / np.sum(visits) if np.sum(visits) > 0 else np.ones(len(moves)) / len(moves)

        # Convert to board-sized array
        board_size = root.game_state.board_size
        action_probs = np.zeros(board_size * board_size)

        for move, prob in zip(moves, probs):
            move_idx = root.game_state.move_to_index(move)
            action_probs[move_idx] = prob

        return action_probs, root.value()

    def _log_state(self, root, iteration):
        """Log tree state - only root's children"""
        children_data = []
        legal_moves = root.game_state.get_legal_moves()

        for move in legal_moves:
            if move in root.children:
                child = root.children[move]
                win_rate = child.value() if child.visit_count > 0 else 0.0

                # Calculate UCB1 for display
                if child.visit_count == 0:
                    ucb1 = 'inf'
                else:
                    q_value = child.value()
                    parent_visits = root.visit_count if root.visit_count > 0 else 1
                    u_value = (self.exploration_constant *
                              np.sqrt(np.log(parent_visits) / child.visit_count))
                    ucb1 = q_value + u_value
            else:
                win_rate = 0.0
                ucb1 = 'not expanded'

            children_data.append({
                'move': move,
                'visits': child.visit_count if move in root.children else 0,
                'value_sum': child.value_sum if move in root.children else 0,
                'win_rate': win_rate,
                'ucb1_score': ucb1,
                'depth': self._get_depth(child) if move in root.children else 0
            })

        children_data.sort(key=lambda x: x['move'])
        self.tree_log.append({
            'iteration': iteration,
            'root_visits': root.visit_count,
            'total_nodes': self._count_nodes(root),
            'max_depth': self._get_max_depth(root),
            'children': children_data
        })

    def _count_nodes(self, node):
        """Count total nodes in tree"""
        count = 1
        for child in node.children.values():
            count += self._count_nodes(child)
        return count

    def _get_max_depth(self, node, current_depth=0):
        """Get maximum depth of tree"""
        if not node.children:
            return current_depth
        return max(self._get_max_depth(child, current_depth + 1)
                  for child in node.children.values())

    def _get_depth(self, node):
        """Get depth of this node"""
        depth = 0
        current = node
        while current.parent is not None:
            depth += 1
            current = current.parent
        return depth

    def _save_log(self, board_size):
        """Save log to JSON"""
        log_data = {
            'metadata': {
                'algorithm': 'NaiveMCTS',
                'num_simulations': self.num_simulations,
                'exploration_constant': self.exploration_constant,
                'board_size': board_size,
                'timestamp': datetime.now().isoformat()
            },
            'iterations': self.tree_log
        }
        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)
        print(f"Naive MCTS log saved to {self.log_file}")

# =============================================================================
# 6. ALPHAZERO MCTS
# =============================================================================

class AlphaZeroMCTS:
    """
    AlphaZero MCTS - Neural Network Guided Search
    ==============================================

    THE ULTIMATE ALGORITHM!

    Key Innovation: NO RANDOM SIMULATION!
    Instead of random playouts, use neural network to:
    1. Predict which moves are good (policy)
    2. Evaluate position directly (value)
    """

    def __init__(self, network, num_simulations=100, c_puct=3.0, device='cpu',
                 root_noise=True):
        """
        Initialize AlphaZero MCTS

        Args:
            network: Neural network (policy + value)
            num_simulations: Number of MCTS iterations
            c_puct: Exploration constant (like UCB1's c)
            device: 'cpu' or 'cuda'
            root_noise: add Dirichlet noise to the root priors. Needed in
                self-play (exploration), but it weakens the player in real
                games, so AlphaZeroPlayer turns it off
        """
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device
        self.root_noise = root_noise

    def search(self, game_state):
        # Inference mode: BatchNorm must use its running statistics (the
        # network is left in training mode by AlphaZeroTrainer._train_network)
        self.network.eval()

        # 1. Initialize root and EXPAND it immediately so children exist
        root = MCTSNode(game_state.clone())
        player = root.game_state.current_player
        self._expand_and_evaluate(root)

        # 2. Add Dirichlet Noise to root priors (self-play only)
        legal_moves = list(root.children.keys())
        if self.root_noise and len(legal_moves) > 0:
            # alpha ~ 10 / (number of legal moves), AlphaZero's rule of thumb
            # (0.03 is the value used for Go, with 361 moves: with a few dozen
            # moves it puts almost all the noise on a single random move)
            alpha = 10.0 / len(legal_moves)
            noise = np.random.dirichlet([alpha] * len(legal_moves))
            for i, move in enumerate(legal_moves):
                root.children[move].prior = root.children[move].prior * 0.75 + noise[i] * 0.25

        # 3. Run simulations
        for i in range(self.num_simulations):
            node = root
            search_path = [node]

            # PHASE 1: SELECTION
            while node.is_expanded and not node.game_state.game_over:
                move, node = self._select_child(node, player)
                search_path.append(node)

            # PHASE 2: EVALUATION
            if node.game_state.game_over:
                # Current player at this node has no moves and lost
                value = -1
            else:
                # Expansion happens inside evaluate for leaf nodes
                value = self._expand_and_evaluate(node)

            # PHASE 3: BACKPROPAGATION
            self._backpropagate(search_path, value)

        # Return visit-count distribution
        return self._get_move_probs(root, temperature=1.0), root.value()


    def _select_child(self, node, player):
        best_score = -float('inf')
        best_move, best_child = None, None

        for move, child in node.children.items():
            # AlphaZero PUCT formula

            q_value = -child.value()

            # Note: child.prior comes from the NN
            u_value = self.c_puct * child.prior * (
                np.sqrt(node.visit_count) / (1 + child.visit_count))

            score = q_value + u_value

            if score > best_score:
                best_score = score
                best_move, best_child = move, child

        return best_move, best_child


    def _expand_and_evaluate(self, node):
        """
        Expand node and evaluate using neural network
        NO RANDOM SIMULATION - This is the key innovation!
        """
        # TERMINAL STATE EVALUATION
        # The previous player actually took a position that end the game
        if node.game_state.game_over:
            raise ValueError(f"Impossible")

        # NON-TERMINAL: Get neural network predictions
        board_3d = node.game_state.get_board_representation()
        # Add batch dimension
        board_tensor = torch.FloatTensor(board_3d).unsqueeze(0).to(self.device)

        with torch.no_grad():
            log_policy, value = self.network(board_tensor)
            policy = torch.exp(log_policy).cpu().numpy()[0]
            value = value.cpu().item()

        # Transpose policy back for RED
        if node.game_state.current_player == PLAYER_RED:
            bs = node.game_state.board_size
            policy = policy.reshape(bs, bs).T.flatten()

        # Expand node with NN policy priors
        legal_moves = node.game_state.get_legal_moves()
        policy_sum = sum(policy[node.game_state.move_to_index(m)]
                         for m in legal_moves)

        for move in legal_moves:
            move_idx = node.game_state.move_to_index(move)
            prior = (policy[move_idx] / policy_sum if policy_sum > 0
                     else 1.0 / len(legal_moves))

            # Clone the parent's game_state so that it is
            # unchanged when the move is made
            child_state = node.game_state.clone()

            # Make the move
            child_state.make_move(move)

            child = MCTSNode(child_state, parent=node, move=move, prior=prior)
            node.children[move] = child

        node.is_expanded = True

        # Return NN value (no simulation needed!)
        return value

    def _backpropagate(self, search_path, value):
        """Update all nodes in path (same as Naive MCTS)"""
        assert search_path != [], "Search path is empty!"
        for node in reversed(search_path):
            node.value_sum += value
            node.visit_count += 1
            value = -value


    def _get_move_probs(self, root, temperature=1.0):
        """
        Convert visit counts to probabilities

        Temperature:
        - 1.0: Proportional to visits
        - 0.0: Deterministic (argmax)
        - >1.0: More exploration
        """
        moves, visits = [], []
        for move, child in root.children.items():
            moves.append(move)
            visits.append(child.visit_count)

        if temperature == 0:
            probs = np.zeros(len(moves))
            probs[np.argmax(visits)] = 1.0
        else:
            visits = np.array(visits, dtype=np.float32)
            visits = visits ** (1.0 / temperature)
            probs = visits / np.sum(visits)

        action_probs = np.zeros(root.game_state.board_size ** 2)
        for move, prob in zip(moves, probs):
            action_probs[root.game_state.move_to_index(move)] = prob

        return action_probs

# =============================================================================
# 7. IMPROVED SELF-PLAY AND TRAINING
# =============================================================================
def play_game(network, board_size=5, num_simulations=100, device='cpu',
              forced_plies=0, temperature_moves=None):
    """
    Play one self-play game and return its training examples.

    Every position is searched and stored with the search's visit counts
    as policy target. Exploration comes from the Dirichlet noise added to
    the root priors and from sampling the first 'temperature_moves' moves
    in proportion to the visit counts (temperature 1); after that the most
    visited move is played, so that the result of the game says something
    about the positions (with sampling until the end, games are decided by
    random mistakes and the value head learns little).

    forced_plies: number of random opening moves to diversify the games.
    These positions are NOT stored: a uniform policy target would teach the
    network to have no preference in the opening, which is where a small
    board is decided. (Default 0: the noise and the temperature already
    diversify the games.)
    """
    if temperature_moves is None:
        temperature_moves = board_size + 1
    game = HexGame(board_size)
    mcts = AlphaZeroMCTS(network, num_simulations=num_simulations, device=device)
    game_history = []

    move_count = 0
    while not game.game_over:
        legal_moves = game.get_legal_moves()
        if move_count < forced_plies:
            # Random opening move, not used for training
            game.make_move(random.choice(legal_moves))
            move_count += 1
            continue

        move_probs, _ = mcts.search(game)
        legal_indices = [game.move_to_index(m) for m in legal_moves]
        probs = move_probs[legal_indices]
        if move_count < temperature_moves:
            # Temperature 1: sample in proportion to the visit counts
            probs = probs / probs.sum()
            move = legal_moves[np.random.choice(len(legal_moves), p=probs)]
        else:
            # Temperature 0: most visited move
            move = legal_moves[int(np.argmax(probs))]

        # Standard AlphaZero data collection (with Red transpose)
        state = game.get_board_representation()
        policy_to_save = move_probs
        if game.current_player == PLAYER_RED:
            policy_to_save = move_probs.reshape(board_size, board_size).T.flatten()

        game_history.append({
            'state': state,
            'policy': policy_to_save,
            'player': game.current_player
        })

        game.make_move(move)
        move_count += 1

    # Add outcome to all positions
    winner = game.winner

    for example in game_history:
        # Target value is +1 if the current player
        # (at that turn) won, -1 if they lost
        example['value'] = 1.0 if example['player'] == winner else -1.0

    return game_history, winner


class AlphaZeroTrainer:
    def __init__(self, board_size=5, num_res_blocks=10, device='cpu', model=None,
                 num_channels=128):
        self.board_size = board_size
        self.device = device
        self.network = HexNetwork(board_size, num_res_blocks,
                                  num_channels).to(device)

        if model is not None:
            checkpoint = torch.load(model, map_location=self.device)
            self.network.load_state_dict(checkpoint['network_state_dict'])

        self.optimizer = AdamW(self.network.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.5)

        self.replay_buffer = deque(maxlen=20000)
        self.training_losses = []

    def train(self, num_iterations=100, games_per_iteration=10,
              num_simulations=100, batch_size=64, epochs_per_iteration=5,
              save_checkpoints=True, checkpoint_dir="checkpoints"):
        """Main training loop"""
        if save_checkpoints:
            os.makedirs(checkpoint_dir, exist_ok=True)

        for iteration in range(num_iterations):
            print(f"\n=== Iteration {iteration + 1}/{num_iterations} ===")

            if iteration == num_iterations//3:
                num_simulations = num_simulations//2

            avg_game_length = 0
            winner_count = Counter()
            # 1. Self-play
            print("Generating self-play games...")
            iteration_data = []
            for game_num in range(1, games_per_iteration+1):
                print(f"  Game {game_num}/{games_per_iteration}")
                game_data, winner = play_game(self.network, self.board_size,
                                              num_simulations, self.device)
                winner_count[winner] += 1
                iteration_data.extend(game_data)
                game_length = len(game_data)
                print(f"\t-> {game_length} positions",end='\n')
                avg_game_length *= (game_num - 1)
                avg_game_length += game_length
                avg_game_length /= game_num

            print(f"Average game length: {avg_game_length}")
            print("Blue player won: "
                  f"{100*winner_count[PLAYER_BLUE]/games_per_iteration:.1f}% of the games")
            print("Red player won: "
                  f"{100*winner_count[PLAYER_RED]/games_per_iteration:.1f}% of the games")

            self.replay_buffer.extend(iteration_data)
            print(f"Replay buffer size: {len(self.replay_buffer)}")

            # 2. Train
            print("Training network...")
            avg_policy_loss, avg_value_loss = self._train_network(
                batch_size, epochs_per_iteration)
            self.training_losses.append((avg_policy_loss, avg_value_loss))
            print(f"Policy Loss: {avg_policy_loss:.4f}, "
                  f"Value Loss: {avg_value_loss:.4f}")

            # 3. Save checkpoint
            if save_checkpoints and (iteration + 1) % 10 == 0:
                filename = f"{checkpoint_dir}/checkpoint_iter_{iteration + 1}.pth"
                self._save_checkpoint(filename)

        # Save final model
        if save_checkpoints:
            filename = f"{checkpoint_dir}/final_model.pth"
            self._save_checkpoint(filename)
            print(f"\nFinal model saved to {filename}")


    def _get_augmented_data(self, batch):
        """
        Augment training data using 180-degree rotation symmetry.
        This helps the network learn that Hex is symmetric and doubles data efficiency.
        """
        augmented = []
        for ex in batch:
            state = ex['state']   # shape (3, bs, bs)
            policy = ex['policy'] # shape (bs*bs,)
            value = ex['value']

            # 1. Original data
            augmented.append((state, policy, value))

            # 2. 180-degree rotation
            # Rotate board channels
            rot_state = np.rot90(state, 2, axes=(1, 2)).copy()
            # Rotate policy map
            policy_2d = policy.reshape(self.board_size, self.board_size)
            rot_policy = np.rot90(policy_2d, 2).flatten().copy()

            augmented.append((rot_state, rot_policy, value))

        return augmented

    def _train_network(self, batch_size=64, epochs=5):
        self.network.train()
        total_policy_loss = 0
        total_value_loss = 0
        num_batches = 0

        for epoch in range(epochs):
            buffer_list = list(self.replay_buffer)
            random.shuffle(buffer_list)

            for i in range(0, len(buffer_list), batch_size):
                raw_batch = buffer_list[i:i+batch_size]
                if len(raw_batch) < 4: continue

                # Apply Symmetry Augmentation
                augmented_batch = self._get_augmented_data(raw_batch)

                # Extract data from augmented pairs
                states = torch.FloatTensor(np.array([b[0] for b in augmented_batch])).to(self.device)
                target_policies = torch.FloatTensor(np.array([b[1] for b in augmented_batch])).to(self.device)
                target_values = torch.FloatTensor(np.array([[b[2]] for b in augmented_batch])).to(self.device)

                # Forward pass
                log_policies, pred_values = self.network(states)

                # KL Divergence for Policy, MSE for Value
                policy_loss = F.kl_div(log_policies, target_policies, reduction='batchmean')
                value_loss = F.mse_loss(pred_values, target_values)

                # L2 Regularization
                l2_lambda = 0.0001
                l2_norm = sum(p.pow(2.0).sum() for p in self.network.parameters())

                # Weight Value loss higher to force the network to understand winning/losing
                total_loss = policy_loss + (1.5 * value_loss) + (l2_lambda * l2_norm)

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1

        self.scheduler.step()
        return (total_policy_loss / max(num_batches, 1),
                total_value_loss / max(num_batches, 1))

    def _save_checkpoint(self, filename):
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'board_size': self.board_size,
            'losses': self.training_losses
        }, filename)
        print(f"Saved checkpoint: {filename}")

    def load_checkpoint(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'losses' in checkpoint:
            self.training_losses = checkpoint['losses']
        print(f"Loaded checkpoint: {filename}")
        print(f"Model trained for {len(self.training_losses)} iterations")

    def save_model(self, filename):
        """Save only the model (for inference)"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'board_size': self.board_size
        }, filename)
        print(f"Model saved to {filename}")

    def plot_training_progress(self):
        """Plot training losses over iterations"""
        if not self.training_losses:
            print("No training data to plot")
            return

        iterations = range(1, len(self.training_losses) + 1)
        policy_losses = [loss[0] for loss in self.training_losses]
        value_losses = [loss[1] for loss in self.training_losses]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Plot policy loss
        ax1.plot(iterations, policy_losses, 'b-', linewidth=2)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Policy Loss')
        ax1.set_title('Policy Loss over Training')
        ax1.grid(True, alpha=0.3)

        # Plot value loss
        ax2.plot(iterations, value_losses, 'r-', linewidth=2)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Value Loss')
        ax2.set_title('Value Loss over Training')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# =============================================================================
# 8. PLAYER CLASSES
# =============================================================================

class HexPlayer:
    """Base player class"""
    def get_move(self, game_state):
        raise NotImplementedError

class PureMonteCarloPlayer(HexPlayer):
    """Player using Pure Monte Carlo"""
    def __init__(self, num_simulations=1000):
        self.monte_carlo = PureMonteCarlo(num_simulations)

    def get_move(self, game_state):
        return self.monte_carlo.get_move(game_state)

class NaiveMCTSPlayer(HexPlayer):
    """Player using Naive MCTS (deep tree, random rollouts)"""
    def __init__(self, num_simulations=1000, exploration_constant=1.4,
                 log_tree=False, log_file=None):
        self.mcts = NaiveMCTS(num_simulations, exploration_constant,
                             log_tree, log_file)

    def get_move(self, game_state):
        move_probs, _ = self.mcts.search(game_state)
        legal_moves = game_state.get_legal_moves()
        legal_indices = [game_state.move_to_index(m) for m in legal_moves]
        best_idx = legal_indices[np.argmax(move_probs[legal_indices])]
        return game_state.index_to_move(best_idx)


class AlphaZeroPlayer(HexPlayer):
    """Player using AlphaZero (deep tree, NN guidance)"""
    def __init__(self, network=None, model_path=None,
                 num_simulations=100, device='cpu', verbose=True):
        """
        Initialize AlphaZero player

        Args:
            network: Pre-initialized network (optional)
            model_path: Path to saved model (optional)
            num_simulations: MCTS simulations per move
            device: 'cpu' or 'cuda'
            verbose: print the top moves considered at each move
        """
        self.device = device
        self.verbose = verbose
        self.num_simulations = num_simulations

        if network is not None:
            self.network = network
        elif model_path is not None:
            self.network = self._load_model(model_path)
        else:
            raise ValueError("Either network or model_path must be provided")

        self.mcts = AlphaZeroMCTS(self.network, num_simulations=num_simulations,
                                  device=device, root_noise=False)

    def _load_model(self, model_path):
        """Load trained model from file"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # Determine board size from checkpoint or file name
        if 'board_size' in checkpoint:
            board_size = checkpoint['board_size']
        else:
            board_size = 5  # default

        # The number of residual blocks and of channels depend on the board
        # size used for training (see train_alphazero): read them from the
        # saved weights
        state = checkpoint['network_state_dict']
        num_res_blocks = 1 + max(int(k.split('.')[1]) for k in state
                                 if k.startswith('res_blocks.'))
        num_channels = state['conv_input.weight'].shape[0]

        network = HexNetwork(board_size, num_res_blocks,
                             num_channels).to(self.device)
        network.load_state_dict(state)
        network.eval()  # Set to evaluation mode

        print(f"Loaded AlphaZero model from {model_path}")
        print(f"Board size: {board_size}, Device: {self.device}")

        return network

    def get_move(self, game_state):
        move_probs, _ = self.mcts.search(game_state)
        legal_moves = game_state.get_legal_moves()
        legal_indices = [game_state.move_to_index(m) for m in legal_moves]

        best_idx = legal_indices[np.argmax(move_probs[legal_indices])]
        best_move = game_state.index_to_move(best_idx)

        if self.verbose:
            # Show top moves
            sorted_moves = sorted(zip(legal_moves, move_probs[legal_indices]),
                                  key=lambda x: x[1], reverse=True)
            print(f"\nAlphaZero thinking:")
            for move, prob in sorted_moves[:5]:
                print(f"  {move}: {prob:.3f}")
            print(f"Selected: {best_move}")
        return best_move


class HumanPlayer(HexPlayer):
    """Human player"""
    def get_move(self, game_state):
        legal_moves = game_state.get_legal_moves()
        print("Legal moves:", legal_moves)
        while True:
            try:
                move_str = input("Enter move as 'row,col': ")
                row, col = map(int, move_str.split(','))
                move = (row, col)
                if move in legal_moves:
                    return move
                print("Invalid move.")
            except:
                print("Invalid format. Use 'row,col'.")

# =============================================================================
# 9. VISUAL GAME PLAYER
# =============================================================================

class VisualGameRunner:
    """
    Play a visual game between two algorithms

    Shows the board after each move with:
    - Colored hexagons for each player
    - Move numbers
    - Current player indicator
    - Win detection
    """

    def __init__(self, board_size=5):
        self.board_size = board_size
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        plt.ion()  # Interactive mode

    def display_board(self, game, move_number, p1_name, p2_name):
        """
        Display current board state

        Args:
            game: HexGame instance
            move_number: Current move count
            p1_name: Player 1 name
            p2_name: Player 2 name
        """
        self.ax.clear()

        # Draw hexagons
        for i in range(self.board_size):
            for j in range(self.board_size):
                x = j + HEX_HORIZONTAL_OFFSET * i
                y = i * HEX_VERTICAL_SPACING

                hex_vertices = HEX_VERTICES + [x, y]
                hexagon = patches.Polygon(hex_vertices, fill=True,
                                        edgecolor='black', linewidth=2)

                # Color based on occupancy
                if game.board[i, j] == PLAYER_BLUE:
                    hexagon.set_facecolor('dodgerblue')
                    hexagon.set_edgecolor('darkblue')
                elif game.board[i, j] == PLAYER_RED:
                    hexagon.set_facecolor('crimson')
                    hexagon.set_edgecolor('darkred')
                else:
                    hexagon.set_facecolor('lightgray')
                    hexagon.set_edgecolor('gray')

                self.ax.add_patch(hexagon)

                # Add cell labels
                if game.board[i, j] == 0:
                    self.ax.text(x, y, f'{i},{j}', ha='center', va='center',
                               fontsize=7, alpha=0.5, color='black')

        # Add border indicators
        max_x = self.board_size + HEX_HORIZONTAL_OFFSET * (self.board_size - 1)
        max_y = (self.board_size - 1) * HEX_VERTICAL_SPACING

        # Blue borders (left-right)
        self.ax.plot([-0.7, -0.7], [-0.5, max_y + 0.5],
                    color='blue', linewidth=4, label='Blue: Left↔Right')
        self.ax.plot([max_x + 0.7, max_x + 0.7], [-0.5, max_y + 0.5],
                    color='blue', linewidth=4)

        # Red borders (top-bottom)
        self.ax.plot([-0.5, max_x + 0.5], [-0.7, -0.7],
                    color='red', linewidth=4, label='Red: Top↔Bottom')
        self.ax.plot([-0.5, max_x + 0.5], [max_y + 0.7, max_y + 0.7],
                    color='red', linewidth=4)

        # Set limits
        self.ax.set_xlim(-1, max_x + 1)
        self.ax.set_ylim(-1.2, max_y + 1.2)
        self.ax.set_aspect('equal')
        self.ax.axis('off')

        # Title with game info
        if game.game_over:
            winner_name = p1_name if game.winner == PLAYER_BLUE else p2_name
            winner_color = "BLUE" if game.winner == PLAYER_BLUE else "RED"
            title = f"🏆 GAME OVER - {winner_name} ({winner_color}) WINS! 🏆\n"
            title += f"Total moves: {move_number}"
            color = 'blue' if game.winner == PLAYER_BLUE else 'red'
        else:
            current = p1_name if game.current_player == PLAYER_BLUE else p2_name
            color_name = "BLUE" if game.current_player == PLAYER_BLUE else "RED"
            title = f"Move {move_number + 1}: {current}'s turn ({color_name})\n"
            title += f"{p1_name} (Blue) vs {p2_name} (Red)"
            color = 'black'

        self.ax.set_title(title, fontsize=14, fontweight='bold', color=color, pad=20)

        plt.draw()
        plt.pause(0.5)  # Pause to see the move


def play_visual_game(player1, player2, board_size=5, pause_time=1.0):
    """
    Play a complete game with visual display

    Args:
        player1: First player (plays Blue - left/right)
        player2: Second player (plays Red - top/bottom)
        board_size: Board size
        pause_time: Seconds to pause between moves

    Returns:
        game: Completed HexGame instance
    """
    # Get player names
    def get_name(player):
        if isinstance(player, PureMonteCarloPlayer):
            return "PureMC"
        elif isinstance(player, NaiveMCTSPlayer):
            return "NaiveMCTS"
        elif isinstance(player, AlphaZeroPlayer):
            return "AlphaZero"
        elif isinstance(player, HumanPlayer):
            return "Human"
        return "Unknown"

    p1_name = get_name(player1)
    p2_name = get_name(player2)

    print("\n" + "="*70)
    print(f"STARTING VISUAL GAME: {p1_name} (Blue) vs {p2_name} (Red)")
    print("="*70)
    print(f"Board size: {board_size}×{board_size}")
    print(f"Blue wins by connecting LEFT ↔ RIGHT")
    print(f"Red wins by connecting TOP ↔ BOTTOM")
    print("="*70 + "\n")

    game = HexGame(board_size)
    visualizer = VisualGameRunner(board_size)

    # Display initial empty board
    visualizer.display_board(game, 0, p1_name, p2_name)
    time.sleep(pause_time)

    move_count = 0

    while not game.game_over:
        # Determine current player
        if game.current_player == PLAYER_BLUE:
            current_player = player1
            current_name = p1_name
            color_name = "Blue"
        else:
            current_player = player2
            current_name = p2_name
            color_name = "Red"

        # Get move
        print(f"Move {move_count + 1}: {current_name} ({color_name}) thinking...")
        move = current_player.get_move(game)
        print(f"  → {current_name} plays at {move}")

        # Make move
        game.make_move(move)
        move_count += 1

        # Display board
        visualizer.display_board(game, move_count, p1_name, p2_name)

        # Check for win
        if game.game_over:
            winner_name = p1_name if game.winner == PLAYER_BLUE else p2_name
            winner_color = "Blue" if game.winner == PLAYER_BLUE else "Red"
            print(f"\n{'='*70}")
            print(f"🏆 GAME OVER! {winner_name} ({winner_color}) WINS! 🏆")
            print(f"{'='*70}")
            print(f"Total moves: {move_count}")
            print(f"Winner: {winner_name}")
            print(f"Connection: {winner_color} connected their sides!")
            print("="*70 + "\n")

        time.sleep(pause_time)

    # Keep final board displayed
    plt.ioff()
    plt.show()

    return game

# =============================================================================
# 10. UTILITY FUNCTIONS
# =============================================================================

def play_tournament(player1, player2, num_games=10, board_size=5, verbose=True):
    """
    Play tournament between two players

    Returns:
        (player1_wins, player2_wins, draws)
    """
    player1_wins = 0
    player2_wins = 0
    draws = 0

    # Get player names
    def get_name(player):
        if isinstance(player, PureMonteCarloPlayer):
            return "PureMC"
        elif isinstance(player, NaiveMCTSPlayer):
            return "NaiveMCTS"
        elif isinstance(player, AlphaZeroPlayer):
            return "AlphaZero"
        elif isinstance(player, HumanPlayer):
            return "Human"
        return "Unknown"

    p1_name = get_name(player1)
    p2_name = get_name(player2)

    if verbose:
        print(f"\n=== Tournament: {p1_name} vs {p2_name} ===")
        print(f"Board size: {board_size}, Games: {num_games}")

    for game_num in range(num_games):
        if verbose:
            print(f"\nGame {game_num + 1}/{num_games}")

        game = HexGame(board_size)

        # Alternate starting player
        if game_num % 2 == 0:
            current, other = player1, player2
            curr_name, other_name = p1_name, p2_name
        else:
            current, other = player2, player1
            curr_name, other_name = p2_name, p1_name

        move_count = 0
        while not game.game_over:
            if game.current_player == PLAYER_BLUE:
                move = current.get_move(game)
                if verbose:
                    print(f"  Move {move_count + 1}: {curr_name} (Blue) plays: {move}")
            else:
                move = other.get_move(game)
                if verbose:
                    print(f"  Move {move_count + 1}: {other_name} (Red) plays: {move}")

            game.make_move(move)
            move_count += 1

        # Determine winner
        if game.winner == PLAYER_BLUE:
            if game_num % 2 == 0:
                player1_wins += 1
                winner_name = p1_name
            else:
                player2_wins += 1
                winner_name = p2_name
        else:  # PLAYER_RED wins
            if game_num % 2 == 0:
                player2_wins += 1
                winner_name = p2_name
            else:
                player1_wins += 1
                winner_name = p1_name

        if verbose:
            print(f"  Result: {winner_name} wins! (Moves: {move_count})")

    if verbose:
        print(f"\n=== Tournament Results ===")
        print(f"{p1_name}: {player1_wins} wins")
        print(f"{p2_name}: {player2_wins} wins")
        if draws > 0:
            print(f"Draws: {draws}")
        print(f"Total games: {num_games}")

    return player1_wins, player2_wins, draws


def analyze_game(game, p1_name, p2_name):
    """Analyze a completed game"""
    print(f"\n{'='*70}")
    print(f"GAME ANALYSIS: {p1_name} vs {p2_name}")
    print(f"{'='*70}")
    print(f"Total moves: {np.count_nonzero(game.board)}")
    print(f"Winner: {'Blue' if game.winner == PLAYER_BLUE else 'Red'}")
    print(f"Final board:")
    print(game)
    print(f"{'='*70}")


# =============================================================================
#
# =============================================================================

def get_training_parameters(board_size):
    """Calculate training parameters based on board size"""
    base_simulations = 100
    base_iterations = 30
    base_games = 20

    # Scale parameters with board size complexity
    complexity_factor = (board_size ** 2) / 25  # Normalize to 5x5=25 squares

    simulations = int(base_simulations * complexity_factor)
    iterations = int(base_iterations * complexity_factor ** 0.5)  # Slower scaling
    games_per_iteration = int(base_games * complexity_factor ** 0.5)

    # Ensure minimum values
    simulations = max(simulations, 50)
    iterations = max(iterations, 10)
    games_per_iteration = max(games_per_iteration, 5)

    return {
        'num_iterations': iterations,
        'games_per_iteration': games_per_iteration,
        'num_simulations': simulations,
        'batch_size': min(128, 32 * board_size),
        'epochs_per_iteration': 5
    }

def train_alphazero(board_size=5, num_iterations=None, games_per_iteration=None,
                   num_simulations=None, save_dir="trained_models",
                   model=None, intensity="standard"):
    """
    Train AlphaZero from scratch with board size flexibility

    Args:
        board_size: Size of Hex board (3-13)
        num_iterations: Override auto-calculated iterations
        games_per_iteration: Override auto-calculated games per iteration
        num_simulations: Override auto-calculated simulations
        save_dir: Directory to save checkpoints and final model
        model: Path to existing model to continue training
        intensity: "quick", "standard", or "full"
    """
    # Validate board size
    if not (3 <= board_size <= 13):
        raise ValueError(f"Board size must be between 3 and 13, got {board_size}")

    # Get base parameters based on board size
    base_params = get_training_parameters(board_size)

    # Apply intensity multipliers
    intensity_multipliers = {
        "quick": 0.3,
        "standard": 1.0,
        "full": 2.0
    }

    multiplier = intensity_multipliers.get(intensity, 1.0)

    # Use provided values or calculate based on board size and intensity
    if num_iterations is None:
        num_iterations = int(base_params['num_iterations'] * multiplier)
    if games_per_iteration is None:
        games_per_iteration = int(base_params['games_per_iteration'] * multiplier)
    if num_simulations is None:
        num_simulations = int(base_params['num_simulations'] * multiplier)

    # Create board-size specific save directory
    size_save_dir = f"{save_dir}/bs_{board_size}"
    os.makedirs(size_save_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"TRAINING ALPHAZERO FOR HEX {board_size}x{board_size}")
    print(f"{'='*70}")
    print(f"Intensity: {intensity}")
    print(f"Iterations: {num_iterations}")
    print(f"Games per iteration: {games_per_iteration}")
    print(f"Simulations per move: {num_simulations}")
    print(f"Total positions to generate: ~{num_iterations * games_per_iteration * (board_size**2 / 2):,.0f}")
    print(f"Save directory: {size_save_dir}")
    print(f"{'='*70}\n")

    # Calculate number of residual blocks based on board size
    num_res_blocks = min(20, 5 + board_size)  # More blocks for larger boards

    # Initialize trainer
    trainer = AlphaZeroTrainer(board_size=board_size, num_res_blocks=num_res_blocks)

    # Load existing model if specified
    model_path = None
    if model is not None:
        if os.path.exists(model):
            trainer.load_checkpoint(model)
            model_path = model
            print(f"Continuing training from: {model}")
        else:
            print(f"Warning: Model {model} not found. Starting from scratch.")

    # Train
    trainer.train(
        num_iterations=num_iterations,
        games_per_iteration=games_per_iteration,
        num_simulations=num_simulations,
        batch_size=base_params['batch_size'],
        epochs_per_iteration=base_params['epochs_per_iteration'],
        save_checkpoints=True,
        checkpoint_dir=size_save_dir
    )

    # Save final model with board size in name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_path = f"{size_save_dir}/bs_{board_size}_{intensity}_{timestamp}.pth"
    trainer.save_model(final_model_path)

    # Plot training progress
    trainer.plot_training_progress()

    print(f"\nTraining complete! Model saved to {final_model_path}")

    return trainer, final_model_path


def load_player(model_path, num_simulations=None, device='cpu'):
    """Load a trained AlphaZero player from a model file"""
    if num_simulations is None:
        # Auto-scale simulations based on board size from filename
        import re
        match = re.search(r'bs_(\d+)', model_path)
        if match:
            board_size = int(match.group(1))
            base_sims = 50
            complexity = (board_size ** 2) / 25
            num_simulations = int(base_sims * complexity)
        else:
            num_simulations = 100  # default

    player = AlphaZeroPlayer(model_path=model_path,
                            num_simulations=num_simulations,
                            device=device)
    return player


def play_visual_game_with_options(player1, player2, board_size=5,
                                 pause_time=1.0, starting_player='blue'):
    """
    Play a visual game with option to choose starting player

    Args:
        player1: Blue player (connects left-right)
        player2: Red player (connects top-bottom)
        board_size: Board size
        pause_time: Seconds between moves
        starting_player: 'blue' or 'red' to choose who starts
    """
    # Get player names
    def get_name(player):
        if isinstance(player, PureMonteCarloPlayer):
            return "PureMC"
        elif isinstance(player, NaiveMCTSPlayer):
            return "NaiveMCTS"
        elif isinstance(player, AlphaZeroPlayer):
            return "AlphaZero"
        elif isinstance(player, HumanPlayer):
            return "Human"
        return "Unknown"

    p1_name = get_name(player1)
    p2_name = get_name(player2)

    print(f"\n{'='*70}")
    print(f"STARTING VISUAL GAME: {p1_name} (Blue) vs {p2_name} (Red)")
    print(f"Board size: {board_size}×{board_size}")
    print(f"Starting player: {starting_player}")
    print(f"Blue wins by connecting LEFT ↔ RIGHT")
    print(f"Red wins by connecting TOP ↔ BOTTOM")
    print(f"{'='*70}\n")

    game = HexGame(board_size)

    # Adjust starting player if needed
    if starting_player == 'red':
        # Skip Blue's first move by making it play a dummy move (not on board)
        # Actually, we just need to swap players conceptually
        # We'll handle this by swapping the order of moves
        players = {'blue': player2, 'red': player1}  # Swapped
        player_names = {'blue': p2_name, 'red': p1_name}
    else:
        players = {'blue': player1, 'red': player2}
        player_names = {'blue': p1_name, 'red': p2_name}

    visualizer = VisualGameRunner(board_size)
    visualizer.display_board(game, 0, p1_name, p2_name)
    time.sleep(pause_time)

    move_count = 0

    while not game.game_over:
        # Determine current player
        if game.current_player == PLAYER_BLUE:
            current_player = players['blue']
            current_name = player_names['blue']
            color_name = "Blue"
        else:
            current_player = players['red']
            current_name = player_names['red']
            color_name = "Red"

        # Get move
        print(f"Move {move_count + 1}: {current_name} ({color_name}) thinking...")
        move = current_player.get_move(game)
        print(f"  → {current_name} plays at {move}")

        # Make move
        game.make_move(move)
        move_count += 1

        # Display board
        visualizer.display_board(game, move_count, p1_name, p2_name)

        # Check for win
        if game.game_over:
            winner_name = p1_name if game.winner == PLAYER_BLUE else p2_name
            winner_color = "Blue" if game.winner == PLAYER_BLUE else "Red"
            print(f"\n{'='*70}")
            print(f"🏆 GAME OVER! {winner_name} ({winner_color}) WINS! 🏆")
            print(f"{'='*70}")
            print(f"Total moves: {move_count}")
            print(f"Winner: {winner_name}")
            print(f"Connection: {winner_color} connected their sides!")
            print(f"{'='*70}\n")

        time.sleep(pause_time)

    # Keep final board displayed
    plt.ioff()
    plt.show()

    return game

def list_available_models(models_dir="trained_models"):
    """List all available trained models"""
    models = []
    if os.path.exists(models_dir):
        for root, dirs, files in os.walk(models_dir):
            for file in files:
                if file.endswith('.pth'):
                    full_path = os.path.join(root, file)
                    # Extract board size from path
                    import re
                    match = re.search(r'bs_(\d+)', full_path)
                    board_size = int(match.group(1)) if match else "Unknown"

                    # Get file size
                    size_mb = os.path.getsize(full_path) / (1024 * 1024)

                    models.append({
                        'path': full_path,
                        'board_size': board_size,
                        'size_mb': f"{size_mb:.1f}MB",
                        'filename': file
                    })

    return models

if __name__ == "__main__":

    print("""
    ╔═══════════════════════════════════════════════════════════════════╗
    ║         HEX ALPHAZERO - FLEXIBLE BOARD SIZE IMPLEMENTATION        ║
    ╚═══════════════════════════════════════════════════════════════════╝

    Available options:

    1. Train AlphaZero (custom board size)
    2. Play visual game
    3. Run tournament
    4. List available models
    5. Compare different algorithms

    Press Ctrl+C at any time to cancel.
    """)

    try:
        choice = input("\nChoose option (1-5, or 'q' to quit): ").strip()

        if choice == '1':
            print("\n=== TRAINING ALPHAZERO ===")

            # Get board size
            while True:
                try:
                    board_size = int(input("Board size (3-13, recommended: 5): ").strip())
                    if 3 <= board_size <= 13:
                        break
                    print("Board size must be between 3 and 13.")
                except ValueError:
                    print("Please enter a valid number.")

            # Get intensity
            print("\nTraining intensity:")
            print("1. Quick (~30% of standard)")
            print("2. Standard (balanced)")
            print("3. Full (double standard)")

            intensity_choice = input("\nSelect intensity (1-3): ").strip()
            intensity_map = {"1": "quick", "2": "standard", "3": "full"}
            intensity = intensity_map.get(intensity_choice, "standard")

            # Check for existing models
            models_dir = f"trained_models/bs_{board_size}"
            existing_models = []
            if os.path.exists(models_dir):
                existing_models = [f for f in os.listdir(models_dir) if f.endswith('.pth')]

            if existing_models:
                print(f"\nFound {len(existing_models)} existing model(s) for board size {board_size}.")
                continue_train = input("Continue training from existing model? (y/n): ").strip().lower()
                if continue_train == 'y':
                    print("\nAvailable models:")
                    for i, model in enumerate(existing_models[:5]):  # Show first 5
                        print(f"  {i+1}. {model}")
                    model_choice = input("\nSelect model number or press Enter to start fresh: ").strip()
                    if model_choice.isdigit() and 1 <= int(model_choice) <= len(existing_models):
                        model_to_load = os.path.join(models_dir, existing_models[int(model_choice)-1])
                        print(f"Loading model: {model_to_load}")
                        trainer, model_path = train_alphazero(
                            board_size=board_size,
                            intensity=intensity,
                            model=model_to_load
                        )
                    else:
                        trainer, model_path = train_alphazero(
                            board_size=board_size,
                            intensity=intensity
                        )
                else:
                    trainer, model_path = train_alphazero(
                        board_size=board_size,
                        intensity=intensity
                    )
            else:
                trainer, model_path = train_alphazero(
                    board_size=board_size,
                    intensity=intensity
                )

            print(f"\nTraining completed! Model saved to: {model_path}")

        elif choice == '2':
            print("\n=== PLAY VISUAL GAME ===")

            # List available models
            available_models = list_available_models()
            if available_models:
                print("\nAvailable trained models:")
                for i, model in enumerate(available_models[:10]):  # Show first 10
                    print(f"  {i+1}. {model['filename']} (Board: {model['board_size']}x{model['board_size']}, {model['size_mb']})")
                use_model = input("\nUse trained model? (y/n): ").strip().lower()

                if use_model == 'y' and available_models:
                    model_choice = input("Select model number (or Enter for default 5x5): ").strip()
                    if model_choice.isdigit() and 1 <= int(model_choice) <= len(available_models):
                        model_path = available_models[int(model_choice)-1]['path']
                        board_size = available_models[int(model_choice)-1]['board_size']
                        alphazero_player = load_player(model_path)
                        print(f"Loaded model for board size {board_size}")
                    else:
                        # Default to 5x5 if available
                        default_5x5 = [m for m in available_models if m['board_size'] == 5]
                        if default_5x5:
                            model_path = default_5x5[0]['path']
                            board_size = 5
                            alphazero_player = load_player(model_path)
                            print(f"Using default 5x5 model")
                        else:
                            board_size = 5
                            network = HexNetwork(board_size)
                            alphazero_player = AlphaZeroPlayer(network=network, num_simulations=50)
                            print("No trained model found. Using untrained network.")
                else:
                    board_size = int(input("Board size (3-13): ").strip())
                    network = HexNetwork(board_size)
                    alphazero_player = AlphaZeroPlayer(network=network, num_simulations=50)
            else:
                board_size = int(input("Board size (3-13): ").strip())
                network = HexNetwork(board_size)
                alphazero_player = AlphaZeroPlayer(network=network, num_simulations=50)

            # Choose opponent
            print("\nChoose opponent:")
            print("1. AlphaZero (self-play)")
            print("2. Naive MCTS")
            print("3. Pure Monte Carlo")
            print("4. Human")

            opponent_choice = input("\nSelect opponent (1-4): ").strip()

            if opponent_choice == '1':
                opponent = alphazero_player
                opponent_name = "AlphaZero2"
            elif opponent_choice == '2':
                opponent = NaiveMCTSPlayer(num_simulations=1000)
                opponent_name = "NaiveMCTS"
            elif opponent_choice == '3':
                opponent = PureMonteCarloPlayer(num_simulations=1000)
                opponent_name = "PureMC"
            else:
                opponent = HumanPlayer()
                opponent_name = "Human"

            # Choose starting player
            starting_player = input("\nStarting player (blue/red) [blue]: ").strip().lower()
            if starting_player not in ['blue', 'red']:
                starting_player = 'blue'

            # Play game
            game = play_visual_game_with_options(
                player1=alphazero_player,
                player2=opponent,
                board_size=board_size,
                pause_time=1.0,
                starting_player=starting_player
            )

            analyze_game(game, "AlphaZero", opponent_name)

        elif choice == '3':
            print("\n=== RUN TOURNAMENT ===")

            # Get board size
            board_size = int(input("Board size (3-13): ").strip())
            num_games = int(input("Number of games per matchup: ").strip())

            # Create players
            print("\nLoading/creating players...")

            # Try to load trained model
            model_dir = f"trained_models/bs_{board_size}"
            trained_model = None
            if os.path.exists(model_dir):
                model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
                if model_files:
                    trained_model = os.path.join(model_dir, model_files[0])
                    alphazero = load_player(trained_model)
                    print(f"Loaded trained AlphaZero from {model_files[0]}")
                else:
                    network = HexNetwork(board_size)
                    alphazero = AlphaZeroPlayer(network=network, num_simulations=100)
                    print("Using untrained AlphaZero")
            else:
                network = HexNetwork(board_size)
                alphazero = AlphaZeroPlayer(network=network, num_simulations=100)
                print("Using untrained AlphaZero")

            # Create other players
            naive_mcts = NaiveMCTSPlayer(num_simulations=1000)
            pure_mc = PureMonteCarloPlayer(num_simulations=1000)

            # Run matchups
            print(f"\nRunning tournament on {board_size}x{board_size} board...")

            print("\n1. AlphaZero vs Naive MCTS:")
            az_wins1, nm_wins, draws1 = play_tournament(
                alphazero, naive_mcts,
                num_games=num_games,
                board_size=board_size,
                verbose=True
            )

            print("\n2. AlphaZero vs Pure Monte Carlo:")
            az_wins2, pm_wins, draws2 = play_tournament(
                alphazero, pure_mc,
                num_games=num_games,
                board_size=board_size,
                verbose=True
            )

            print("\n3. Naive MCTS vs Pure Monte Carlo:")
            nm_wins2, pm_wins2, draws3 = play_tournament(
                naive_mcts, pure_mc,
                num_games=num_games,
                board_size=board_size,
                verbose=True
            )

            # Summary
            print("\n" + "="*70)
            print("TOURNAMENT SUMMARY")
            print("="*70)
            print(f"Board size: {board_size}x{board_size}")
            print(f"Games per matchup: {num_games}")
            print(f"\nAlphaZero total: {az_wins1 + az_wins2}/{num_games*2} "
                  f"({(az_wins1 + az_wins2) / (num_games*2) * 100:.1f}%)")
            print(f"Naive MCTS total: {nm_wins + nm_wins2}/{num_games*2} "
                  f"({(nm_wins + nm_wins2) / (num_games*2) * 100:.1f}%)")
            print(f"Pure Monte Carlo total: {pm_wins + pm_wins2}/{num_games*2} "
                  f"({(pm_wins + pm_wins2) / (num_games*2) * 100:.1f}%)")
            print(f"{'='*70}")

        elif choice == '4':
            print("\n=== AVAILABLE MODELS ===")
            available_models = list_available_models()

            if not available_models:
                print("No trained models found in 'trained_models' directory.")
            else:
                print(f"Found {len(available_models)} model(s):\n")

                # Group by board size
                models_by_size = {}
                for model in available_models:
                    size = model['board_size']
                    if size not in models_by_size:
                        models_by_size[size] = []
                    models_by_size[size].append(model)

                # Display by board size
                for size in sorted(models_by_size.keys()):
                    print(f"\nBoard size {size}x{size}:")
                    print("-" * 30)
                    for model in models_by_size[size]:
                        print(f"  • {model['filename']} ({model['size_mb']})")
                        print(f"    Path: {model['path']}")

        elif choice == '5':
            print("\n=== ALGORITHM COMPARISON ===")

            board_size = int(input("Board size for comparison (3-7 recommended): ").strip())
            num_games = int(input("Number of games per comparison: ").strip())

            print(f"\nComparing algorithms on {board_size}x{board_size} board...")

            # Create players
            network = HexNetwork(board_size)

            players = {
                "Pure MC (1000 sim)": PureMonteCarloPlayer(num_simulations=1000),
                "Naive MCTS (1000 sim)": NaiveMCTSPlayer(num_simulations=1000),
                "AlphaZero (untrained, 100 sim)": AlphaZeroPlayer(network=network, num_simulations=100),
                "AlphaZero (untrained, 500 sim)": AlphaZeroPlayer(network=network, num_simulations=500),
            }

            # Try to add trained AlphaZero if available
            model_dir = f"trained_models/bs_{board_size}"
            if os.path.exists(model_dir):
                model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
                if model_files:
                    trained_model = os.path.join(model_dir, model_files[0])
                    trained_az = load_player(trained_model)
                    players[f"AlphaZero (trained, 100 sim)"] = trained_az

            player_names = list(players.keys())
            results = {}

            # Run comparisons
            for i in range(len(player_names)):
                for j in range(i + 1, len(player_names)):
                    p1_name = player_names[i]
                    p2_name = player_names[j]
                    p1 = players[p1_name]
                    p2 = players[p2_name]

                    print(f"\n{p1_name} vs {p2_name}:")
                    wins1, wins2, draws = play_tournament(
                        p1, p2, num_games, board_size, verbose=False
                    )

                    key = f"{p1_name} vs {p2_name}"
                    results[key] = {
                        f"{p1_name} wins": wins1,
                        f"{p2_name} wins": wins2,
                        "draws": draws
                    }

                    print(f"  Result: {wins1}-{wins2}-{draws} "
                          f"({wins1/num_games*100:.1f}% vs {wins2/num_games*100:.1f}%)")

            # Display summary
            print("\n" + "="*70)
            print("COMPARISON SUMMARY")
            print("="*70)
            for matchup, result in results.items():
                print(f"\n{matchup}:")
                for player, wins in result.items():
                    if player != "draws":
                        percentage = wins/num_games*100
                        print(f"  {player}: {wins} ({percentage:.1f}%)")

        elif choice.lower() == 'q':
            print("Goodbye!")

        else:
            print("Invalid choice. Running demo...")
            # Quick demo
            print("\nRunning quick demo with 3x3 board...")
            trainer, model_path = train_alphazero(
                board_size=3,
                intensity="quick"
            )

    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
