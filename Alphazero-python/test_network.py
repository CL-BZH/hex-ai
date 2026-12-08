"""
Test what the AlphaZero network actually learned
"""
import torch
import numpy as np
from hex_alphazero import HexGame, HexNetwork, PLAYER_BLUE, PLAYER_RED

def test_simple_positions():
    """Test network on simple, obvious positions"""

    # Load trained model
    model_path = "trained_models/final_model.pth"
    network = HexNetwork(5).to('cpu')
    checkpoint = torch.load(model_path, map_location='cpu')
    network.load_state_dict(checkpoint['network_state_dict'])
    network.eval()

    print("=" * 70)
    print("TESTING NETWORK UNDERSTANDING")
    print("=" * 70)

    # Test 1: Empty board
    print("\n### TEST 1: Empty board (Blue to move)")
    game = HexGame(5)
    board_tensor = torch.FloatTensor(game.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        log_policy, value = network(board_tensor)
        value = value.cpu().item()
    print(f"Value: {value:.3f}")
    print("Expected: ~0 (fair position)")

    # Test 2: Blue has obvious winning move
    print("\n### TEST 2: Blue has winning move at (0,4)")
    game = HexGame(5)
    game.make_move((0, 0))  # Blue
    game.make_move((1, 0))  # Red
    game.make_move((0, 1))  # Blue
    game.make_move((2, 0))  # Red
    game.make_move((0, 2))  # Blue
    game.make_move((3, 0))  # Red
    game.make_move((0, 3))  # Blue
    game.make_move((3, 1))  # Red
    # Blue to move - (0,4) is winning move that connects left to right

    print(game)
    board_tensor = torch.FloatTensor(game.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        log_policy, value = network(board_tensor)
        policy = torch.exp(log_policy).cpu().numpy()[0]
        value = value.cpu().item()

    max_policy = np.max(policy)
    max_policy_idx = np.argmax(policy)
    best_move = game.index_to_move(max_policy_idx)
    winning_move_idx = game.move_to_index((0, 4))
    print(f"Value (Blue's perspective): {value:.3f}")
    print(f"Best move according to policy: {best_move} (policy = {max_policy:.3f})")
    print(f"Policy on winning move (0,4): {policy[winning_move_idx]:.3f}")
    print("Expected: Value close to +1, policy high on (0,4)")

    # Test 3: Red has obvious winning move
    print("\n### TEST 3: Red has winning move")
    game = HexGame(5)
    game.make_move((0, 0))  # Blue
    game.make_move((0, 1))  # Red
    game.make_move((1, 0))  # Blue
    game.make_move((1, 1))  # Red
    game.make_move((2, 0))  # Blue
    game.make_move((2, 1))  # Red
    game.make_move((4, 0))  # Blue
    game.make_move((3, 1))  # Red
    game.make_move((3, 0))  # Blue
    # Red to move, (4,1) wins
    print(game)
    board_tensor = torch.FloatTensor(game.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        log_policy, value = network(board_tensor)
        policy = torch.exp(log_policy).cpu().numpy()[0]
        value = value.cpu().item()

    # Transpose policy back for RED
    if game.current_player == PLAYER_RED:
        bs = game.board_size
        policy = policy.reshape(bs, bs).T.flatten()

    max_policy = np.max(policy)
    max_policy_idx = np.argmax(policy)
    best_move = game.index_to_move(max_policy_idx)
    winning_move_idx = game.move_to_index((4, 1))
    print(f"Value (Red's perspective): {value:.3f}")
    print(f"Best move according to policy: {best_move} (policy = {max_policy:.3f})")
    print(f"Policy on winning move (4,1): {policy[winning_move_idx]:.3f}")
    print("Expected: Value close to +1, policy high on (4,1)")


if __name__ == "__main__":
    test_simple_positions()
