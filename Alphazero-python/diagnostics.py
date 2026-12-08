"""
Comprehensive diagnostics for AlphaZero Hex implementation

Run these tests after training to identify what's wrong.
"""

import torch
import numpy as np
from hex_alphazero import HexGame, HexNetwork, AlphaZeroMCTS, PLAYER_BLUE, PLAYER_RED

def test_1_network_on_simple_position():
    """Test if network can recognize a winning move"""
    print("=" * 70)
    print("TEST 1: Network prediction on simple winning position")
    print("=" * 70)

    # Create position where Blue has 1 move to win
    game = HexGame(5)
    game.make_move((0, 0))  # Blue
    game.make_move((1, 0))  # Red
    game.make_move((0, 1))  # Blue
    game.make_move((1, 1))  # Red
    game.make_move((0, 3))  # Blue
    game.make_move((1, 2))  # Red
    # Blue to move, (0, 2) connects and wins

    print("\nBoard:")
    print(game)
    print(f"Blue to move. Winning move: (0, 2)")

    # Load your trained model
    model_path = "trained_models/final_model.pth"  # Adjust path
    network = HexNetwork(5).to('cpu')
    checkpoint = torch.load(model_path, map_location='cpu')
    network.load_state_dict(checkpoint['network_state_dict'])
    network.eval()

    # Get network prediction
    board_tensor = torch.FloatTensor(game.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        log_policy, value = network(board_tensor)
        policy = torch.exp(log_policy).cpu().numpy()[0]
        value = value.cpu().item()

    # Check predictions
    winning_move_idx = game.move_to_index((0, 2))
    legal_moves = game.get_legal_moves()

    print(f"\nNetwork value prediction: {value:.3f}")
    print(f"Winning move (0,2) policy: {policy[winning_move_idx]:.4f}")

    # Show top 3 moves by policy
    legal_indices = [game.move_to_index(m) for m in legal_moves]
    legal_policies = [(game.index_to_move(idx), policy[idx]) for idx in legal_indices]
    legal_policies.sort(key=lambda x: x[1], reverse=True)

    print("\nTop 3 moves by policy:")
    for i, (move, prob) in enumerate(legal_policies[:3]):
        marker = "✓ WINNING MOVE" if move == (0, 2) else ""
        print(f"  {i+1}. {move}: {prob:.4f} {marker}")

    # Verdict
    print("\n" + "-" * 70)
    if legal_policies[0][0] == (0, 2):
        print("✓ PASS: Network recognizes winning move!")
    else:
        print("✗ FAIL: Network doesn't recognize winning move")
        print("  → Policy head not learning properly")

    if value > 0.5:
        print("✓ PASS: Network evaluates position as winning")
    else:
        print("✗ FAIL: Network doesn't recognize this is a winning position")
        print("  → Value head not learning properly")


def test_2_mcts_visit_distribution():
    """Test if MCTS is exploring or stuck on first move"""
    print("\n" + "=" * 70)
    print("TEST 2: MCTS exploration (visit count distribution)")
    print("=" * 70)

    #game = HexGame(5)
    # Create position where Blue has 1 move to win
    game = HexGame(5)
    game.make_move((0, 0))  # Blue
    game.make_move((1, 0))  # Red
    game.make_move((0, 1))  # Blue
    game.make_move((1, 1))  # Red
    game.make_move((0, 3))  # Blue
    game.make_move((1, 2))  # Red
    # Blue to move, (0, 2) connects and wins

    print("\nBoard:")
    print(game)
    print(f"Blue to move. Winning move: (0, 2)")

    # Load model
    model_path = "trained_models/final_model.pth"
    network = HexNetwork(5).to('cpu')
    checkpoint = torch.load(model_path, map_location='cpu')
    network.load_state_dict(checkpoint['network_state_dict'])
    network.eval()

    mcts = AlphaZeroMCTS(network, num_simulations=100, c_puct=3.0, device='cpu')

    # Run MCTS
    move_probs, root_value = mcts.search(game)

    # Get visit counts (reconstruct from move_probs and num_simulations)
    legal_moves = game.get_legal_moves()
    visit_info = []
    for move in legal_moves:
        idx = game.move_to_index(move)
        prob = move_probs[idx]
        # With temperature=1, prob = visits^(1/temp) / sum(...)
        # Approximately: visits ≈ prob * num_simulations
        approx_visits = prob * 100
        visit_info.append((move, prob, approx_visits))

    visit_info.sort(key=lambda x: x[2], reverse=True)

    print("\nVisit distribution:")
    for move, prob, visits in visit_info:
        bar = "█" * int(visits / 2)
        print(f"  {move}: {visits:5.1f} visits {bar}")

    # Check if exploring
    top_visits = visit_info[0][2]
    second_visits = visit_info[1][2] if len(visit_info) > 1 else 0

    print("\n" + "-" * 70)
    if top_visits > 90:
        print("✗ FAIL: MCTS stuck on one move (>90% visits)")
        print("  → c_puct too low or network policy too sharp")
    elif second_visits > 10:
        print("✓ PASS: MCTS exploring multiple moves")
    else:
        print("⚠  WARNING: Limited exploration")


def test_3_value_sign_check():
    """Verify value signs are consistent"""
    print("\n" + "=" * 70)
    print("TEST 3: Value sign consistency")
    print("=" * 70)

    # Test on a position, then make a move and check if value flips
    game1 = HexGame(5)
    game1.make_move((2, 2))  # Blue center

    model_path = "trained_models/final_model.pth"
    network = HexNetwork(5).to('cpu')
    checkpoint = torch.load(model_path, map_location='cpu')
    network.load_state_dict(checkpoint['network_state_dict'])
    network.eval()

    # Value from Blue's perspective
    board_tensor1 = torch.FloatTensor(game1.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        _, value1 = network(board_tensor1)
        value1 = value1.cpu().item()

    # Make Red's move
    game2 = game1.clone()
    game2.make_move((1, 2))  # Red responds

    # Value from Blue's perspective (current_player is Blue)
    board_tensor2 = torch.FloatTensor(game2.get_board_representation()).unsqueeze(0)
    with torch.no_grad():
        _, value2 = network(board_tensor2)
        value2 = value2.cpu().item()

    print(f"\nAfter Blue's move - Value (Blue's perspective): {value1:.3f}")
    print(f"After Red's move - Value (Blue's perspective):  {value2:.3f}")
    print(f"Difference: {abs(value1 - value2):.3f}")

    print("\n" + "-" * 70)
    print("Expected: Values should be similar (small difference)")
    print("If difference > 0.5: might indicate sign bug")


def test_4_check_training_labels():
    """Verify training labels are correct"""
    print("\n" + "=" * 70)
    print("TEST 4: Training label correctness")
    print("=" * 70)

    # Simulate one self-play game with untrained network
    network = HexNetwork(5).to('cpu')
    network.eval()

    from hex_alphazero import play_game
    game_history = play_game(network, board_size=5, num_simulations=10, device='cpu')

    # Check last position (should be terminal)
    last_example = game_history[-1]

    print(f"\nGame length: {len(game_history)} moves")
    print(f"Winner: {game_history[0]['value']} from first player's perspective")

    # Check if labels alternate correctly
    blue_positions = [ex for ex in game_history if ex['player'] == PLAYER_BLUE]
    red_positions = [ex for ex in game_history if ex['player'] == PLAYER_RED]

    blue_values = [ex['value'] for ex in blue_positions]
    red_values = [ex['value'] for ex in red_positions]

    print(f"\nBlue positions: {len(blue_positions)}, all values: {set(blue_values)}")
    print(f"Red positions: {len(red_positions)}, all values: {set(red_values)}")

    # All blues should have same value, all reds should have opposite
    if len(set(blue_values)) == 1 and len(set(red_values)) == 1:
        if blue_values[0] == -red_values[0]:
            print("\n✓ PASS: Training labels are consistent")
        else:
            print("\n✗ FAIL: Blue and Red values don't sum to zero!")
    else:
        print("\n✗ FAIL: Values not consistent within same player!")


# Run all tests
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("ALPHAZERO HEX DIAGNOSTICS")
    print("=" * 70)

    try:
        test_1_network_on_simple_position()
    except Exception as e:
        print(f"Test 1 failed with error: {e}")

    try:
        test_2_mcts_visit_distribution()
    except Exception as e:
        print(f"Test 2 failed with error: {e}")

    try:
        test_3_value_sign_check()
    except Exception as e:
        print(f"Test 3 failed with error: {e}")

    try:
        test_4_check_training_labels()
    except Exception as e:
        print(f"Test 4 failed with error: {e}")

    print("\n" + "=" * 70)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 70)
