"""Smoke tests for MCTS implementation."""
import pytest
import torch
import random
import numpy as np

from hive.types import GameState, Color, Bug, Piece
from hive.mcts.mcts import MCTS, MCTSConfig, MCTSNode, run_mcts
from hive.nn.model import HiveNet, create_model
from hive.rules.movegen import generate_moves

# Disable torch.compile for stable testing
torch._dynamo.config.suppress_errors = True
# Replace torch.compile with identity function for tests
original_compile = torch.compile
torch.compile = lambda x, **kwargs: x

def create_test_model():
    """Create a small test model for testing (CPU only, no optimizations)."""
    config = {
        'node_dim': 24,
        'hidden_dim': 64,  # Smaller for testing
        'gnn_layers': 2,
        'edge_dim': 26,
        'global_dim': 17
    }
    model = create_model(config)
    # Ensure model stays on CPU for testing
    model = model.cpu()
    model.eval()
    return model

def test_mcts_node_creation():
    """Test basic MCTS node creation and properties."""
    state = GameState.initial()
    node = MCTSNode(state)
    
    assert node.state == state
    assert node.parent is None
    assert node.parent_move is None
    assert not node.is_expanded
    assert node.is_leaf()
    assert not node.is_terminal

def test_mcts_node_expansion():
    """Test MCTS node expansion."""
    state = GameState.initial()
    node = MCTSNode(state)
    
    legal_moves = generate_moves(state)
    priors = torch.ones(len(legal_moves)) / len(legal_moves)  # Uniform priors
    value = 0.1
    
    node.expand(legal_moves, priors, value)
    
    assert node.is_expanded
    assert not node.is_leaf()
    assert len(node.legal_moves) == len(legal_moves)
    assert node.nn_value == value
    assert len(node.stats) == len(legal_moves)

def test_mcts_node_terminal_expansion():
    """Test expansion of terminal node (no legal moves)."""
    state = GameState.initial()
    node = MCTSNode(state)
    
    # Expand with no legal moves (terminal)
    node.expand([], torch.tensor([]), 0.0)
    
    assert node.is_expanded
    assert node.is_terminal
    assert len(node.legal_moves) == 0

def test_mcts_node_child_selection():
    """Test PUCT child selection."""
    state = GameState.initial()
    node = MCTSNode(state)
    
    legal_moves = generate_moves(state)
    priors = torch.ones(len(legal_moves)) / len(legal_moves)
    
    node.expand(legal_moves, priors, 0.1)
    
    config = MCTSConfig(c_puct=1.0)
    
    # Select child multiple times
    selections = []
    for _ in range(10):
        move_idx, child = node.select_child(config)
        selections.append(move_idx)
        
        # Simulate some visits to change selection
        child.parent.backup(move_idx, random.uniform(-1, 1))
    
    # Should explore different moves
    assert len(set(selections)) > 1

def test_mcts_backup():
    """Test value backup through tree."""
    state = GameState.initial()
    root = MCTSNode(state)
    
    legal_moves = generate_moves(state)
    priors = torch.ones(len(legal_moves)) / len(legal_moves)
    root.expand(legal_moves, priors, 0.0)
    
    # Select a child and backup value
    config = MCTSConfig()
    move_idx, child = root.select_child(config)
    
    initial_visits = root.stats[move_idx].visits
    root.backup(move_idx, 0.5)
    
    assert root.stats[move_idx].visits == initial_visits + 1
    assert root.stats[move_idx].total_value == 0.5

def test_mcts_action_probabilities():
    """Test action probability computation."""
    state = GameState.initial()
    node = MCTSNode(state)
    
    legal_moves = generate_moves(state)[:3]  # Use first 3 moves for simplicity
    priors = torch.tensor([0.5, 0.3, 0.2])
    node.expand(legal_moves, priors, 0.0)
    
    # Simulate some visits with different values
    node.stats[0].visits = 10
    node.stats[0].total_value = 5.0
    node.stats[1].visits = 5
    node.stats[1].total_value = 1.0
    node.stats[2].visits = 1
    node.stats[2].total_value = 0.5
    
    # Test temperature = 0 (argmax)
    probs = node.get_action_probs(temperature=0.0)
    assert torch.argmax(probs).item() == 0  # Most visited
    assert torch.sum(probs).item() == pytest.approx(1.0)
    
    # Test temperature = 1 (proportional)
    probs = node.get_action_probs(temperature=1.0)
    assert torch.sum(probs).item() == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2]  # Proportional to visits

def test_mcts_smoke():
    """Smoke test for full MCTS run."""
    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    model = create_test_model()
    config = MCTSConfig(sims=10, add_noise=False)  # Small number for testing
    
    state = GameState.initial()
    mcts = MCTS(model, config, optimize=False)  # Disable optimizations for testing
    
    # Should not crash
    root = mcts.search(state)
    
    assert root.is_expanded
    assert len(root.legal_moves) > 0
    assert root.nn_value is not None
    
    # Should have some visits
    total_visits = sum(stats.visits for stats in root.stats.values())
    assert total_visits >= config.sims

def test_mcts_deterministic():
    """Test MCTS produces consistent results with same seed."""
    model = create_test_model()
    config = MCTSConfig(sims=20, add_noise=False)
    state = GameState.initial()
    
    # Run twice with same seed
    results = []
    for _ in range(2):
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        
        best_move, action_probs, root = run_mcts(model, state, config)
        results.append((best_move, action_probs))
    
    # Should get same move (when temperature=0 in late game)
    move1, probs1 = results[0]
    move2, probs2 = results[1]
    
    # For ply=0, temperature=1, so moves might differ
    # But probabilities should be similar
    assert torch.allclose(probs1, probs2, atol=0.1)

def test_mcts_visit_distribution():
    """Test that visit distribution sums to simulation count."""
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    model = create_test_model()
    config = MCTSConfig(sims=50, add_noise=False)
    state = GameState.initial()
    
    mcts = MCTS(model, config)
    root = mcts.search(state)
    
    # Visit counts should sum to approximately simulation count
    total_visits = sum(stats.visits for stats in root.stats.values())
    
    # Some variance due to root node evaluation, but should be close
    assert total_visits >= config.sims * 0.8
    assert total_visits <= config.sims * 1.2

def test_mcts_with_position():
    """Test MCTS with a non-initial position."""
    model = create_test_model()
    config = MCTSConfig(sims=10, add_noise=False)
    
    # Create position with pieces
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    state.white_queen_placed = True
    state.black_queen_placed = False
    state.ply = 2
    
    mcts = MCTS(model, config)
    root = mcts.search(state)
    
    assert root.is_expanded
    assert len(root.legal_moves) > 0
    
    # Should be able to get best move
    best_move, probs = mcts.get_best_move(root, temperature=0.0)
    assert best_move in root.legal_moves
    assert torch.sum(probs).item() == pytest.approx(1.0)

def test_mcts_resign_check():
    """Test resign threshold checking."""
    model = create_test_model()
    config = MCTSConfig(resign_threshold=-0.9)
    
    state = GameState.initial()
    root = MCTSNode(state)
    root.nn_value = -0.95  # Below threshold
    
    mcts = MCTS(model, config)
    assert mcts.should_resign(root)
    
    root.nn_value = -0.5  # Above threshold
    assert not mcts.should_resign(root)

def test_run_mcts_interface():
    """Test the high-level run_mcts interface."""
    torch.manual_seed(42)
    
    model = create_test_model()
    config = MCTSConfig(sims=5)
    state = GameState.initial()
    
    best_move, action_probs, root = run_mcts(model, state, config)
    
    assert best_move in root.legal_moves
    assert len(action_probs) == len(root.legal_moves)
    assert torch.sum(action_probs).item() == pytest.approx(1.0)
    assert all(p >= 0 for p in action_probs)

def test_mcts_temperature_schedule():
    """Test temperature scheduling based on game phase."""
    model = create_test_model()
    
    # Early game - should use temperature=1
    state = GameState.initial()
    state.ply = 5
    config = MCTSConfig(sims=5, temp_moves=20)
    
    _, action_probs1, _ = run_mcts(model, state, config)
    
    # Late game - should use temperature=0
    state.ply = 25
    _, action_probs2, _ = run_mcts(model, state, config)
    
    # Late game should be more focused (higher entropy in early game)
    entropy1 = -torch.sum(action_probs1 * torch.log(action_probs1 + 1e-8))
    entropy2 = -torch.sum(action_probs2 * torch.log(action_probs2 + 1e-8))
    
    # Early game should have higher entropy (more exploration)
    assert entropy1 >= entropy2