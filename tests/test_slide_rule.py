"""Property tests for freedom-to-move gate rule."""
import pytest
from hypothesis import given, strategies as st, assume
from hive.types import Board, Bug, Color, Piece
from hive.rules.board import (
    shoulder_hexes, is_gate_blocked, neighbors, is_occupied
)

# Strategy for generating hex coordinates within reasonable bounds
hex_strategy = st.tuples(
    st.integers(min_value=-5, max_value=5),
    st.integers(min_value=-5, max_value=5)
)

# Strategy for generating bugs
bug_strategy = st.builds(
    Bug,
    color=st.sampled_from(list(Color)),
    kind=st.sampled_from(list(Piece))
)

@given(hex_strategy)
def test_shoulder_hexes_property(src):
    """Property: Adjacent hexes always have exactly 2 shoulder hexes."""
    for dst in neighbors(src):
        shoulders = shoulder_hexes(src, dst)
        assert len(shoulders) == 2
        
        # Both shoulders should be neighbors of both src and dst
        for shoulder in shoulders:
            assert shoulder in neighbors(src)
            assert shoulder in neighbors(dst)

@given(hex_strategy, hex_strategy)
def test_shoulder_hexes_non_adjacent(src, dst):
    """Property: Non-adjacent hexes should raise ValueError."""
    assume(dst not in neighbors(src))  # Only test non-adjacent pairs
    
    with pytest.raises(ValueError):
        shoulder_hexes(src, dst)

def test_gate_blocking_exhaustive():
    """Test all possible gate configurations for a single edge."""
    src = (0, 0)
    dst = (1, 0)
    s1, s2 = shoulder_hexes(src, dst)
    
    # Test all 4 possible states of shoulder occupancy
    test_cases = [
        (False, False, False),  # Both empty -> not blocked
        (True, False, False),   # One occupied -> not blocked
        (False, True, False),   # Other occupied -> not blocked
        (True, True, True),     # Both occupied -> blocked
    ]
    
    for s1_occupied, s2_occupied, expected_blocked in test_cases:
        board: Board = {}
        if s1_occupied:
            board[s1] = [Bug(Color.WHITE, Piece.ANT)]
        if s2_occupied:
            board[s2] = [Bug(Color.BLACK, Piece.ANT)]
        
        assert is_gate_blocked(board, src, dst) == expected_blocked

@given(bug_strategy, bug_strategy)
def test_gate_blocking_with_different_pieces(bug1, bug2):
    """Property: Gate blocking doesn't depend on piece types, only presence."""
    src = (0, 0)
    dst = (1, 0)
    s1, s2 = shoulder_hexes(src, dst)
    
    board: Board = {
        s1: [bug1],
        s2: [bug2]
    }
    
    # Should be blocked regardless of piece types
    assert is_gate_blocked(board, src, dst)

def test_gate_blocking_with_stacks():
    """Test that gate blocking considers top-level pieces in stacks."""
    src = (0, 0)
    dst = (1, 0)
    s1, s2 = shoulder_hexes(src, dst)
    
    # Stack on one shoulder, single piece on other
    board: Board = {
        s1: [Bug(Color.WHITE, Piece.ANT), Bug(Color.BLACK, Piece.BEETLE)],
        s2: [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    # Should be blocked (both shoulders have pieces at top)
    assert is_gate_blocked(board, src, dst)

def test_gate_blocking_all_directions():
    """Test gate blocking for all 6 directions from a hex."""
    src = (0, 0)
    
    for dst in neighbors(src):
        s1, s2 = shoulder_hexes(src, dst)
        
        # Test with both shoulders occupied
        board: Board = {
            s1: [Bug(Color.WHITE, Piece.ANT)],
            s2: [Bug(Color.BLACK, Piece.ANT)]
        }
        assert is_gate_blocked(board, src, dst)
        
        # Test with one shoulder occupied
        board = {s1: [Bug(Color.WHITE, Piece.ANT)]}
        assert not is_gate_blocked(board, src, dst)

def test_beetle_climb_ignores_gate():
    """Verify that beetle climbing logic would bypass gate (design test)."""
    # This test documents the expected behavior:
    # Beetle CLIMB moves should not check is_gate_blocked
    # This will be implemented in the move generator
    
    src = (0, 0)
    dst = (1, 0)
    s1, s2 = shoulder_hexes(src, dst)
    
    board: Board = {
        src: [Bug(Color.WHITE, Piece.BEETLE)],
        dst: [Bug(Color.BLACK, Piece.ANT)],  # Destination occupied
        s1: [Bug(Color.WHITE, Piece.SPIDER)],
        s2: [Bug(Color.BLACK, Piece.QUEEN)]
    }
    
    # Gate is blocked for ground slides
    assert is_gate_blocked(board, src, dst)
    
    # But beetle can climb onto dst (this logic will be in movegen)
    # Just verify destination is occupied (beetle can climb there)
    assert is_occupied(board, dst)

@given(hex_strategy)
def test_gate_symmetry(src):
    """Property: Gate blocking is symmetric (src->dst same as dst->src)."""
    for dst in neighbors(src):
        s1, s2 = shoulder_hexes(src, dst)
        
        # Create board with both shoulders occupied
        board: Board = {
            s1: [Bug(Color.WHITE, Piece.ANT)],
            s2: [Bug(Color.BLACK, Piece.ANT)]
        }
        
        # Should be blocked in both directions
        assert is_gate_blocked(board, src, dst) == is_gate_blocked(board, dst, src)

def test_freedom_to_move_examples():
    """Test specific freedom-to-move scenarios from rules."""
    # Scenario 1: Piece squeezed between two others
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],  # Piece to move
        (-1, 0): [Bug(Color.BLACK, Piece.ANT)],   # Left neighbor
        (1, 0): [Bug(Color.WHITE, Piece.SPIDER)]  # Right neighbor
    }
    
    # Queen at (0,0) CAN slide to (0,1) and (0,-1) because only one shoulder occupied each time
    assert not is_gate_blocked(board, (0, 0), (0, 1))  # Shoulders: (1,0) occupied, (-1,1) empty
    assert not is_gate_blocked(board, (0, 0), (0, -1))  # Shoulders: (-1,0) occupied, (1,-1) empty
    
    # Can also slide to (-1,1) or (1,-1) as only one shoulder occupied
    assert not is_gate_blocked(board, (0, 0), (-1, 1))
    assert not is_gate_blocked(board, (0, 0), (1, -1))
    
    # Test a scenario where BOTH shoulders are occupied (blocked)
    blocked_board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],     # One shoulder for (0,0)->(0,1)
        (-1, 1): [Bug(Color.WHITE, Piece.SPIDER)]   # Other shoulder for (0,0)->(0,1)
    }
    # Now both shoulders of edge (0,0)->(0,1) are occupied, so move is blocked
    assert is_gate_blocked(blocked_board, (0, 0), (0, 1))