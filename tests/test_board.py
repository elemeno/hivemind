"""Tests for board utilities and axial hex math."""
import pytest
from hive.types import Board, Bug, Color, Piece, Hex
from hive.rules.board import (
    neighbors, distance, top_bug, stack_height, is_occupied,
    get_occupied_hexes, get_frontier, get_placement_hexes,
    shoulder_hexes, is_gate_blocked, rotate_hex, reflect_hex,
    transform_hex, direction_index
)

def test_neighbors():
    """Test hex neighbor calculation."""
    hex = (0, 0)
    expected = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    assert set(neighbors(hex)) == set(expected)
    
    hex = (2, -1)
    neighbors_list = neighbors(hex)
    assert len(neighbors_list) == 6
    # Each neighbor should be distance 1 away
    for n in neighbors_list:
        assert distance(hex, n) == 1

def test_direction_index():
    """Test direction index calculation."""
    src = (0, 0)
    # Test all 6 directions
    assert direction_index(src, (1, 0)) == 0   # E
    assert direction_index(src, (0, 1)) == 1   # NE
    assert direction_index(src, (-1, 1)) == 2  # NW
    assert direction_index(src, (-1, 0)) == 3  # W
    assert direction_index(src, (0, -1)) == 4  # SW
    assert direction_index(src, (1, -1)) == 5  # SE
    assert direction_index(src, (2, 0)) is None  # Not a neighbor

def test_distance():
    """Test hex distance calculation."""
    assert distance((0, 0), (0, 0)) == 0
    assert distance((0, 0), (1, 0)) == 1
    assert distance((0, 0), (2, -1)) == 2
    assert distance((0, 0), (2, -2)) == 2
    assert distance((0, 0), (3, -3)) == 3

def test_top_bug_and_stack():
    """Test top bug and stack height functions."""
    board: Board = {}
    assert top_bug(board, (0, 0)) is None
    assert stack_height(board, (0, 0)) == 0
    assert not is_occupied(board, (0, 0))
    
    # Add a bug
    bug1 = Bug(Color.WHITE, Piece.QUEEN)
    board[(0, 0)] = [bug1]
    assert top_bug(board, (0, 0)) == bug1
    assert stack_height(board, (0, 0)) == 1
    assert is_occupied(board, (0, 0))
    
    # Stack another bug
    bug2 = Bug(Color.BLACK, Piece.BEETLE)
    board[(0, 0)].append(bug2)
    assert top_bug(board, (0, 0)) == bug2
    assert stack_height(board, (0, 0)) == 2

def test_get_occupied_and_frontier():
    """Test occupied hexes and frontier calculation."""
    board: Board = {}
    assert get_occupied_hexes(board) == set()
    assert get_frontier(board) == set()
    
    # Add first bug
    board[(0, 0)] = [Bug(Color.WHITE, Piece.QUEEN)]
    assert get_occupied_hexes(board) == {(0, 0)}
    assert get_frontier(board) == set(neighbors((0, 0)))
    
    # Add adjacent bug
    board[(1, 0)] = [Bug(Color.BLACK, Piece.ANT)]
    assert get_occupied_hexes(board) == {(0, 0), (1, 0)}
    
    frontier = get_frontier(board)
    # Should include neighbors of both occupied hexes, excluding occupied
    expected_frontier = set(neighbors((0, 0))) | set(neighbors((1, 0)))
    expected_frontier -= {(0, 0), (1, 0)}
    assert frontier == expected_frontier

def test_get_placement_hexes():
    """Test valid placement hex calculation."""
    board: Board = {}
    
    # First move can go at origin
    assert get_placement_hexes(board, Color.WHITE) == {(0, 0)}
    
    # Add first piece
    board[(0, 0)] = [Bug(Color.WHITE, Piece.QUEEN)]
    
    # Second move (any color) must be adjacent
    assert get_placement_hexes(board, Color.BLACK) == set(neighbors((0, 0)))
    assert get_placement_hexes(board, Color.WHITE) == set(neighbors((0, 0)))
    
    # Add second piece (black)
    board[(1, 0)] = [Bug(Color.BLACK, Piece.ANT)]
    
    # White can only place adjacent to white, not touching black
    white_placements = get_placement_hexes(board, Color.WHITE)
    # Should include hexes adjacent to (0,0) but not adjacent to (1,0)
    for hex in white_placements:
        white_neighbors = False
        black_neighbors = False
        for n in neighbors(hex):
            if n == (0, 0):
                white_neighbors = True
            elif n == (1, 0):
                black_neighbors = True
        assert white_neighbors
        assert not black_neighbors

def test_shoulder_hexes():
    """Test shoulder hex calculation."""
    # Adjacent hexes have exactly 2 shared neighbors
    shoulders = shoulder_hexes((0, 0), (1, 0))
    assert len(shoulders) == 2
    assert set(shoulders) == {(0, 1), (1, -1)}
    
    shoulders = shoulder_hexes((0, 0), (0, 1))
    assert set(shoulders) == {(-1, 1), (1, 0)}
    
    # Non-adjacent hexes should raise error
    with pytest.raises(ValueError):
        shoulder_hexes((0, 0), (2, 0))

def test_is_gate_blocked():
    """Test gate blocking for ground slides."""
    board: Board = {}
    
    # Empty board - no blocking
    assert not is_gate_blocked(board, (0, 0), (1, 0))
    
    # Add one shoulder piece - not blocked
    board[(0, 1)] = [Bug(Color.WHITE, Piece.ANT)]
    assert not is_gate_blocked(board, (0, 0), (1, 0))
    
    # Add second shoulder piece - now blocked
    board[(1, -1)] = [Bug(Color.BLACK, Piece.ANT)]
    assert is_gate_blocked(board, (0, 0), (1, 0))
    
    # Non-neighbors should be blocked
    assert is_gate_blocked(board, (0, 0), (2, 0))

def test_rotate_hex():
    """Test hex rotation."""
    hex = (1, 0)
    # Rotating 60 degrees counterclockwise 6 times should return to start
    rotated = hex
    for i in range(6):
        rotated = rotate_hex(rotated, 1)
        if i < 5:
            assert rotated != hex
    assert rotated == hex
    
    # Test specific rotations
    assert rotate_hex((1, 0), 1) == (0, 1)
    assert rotate_hex((1, 0), 2) == (-1, 1)
    assert rotate_hex((1, 0), 3) == (-1, 0)

def test_reflect_hex():
    """Test hex reflection."""
    # Reflect across q axis
    assert reflect_hex((1, 1), 0) == (1, -2)
    assert reflect_hex((0, 1), 0) == (0, -1)
    
    # Reflecting twice should return to original
    hex = (2, 3)
    assert reflect_hex(reflect_hex(hex, 0), 0) == hex

def test_transform_hex():
    """Test combined rotation and reflection."""
    hex = (1, 0)
    
    # No transformation
    assert transform_hex(hex, 0, False) == hex
    
    # Just rotation
    assert transform_hex(hex, 1, False) == rotate_hex(hex, 1)
    
    # Just reflection
    assert transform_hex(hex, 0, True) == reflect_hex(hex, 0)
    
    # Both
    rotated = rotate_hex(hex, 2)
    reflected = reflect_hex(rotated, 0)
    assert transform_hex(hex, 2, True) == reflected