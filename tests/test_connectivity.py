"""Tests for connectivity and One Hive rule."""
import pytest
from hive.types import Board, Bug, Color, Piece
from hive.rules.connectivity import (
    is_connected, would_break_hive, check_placement_connects,
    find_articulation_points, can_slide_maintain_hive,
    find_connected_component, count_components
)

def test_is_connected_empty():
    """Test connectivity of empty board."""
    board: Board = {}
    assert is_connected(board)

def test_is_connected_single():
    """Test connectivity of single piece."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)]
    }
    assert is_connected(board)

def test_is_connected_adjacent():
    """Test connectivity of adjacent pieces."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    assert is_connected(board)

def test_is_connected_line():
    """Test connectivity of pieces in a line."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (3, 0): [Bug(Color.BLACK, Piece.BEETLE)]
    }
    assert is_connected(board)

def test_is_not_connected():
    """Test detection of disconnected hive."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        # Gap here
        (3, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (4, 0): [Bug(Color.BLACK, Piece.BEETLE)]
    }
    assert not is_connected(board)

def test_would_break_hive_bridge():
    """Test detection of bridge pieces that would break hive."""
    # Create a bridge configuration
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],  # Bridge piece
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    # Removing the bridge piece would break the hive
    assert would_break_hive(board, (1, 0))
    
    # Removing end pieces wouldn't break the hive
    assert not would_break_hive(board, (0, 0))
    assert not would_break_hive(board, (2, 0))

def test_would_break_hive_with_stack():
    """Test that pieces with bugs underneath don't break hive."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT), Bug(Color.WHITE, Piece.BEETLE)],  # Stack
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    # Even though (1,0) is a bridge, removing the top bug won't break hive
    # because there's still a bug underneath
    assert not would_break_hive(board, (1, 0))

def test_check_placement_connects():
    """Test placement connectivity check."""
    board: Board = {}
    
    # First placement always connects
    assert check_placement_connects(board, (0, 0))
    
    # Add first piece
    board[(0, 0)] = [Bug(Color.WHITE, Piece.QUEEN)]
    
    # Adjacent placements connect
    assert check_placement_connects(board, (1, 0))
    assert check_placement_connects(board, (0, 1))
    assert check_placement_connects(board, (-1, 0))
    
    # Non-adjacent placements don't connect
    assert not check_placement_connects(board, (2, 0))
    assert not check_placement_connects(board, (2, -2))

def test_find_articulation_points():
    """Test finding articulation points (bridge pieces)."""
    # Linear hive - middle pieces are articulation points
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (3, 0): [Bug(Color.BLACK, Piece.BEETLE)]
    }
    
    points = find_articulation_points(board)
    # The two middle pieces are articulation points
    assert (1, 0) in points
    assert (2, 0) in points
    # End pieces are not
    assert (0, 0) not in points
    assert (3, 0) not in points

def test_find_articulation_points_ring():
    """Test that a ring has no articulation points."""
    # Create a hexagonal ring
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (1, 1): [Bug(Color.WHITE, Piece.SPIDER)],
        (0, 2): [Bug(Color.BLACK, Piece.BEETLE)],
        (-1, 2): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (-1, 1): [Bug(Color.BLACK, Piece.ANT)]
    }
    
    # In a ring, no single piece removal breaks connectivity
    points = find_articulation_points(board)
    assert len(points) == 0

def test_can_slide_maintain_hive():
    """Test slide hive maintenance check."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    # End piece can slide to positions that maintain hive contact
    assert can_slide_maintain_hive(board, (0, 0), (0, 1))      # Adjacent to Ant at (1,0)
    assert can_slide_maintain_hive(board, (2, 0), (2, -1))     # Adjacent to Ant at (1,0)
    # But cannot slide to positions not adjacent to hive
    assert not can_slide_maintain_hive(board, (2, 0), (2, 1))  # Not adjacent to any piece
    
    # Bridge piece cannot move (would break hive)
    assert not can_slide_maintain_hive(board, (1, 0), (1, 1))
    
    # Can't slide to position not adjacent to hive
    assert not can_slide_maintain_hive(board, (0, 0), (-2, 0))

def test_find_connected_component():
    """Test finding connected components."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    component = find_connected_component(board, (0, 0))
    assert component == {(0, 0), (1, 0), (0, 1)}
    
    # Empty hex returns empty set
    assert find_connected_component(board, (5, 5)) == set()

def test_count_components():
    """Test counting connected components."""
    # Single connected hive
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    assert count_components(board) == 1
    
    # Two separate groups
    board[(5, 5)] = [Bug(Color.BLACK, Piece.BEETLE)]
    board[(6, 5)] = [Bug(Color.WHITE, Piece.GRASSHOPPER)]
    assert count_components(board) == 2
    
    # Three separate pieces
    board[(10, 10)] = [Bug(Color.BLACK, Piece.ANT)]
    assert count_components(board) == 3