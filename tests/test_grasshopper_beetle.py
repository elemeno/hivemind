"""Tests for Grasshopper and Beetle specific movement rules."""
import pytest
from hive.types import Board, Bug, Color, Piece, MoveKind
from hive.rules.movegen import generate_grasshopper_moves, generate_beetle_moves
from hive.rules.board import is_gate_blocked

def test_grasshopper_straight_line_only():
    """Test grasshopper only jumps in straight lines."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        # Create pieces in all 6 directions
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],    # E
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)],  # NE
        (-1, 1): [Bug(Color.WHITE, Piece.BEETLE)], # NW
        (-1, 0): [Bug(Color.BLACK, Piece.QUEEN)],  # W
        (0, -1): [Bug(Color.WHITE, Piece.ANT)],    # SW
        (1, -1): [Bug(Color.BLACK, Piece.SPIDER)]  # SE
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should have exactly 6 jumps (one in each direction)
    assert len(moves) == 6
    
    # All destinations should be exactly 2 away in straight line
    expected_dests = {(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)}
    actual_dests = {m.dst for m in moves}
    assert actual_dests == expected_dests

def test_grasshopper_long_jump():
    """Test grasshopper jumping over multiple pieces."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (3, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        (4, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        # (5, 0) is empty landing spot
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should jump over all 4 pieces to land at (5, 0)
    assert any(m.dst == (5, 0) for m in moves)
    assert all(m.kind == MoveKind.JUMP for m in moves)

def test_grasshopper_must_jump():
    """Test grasshopper must jump over at least one piece."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (3, 0): [Bug(Color.BLACK, Piece.ANT)]  # Too far - not adjacent
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # No valid jumps (no adjacent pieces)
    assert len(moves) == 0

def test_grasshopper_no_gate_check():
    """Test grasshopper ignores gate rule when jumping."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],  # Jump target
        # Create gate that would block ground movement
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)],
        (1, -1): [Bug(Color.WHITE, Piece.BEETLE)]
    }
    
    # Gate blocks ground slide from (0,0) to (1,0)
    assert is_gate_blocked(board, (0, 0), (1, 0))
    
    # But grasshopper can still jump
    moves = generate_grasshopper_moves(board, (0, 0))
    assert any(m.dst == (2, 0) for m in moves)

def test_beetle_climb_bypasses_gate():
    """Test beetle climbing ignores gate rule."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],  # Climb target
        # Create gate
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)],
        (1, -1): [Bug(Color.WHITE, Piece.QUEEN)]
    }
    
    # Gate blocks ground slide
    assert is_gate_blocked(board, (0, 0), (1, 0))
    
    # But beetle can climb
    moves = generate_beetle_moves(board, (0, 0))
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    assert any(m.dst == (1, 0) for m in climb_moves)

def test_beetle_on_stack_movement():
    """Test beetle movement from top of a stack."""
    board: Board = {
        (0, 0): [Bug(Color.BLACK, Piece.QUEEN), Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    
    # From top of stack, beetle has more freedom
    # Can move to all 6 adjacent hexes
    assert len(moves) == 6
    
    # Can climb onto adjacent pieces or move to empty
    destinations = {m.dst for m in moves}
    assert (1, 0) in destinations  # Can climb onto ant
    assert (0, 1) in destinations  # Can climb onto spider
    assert (-1, 0) in destinations  # Can move to empty

def test_beetle_stacking_unlimited():
    """Test beetle can create tall stacks."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [
            Bug(Color.BLACK, Piece.ANT),
            Bug(Color.WHITE, Piece.BEETLE),
            Bug(Color.BLACK, Piece.BEETLE)  # Already a stack of 3
        ]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    
    # Beetle can still climb onto the tall stack
    assert any(m.dst == (1, 0) for m in climb_moves)

def test_beetle_descent():
    """Test beetle moving down from a stack."""
    board: Board = {
        (0, 0): [Bug(Color.BLACK, Piece.QUEEN), Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    
    # Can move to empty ground hexes (descending)
    ground_moves = [m for m in moves if m.kind == MoveKind.STEP]
    assert len(ground_moves) > 0
    
    # Can also climb onto adjacent pieces
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    assert len(climb_moves) > 0

def test_grasshopper_radial_jumps():
    """Test grasshopper can jump in all 6 directions."""
    # Place grasshopper in center with ring of pieces
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        # Ring of pieces
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)],
        (-1, 1): [Bug(Color.BLACK, Piece.BEETLE)],
        (-1, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (0, -1): [Bug(Color.BLACK, Piece.ANT)],
        (1, -1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should be able to jump in all 6 directions
    assert len(moves) == 6
    
    # Each jump should land 2 hexes away
    for move in moves:
        # Simple distance check (not perfect hex distance)
        assert abs(move.dst[0]) == 2 or abs(move.dst[1]) == 2

def test_beetle_maintains_hive():
    """Test beetle respects hive connectivity."""
    # Create bridge scenario
    board: Board = {
        (-1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (0, 0): [Bug(Color.WHITE, Piece.BEETLE)],  # Bridge piece
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    
    # Beetle at bridge position - can't move without breaking hive
    # Unless it climbs onto adjacent piece
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    ground_moves = [m for m in moves if m.kind == MoveKind.STEP]
    
    assert len(climb_moves) == 2  # Can climb onto adjacent pieces
    assert len(ground_moves) == 0  # Can't move to ground (would break hive)

def test_grasshopper_maintains_hive():
    """Test grasshopper respects hive connectivity."""
    # Create bridge scenario
    board: Board = {
        (-2, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (-1, 0): [Bug(Color.WHITE, Piece.ANT)],
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],  # Bridge
        (1, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (2, 0): [Bug(Color.BLACK, Piece.BEETLE)]
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Grasshopper at bridge - can't jump without breaking hive
    assert len(moves) == 0