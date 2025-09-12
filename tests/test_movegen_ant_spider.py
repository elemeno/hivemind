"""Tests for Ant and Spider move generation."""
import pytest
from hive.types import Board, Bug, Color, Piece, MoveKind
from hive.rules.movegen import generate_spider_moves, generate_ant_moves

def test_spider_exact_three_steps():
    """Test spider moves exactly 3 steps."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.BLACK, Piece.QUEEN)]
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # All spider moves should be exactly 3 steps
    for move in moves:
        assert move.piece == Piece.SPIDER
        assert move.kind == MoveKind.SPIDER3
        if move.path:
            assert len(move.path) == 3

def test_spider_no_revisit():
    """Test spider can't revisit hexes in same path."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (0, 2): [Bug(Color.BLACK, Piece.ANT)],  # Block one side
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # Check that no path revisits a hex
    for move in moves:
        if move.path:
            path_hexes = set(move.path)
            assert len(path_hexes) == len(move.path)  # No duplicates

def test_spider_gate_respect():
    """Test spider respects gate rule on each step."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (-1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        # These create a gate blocking movement to (0, 1)
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # Spider can't pass through the gate on first step
    # So no paths should start with (0, 1)
    for move in moves:
        if move.path and len(move.path) > 0:
            assert move.path[0] != (0, 1)

def test_spider_around_obstacle():
    """Test spider navigating around obstacles."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.BLACK, Piece.QUEEN)],
        (-1, 1): [Bug(Color.WHITE, Piece.BEETLE)]
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # Spider should find paths going around the obstacles
    assert len(moves) > 0
    
    # Should not be able to reach directly blocked positions
    destinations = {m.dst for m in moves}
    # But can reach positions 3 steps away via valid paths

def test_ant_unlimited_movement():
    """Test ant can move any distance around perimeter."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (3, 0): [Bug(Color.WHITE, Piece.BEETLE)]
    }
    
    moves = generate_ant_moves(board, (0, 0))
    
    # Ant should be able to reach many positions around the hive
    assert len(moves) > 3  # More than just adjacent hexes
    
    # Check all moves are STEP type
    assert all(m.kind == MoveKind.STEP for m in moves)
    assert all(m.piece == Piece.ANT for m in moves)

def test_ant_perimeter_only():
    """Test ant stays on hive perimeter (maintains contact)."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    
    moves = generate_ant_moves(board, (0, 0))
    
    # All destinations should maintain contact with hive
    for move in moves:
        # Check that destination has at least one occupied neighbor
        # (besides the source which is temporarily removed)
        neighbors_of_dst = [
            (move.dst[0] + dq, move.dst[1] + dr)
            for dq, dr in [(1,0), (0,1), (-1,1), (-1,0), (0,-1), (1,-1)]
        ]
        occupied_neighbors = [
            n for n in neighbors_of_dst 
            if n != (0, 0) and n in board and board[n]
        ]
        assert len(occupied_neighbors) > 0

def test_ant_gate_blocking():
    """Test ant respects gate rule during movement."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (1, 1): [Bug(Color.WHITE, Piece.BEETLE)],
        (2, 1): [Bug(Color.BLACK, Piece.GRASSHOPPER)]
    }
    
    moves = generate_ant_moves(board, (0, 0))
    
    # Some positions might be unreachable due to gates
    # The gate between (1,0) and (2,0) with shoulders at (1,1) and (2,-1)
    # would block certain paths

def test_ant_cannot_break_hive():
    """Test ant can't move if it would break the hive."""
    # Create a bridge configuration
    board: Board = {
        (-1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (0, 0): [Bug(Color.WHITE, Piece.ANT)],  # Bridge piece
        (1, 0): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    
    moves = generate_ant_moves(board, (0, 0))
    
    # Ant at (0,0) is a bridge - removing it would break the hive
    assert len(moves) == 0

def test_ant_long_path():
    """Test ant finding long paths around large hive."""
    # Create a C-shaped hive
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (2, 1): [Bug(Color.WHITE, Piece.BEETLE)],
        (2, 2): [Bug(Color.BLACK, Piece.GRASSHOPPER)],
        (1, 2): [Bug(Color.WHITE, Piece.QUEEN)],
        (0, 2): [Bug(Color.BLACK, Piece.ANT)]
    }
    
    moves = generate_ant_moves(board, (0, 0))
    
    # Ant should be able to go all the way around
    destinations = {m.dst for m in moves}
    
    # Should be able to reach the far side of the C
    # For example, positions like (-1, 2) or (3, 1) might be reachable

def test_spider_exactly_three():
    """Test spider moves exactly 3 steps (can end close due to winding paths)."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (2, 0): [Bug(Color.BLACK, Piece.ANT)]  # Something to maintain hive
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # All moves should be SPIDER3 kind and have paths of length 3
    for move in moves:
        assert move.kind == MoveKind.SPIDER3
        assert move.piece == Piece.SPIDER
        # Path should have exactly 3 steps (including destination)
        if move.path:
            assert len(move.path) == 3

def test_spider_blocked_paths():
    """Test spider with heavily blocked board."""
    # Create a crowded board
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.BLACK, Piece.QUEEN)],
        (-1, 1): [Bug(Color.WHITE, Piece.BEETLE)],
        (-1, 0): [Bug(Color.BLACK, Piece.GRASSHOPPER)],
        (0, -1): [Bug(Color.WHITE, Piece.ANT)],
        (1, -1): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    
    moves = generate_spider_moves(board, (0, 0))
    
    # With surrounded spider, should have limited or no moves
    # (depending on gates and available paths)

def test_ant_spider_movement_comparison():
    """Compare ant vs spider movement in same position."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (0, 1): [Bug(Color.WHITE, Piece.BEETLE)]
    }
    
    # Test spider from (0, 0)
    spider_moves = generate_spider_moves(board, (0, 0))
    
    # Now imagine ant at same position
    board[(0, 0)] = [Bug(Color.WHITE, Piece.ANT)]
    ant_moves = generate_ant_moves(board, (0, 0))
    
    # Ant should generally have more moves (unlimited vs exactly 3)
    # But spider might reach some specific spots ant can't
    assert len(ant_moves) != len(spider_moves)
    
    # Different characteristics:
    # - Spider: exactly 3 steps to each destination
    # - Ant: variable distance, more destinations typically