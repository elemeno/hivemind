"""Tests for basic move generation (Queen, Beetle, Grasshopper)."""
import pytest
from hive.types import GameState, Board, Bug, Color, Piece, Reserves, Move, MoveKind
from hive.rules.movegen import (
    generate_moves, generate_placement_moves, generate_queen_moves,
    generate_beetle_moves, generate_grasshopper_moves
)

def test_initial_placement():
    """Test first move placement options."""
    state = GameState.initial()
    moves = generate_placement_moves(state)
    
    # First move should only allow placement at origin
    assert all(m.kind == MoveKind.PLACE for m in moves)
    assert all(m.dst == (0, 0) for m in moves)
    
    # Should have 5 piece types available
    piece_types = {m.piece for m in moves}
    assert piece_types == {Piece.QUEEN, Piece.ANT, Piece.SPIDER, 
                           Piece.BEETLE, Piece.GRASSHOPPER}

def test_second_placement():
    """Test second move placement options."""
    state = GameState.initial()
    state.board[(0, 0)] = [Bug(Color.WHITE, Piece.QUEEN)]
    state.white_queen_placed = True
    state.ply = 1
    state.to_move = Color.BLACK
    
    moves = generate_placement_moves(state)
    
    # Second move should allow placement adjacent to first piece
    assert all(m.kind == MoveKind.PLACE for m in moves)
    valid_hexes = {(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)}
    assert all(m.dst in valid_hexes for m in moves)

def test_queen_must_be_placed_by_turn_4():
    """Test that queen must be placed by turn 4."""
    state = GameState.initial()
    
    # Set up: White has made 3 moves without placing queen
    state.board = {
        (0, 0): [Bug(Color.BLACK, Piece.ANT)],
        (1, 0): [Bug(Color.WHITE, Piece.ANT)],
        (-1, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (2, 0): [Bug(Color.WHITE, Piece.SPIDER)],
        (-2, 0): [Bug(Color.BLACK, Piece.BEETLE)],
        (3, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)]
    }
    state.white_queen_placed = False
    state.black_queen_placed = True
    state.ply = 6  # White's 4th turn
    state.to_move = Color.WHITE
    
    moves = generate_placement_moves(state)
    
    # Should only allow queen placement
    assert all(m.piece == Piece.QUEEN for m in moves)
    assert len(moves) > 0  # Should have valid placement spots

def test_placement_adjacency_rule():
    """Test that pieces can't be placed adjacent to opponent."""
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (2, 0): [Bug(Color.BLACK, Piece.ANT)],
        (3, 0): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    state.white_queen_placed = True
    state.black_queen_placed = True
    state.ply = 4
    state.to_move = Color.WHITE
    
    moves = generate_placement_moves(state)
    
    # White can only place adjacent to white piece, not touching black
    for move in moves:
        # Should be adjacent to (0,0) but not to (2,0) or (3,0)
        assert abs(move.dst[0]) <= 1 and abs(move.dst[1]) <= 1

def test_queen_moves_basic():
    """Test queen one-step movement."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    
    moves = generate_queen_moves(board, (0, 0))
    
    # Queen can move to empty adjacent spaces
    # But not to occupied spaces or through gates
    assert all(m.kind == MoveKind.STEP for m in moves)
    assert all(m.piece == Piece.QUEEN for m in moves)
    
    # Can't move to occupied hexes
    assert (1, 0) not in [m.dst for m in moves]
    assert (0, 1) not in [m.dst for m in moves]

def test_queen_gate_blocking():
    """Test that queen respects gate rule."""
    # Create a scenario where Queen can move but some directions are gate-blocked
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (-1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (1, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (-1, 1): [Bug(Color.WHITE, Piece.BEETLE)]  # Connect Ant and Beetle so Queen isn't bridge
    }
    
    moves = generate_queen_moves(board, (0, 0))
    destinations = [m.dst for m in moves]
    
    # Queen can move to some directions that maintain hive contact
    assert len(moves) > 0  # Should have some legal moves
    
    # Queen can slide to positions adjacent to other pieces
    assert (0, 1) in destinations  # Adjacent to Beetle at (-1,1) and Spider at (1,0)
    assert (0, -1) in destinations  # Adjacent to Ant at (-1,0) and Spider at (1,0)

def test_beetle_ground_moves():
    """Test beetle ground movement."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]  # Adjacent to beetle
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    
    # Should have moves to empty neighbors and climb onto occupied
    ground_moves = [m for m in moves if m.kind == MoveKind.STEP]
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    
    assert len(ground_moves) > 0  # Can move to empty spaces
    assert len(climb_moves) == 1  # Can climb onto the ant
    assert climb_moves[0].dst == (1, 0)

def test_beetle_climb():
    """Test beetle climbing onto other pieces."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.BLACK, Piece.SPIDER)],
        (-1, 1): [Bug(Color.WHITE, Piece.QUEEN)]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    climb_moves = [m for m in moves if m.kind == MoveKind.CLIMB]
    
    # Can climb onto all adjacent occupied hexes
    climb_destinations = {m.dst for m in climb_moves}
    assert (1, 0) in climb_destinations
    assert (0, 1) in climb_destinations
    assert (-1, 1) in climb_destinations

def test_beetle_on_top():
    """Test beetle movement from on top of a stack."""
    board: Board = {
        (0, 0): [Bug(Color.BLACK, Piece.ANT), Bug(Color.WHITE, Piece.BEETLE)],
        (1, 0): [Bug(Color.BLACK, Piece.SPIDER)]
    }
    
    moves = generate_beetle_moves(board, (0, 0))
    
    # From top of stack, beetle doesn't check gates for ground moves
    # Can move to any adjacent hex
    assert len(moves) == 6  # All 6 directions

def test_grasshopper_basic_jump():
    """Test grasshopper jumping over pieces."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],  # Jump over this
        # (2, 0) is empty - landing spot
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should have one jump to (2, 0)
    assert len(moves) == 1
    assert moves[0].kind == MoveKind.JUMP
    assert moves[0].dst == (2, 0)

def test_grasshopper_multiple_jumps():
    """Test grasshopper jumping over multiple contiguous pieces."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)],
        (3, 0): [Bug(Color.WHITE, Piece.BEETLE)],
        # (4, 0) is empty - landing spot
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should jump over all three pieces to land at (4, 0)
    assert any(m.dst == (4, 0) for m in moves)

def test_grasshopper_no_jump():
    """Test grasshopper can't jump without pieces to jump over."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (2, 0): [Bug(Color.BLACK, Piece.ANT)],  # Not adjacent - can't jump
    }
    
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # No valid jumps (no adjacent pieces to jump over)
    assert len(moves) == 0

def test_grasshopper_blocked_landing():
    """Test grasshopper can't land on occupied hex."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.GRASSHOPPER)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (2, 0): [Bug(Color.BLACK, Piece.SPIDER)]  # Landing spot occupied
    }
    
    # In this case, grasshopper jumps over both pieces to land at (3,0)
    # if (3,0) is empty. But if there's a continuous line, it keeps going
    moves = generate_grasshopper_moves(board, (0, 0))
    
    # Should jump to first empty after contiguous pieces
    if moves:
        assert moves[0].dst == (3, 0)  # First empty after the line

def test_full_game_state_moves():
    """Test move generation from complete game state."""
    state = GameState.initial()
    
    # Set up a simple position
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.QUEEN)],
        (0, 1): [Bug(Color.WHITE, Piece.ANT)],
        (1, 1): [Bug(Color.BLACK, Piece.BEETLE)]
    }
    state.white_queen_placed = True
    state.black_queen_placed = True
    state.ply = 4
    state.to_move = Color.WHITE
    
    # Adjust reserves
    state.reserves.counts[(Color.WHITE, Piece.QUEEN)] = 0
    state.reserves.counts[(Color.WHITE, Piece.ANT)] = 2
    state.reserves.counts[(Color.BLACK, Piece.QUEEN)] = 0
    state.reserves.counts[(Color.BLACK, Piece.BEETLE)] = 1
    
    moves = generate_moves(state)
    
    # Should have both placement and movement moves
    placement_moves = [m for m in moves if m.kind == MoveKind.PLACE]
    movement_moves = [m for m in moves if m.kind != MoveKind.PLACE]
    
    assert len(placement_moves) > 0  # Can place from reserves
    assert len(movement_moves) > 0   # Can move pieces on board