"""Move generation for Hive pieces."""
from typing import List, Set, Optional
from collections import deque
from hive.types import (
    GameState, Move, MoveKind, Piece, Color, Bug, Hex, Board
)
from hive.rules.board import (
    neighbors, is_occupied, top_bug, get_placement_hexes,
    is_gate_blocked, get_occupied_hexes, stack_height, 
    apply_move_to_board, get_frontier
)
from hive.rules.connectivity import (
    would_break_hive, can_slide_maintain_hive, is_connected
)

def generate_moves(state: GameState) -> List[Move]:
    """Generate all legal moves for the current player."""
    moves = []
    
    # Check for pass (only if no other moves)
    placement_moves = generate_placement_moves(state)
    movement_moves = generate_movement_moves(state)
    
    moves = placement_moves + movement_moves
    
    # Sort for determinism
    moves.sort(key=_move_sort_key)
    
    return moves if moves else []

def _move_sort_key(move: Move) -> tuple:
    """Generate a deterministic sort key for moves."""
    # Sort by: kind, piece type, source (if any), destination
    src_key = move.src if move.src else (-999, -999)
    return (move.kind.value, move.piece.value, src_key, move.dst)

def generate_placement_moves(state: GameState) -> List[Move]:
    """Generate all legal placement moves from reserves."""
    moves = []
    color = state.to_move
    
    # Check Queen placement rule (must place by turn 4)
    must_place_queen = False
    if color == Color.WHITE:
        if not state.white_queen_placed and state.ply >= 6:  # Turn 4 for white
            must_place_queen = True
    else:
        if not state.black_queen_placed and state.ply >= 7:  # Turn 4 for black
            must_place_queen = True
    
    # Get valid placement hexes
    placement_hexes = get_placement_hexes(state.board, color)
    
    # Generate placement moves
    for piece_type in Piece:
        count = state.reserves.get(color, piece_type)
        if count > 0:
            # If must place queen, only allow queen placement
            if must_place_queen and piece_type != Piece.QUEEN:
                continue
            
            for hex in placement_hexes:
                moves.append(Move(
                    kind=MoveKind.PLACE,
                    src=None,
                    dst=hex,
                    piece=piece_type
                ))
    
    # If must place queen but can't, no placement moves allowed
    if must_place_queen and not any(m.piece == Piece.QUEEN for m in moves):
        return []
    
    return moves

def generate_movement_moves(state: GameState) -> List[Move]:
    """Generate all legal movement moves for pieces on the board."""
    moves = []
    color = state.to_move
    
    # Can't move if queen not placed yet
    if not state.queen_placed(color):
        return moves
    
    # Find all pieces that can move
    for hex, stack in state.board.items():
        if not stack:
            continue
        
        top = stack[-1]
        if top.color != color:
            continue
        
        # Check if moving this piece would break the hive
        if would_break_hive(state.board, hex):
            continue
        
        # Generate moves based on piece type
        if top.kind == Piece.QUEEN:
            moves.extend(generate_queen_moves(state.board, hex))
        elif top.kind == Piece.BEETLE:
            moves.extend(generate_beetle_moves(state.board, hex))
        elif top.kind == Piece.GRASSHOPPER:
            moves.extend(generate_grasshopper_moves(state.board, hex))
        elif top.kind == Piece.SPIDER:
            moves.extend(generate_spider_moves(state.board, hex))
        elif top.kind == Piece.ANT:
            moves.extend(generate_ant_moves(state.board, hex))
    
    return moves

def generate_queen_moves(board: Board, src: Hex) -> List[Move]:
    """Generate moves for Queen (one-step ground slide)."""
    moves = []
    
    for dst in neighbors(src):
        # Can't move to occupied hex (queen doesn't climb)
        if is_occupied(board, dst):
            continue
        
        # Check gate rule
        if is_gate_blocked(board, src, dst):
            continue
        
        # Check hive connectivity maintained
        if not can_slide_maintain_hive(board, src, dst):
            continue
        
        moves.append(Move(
            kind=MoveKind.STEP,
            src=src,
            dst=dst,
            piece=Piece.QUEEN
        ))
    
    return moves

def generate_beetle_moves(board: Board, src: Hex) -> List[Move]:
    """Generate moves for Beetle (one step, can climb)."""
    moves = []
    
    for dst in neighbors(src):
        # Beetle can move to any adjacent hex
        
        # Check if climbing onto another piece
        if is_occupied(board, dst):
            # Climbing move - no gate check needed
            # Check hive connectivity (removing beetle from src)
            if not would_break_hive(board, src):
                moves.append(Move(
                    kind=MoveKind.CLIMB,
                    src=src,
                    dst=dst,
                    piece=Piece.BEETLE
                ))
        else:
            # Ground move - check gate if at ground level
            if stack_height(board, src) == 1:
                # At ground level, check gate
                if is_gate_blocked(board, src, dst):
                    continue
            
            # Check hive connectivity
            if not can_slide_maintain_hive(board, src, dst):
                continue
            
            moves.append(Move(
                kind=MoveKind.STEP,
                src=src,
                dst=dst,
                piece=Piece.BEETLE
            ))
    
    return moves

def generate_grasshopper_moves(board: Board, src: Hex) -> List[Move]:
    """Generate moves for Grasshopper (line jump over pieces)."""
    moves = []
    
    # Try jumping in each of 6 directions
    for direction in range(6):
        dst = try_grasshopper_jump(board, src, direction)
        if dst and not would_break_hive(board, src):
            moves.append(Move(
                kind=MoveKind.JUMP,
                src=src,
                dst=dst,
                piece=Piece.GRASSHOPPER
            ))
    
    return moves

def try_grasshopper_jump(board: Board, src: Hex, direction: int) -> Optional[Hex]:
    """Try to jump in a direction. Returns landing hex or None."""
    dq, dr = DIRECTIONS[direction]
    current = src
    pieces_jumped = 0
    
    # Jump over contiguous occupied hexes
    while True:
        next_hex = (current[0] + dq, current[1] + dr)
        
        if is_occupied(board, next_hex):
            pieces_jumped += 1
            current = next_hex
        else:
            # Found empty hex
            if pieces_jumped > 0:
                # Valid jump - must jump over at least one piece
                return next_hex
            else:
                # No pieces to jump over
                return None

def generate_spider_moves(board: Board, src: Hex) -> List[Move]:
    """Generate moves for Spider (exactly 3 ground slides)."""
    moves = []
    
    # DFS for paths of exactly 3 steps
    def dfs(current: Hex, path: List[Hex], visited: Set[Hex]) -> None:
        if len(path) == 3:
            # Reached exactly 3 steps
            if current != src:  # Don't return to start
                moves.append(Move(
                    kind=MoveKind.SPIDER3,
                    src=src,
                    dst=current,
                    piece=Piece.SPIDER,
                    path=tuple(path)
                ))
            return
        
        # Try each neighbor for next step
        for next_hex in neighbors(current):
            # Can't move to occupied hex
            if is_occupied(board, next_hex):
                continue
            
            # Can't revisit hex in same path
            if next_hex in visited or next_hex == src:
                continue
            
            # Check gate rule for this step
            if current != src:  # Not checking gate from original position
                if is_gate_blocked(board, current, next_hex):
                    continue
            else:
                # First step from src - check both gate and hive
                if is_gate_blocked(board, current, next_hex):
                    continue
                # Temporarily check if we maintain hive contact
                temp_board = apply_move_to_board(board, src, next_hex, top_bug(board, src))
                if not is_connected(temp_board):
                    continue
            
            # Recurse
            visited.add(next_hex)
            dfs(next_hex, path + [next_hex], visited)
            visited.remove(next_hex)
    
    # Start DFS from source if we can move
    if not would_break_hive(board, src):
        dfs(src, [], set())
    
    return moves

def generate_ant_moves(board: Board, src: Hex) -> List[Move]:
    """Generate moves for Ant (unlimited ground slides around perimeter)."""
    moves = []
    
    # Can't move if it would break hive
    if would_break_hive(board, src):
        return moves
    
    # BFS around hive perimeter
    visited = {src}
    queue = deque([src])
    
    # Temporarily remove ant to find valid destinations
    temp_board = {h: s[:] for h, s in board.items()}
    if len(temp_board[src]) == 1:
        del temp_board[src]
    else:
        temp_board[src].pop()
    
    while queue:
        current = queue.popleft()
        
        for next_hex in neighbors(current):
            if next_hex in visited:
                continue
            
            # Can only move to empty spaces
            if is_occupied(temp_board, next_hex):
                continue
            
            # Must maintain contact with hive
            has_contact = False
            for n in neighbors(next_hex):
                if n != src and is_occupied(temp_board, n):
                    has_contact = True
                    break
            
            if not has_contact:
                continue
            
            # Check gate rule
            if current != src and is_gate_blocked(temp_board, current, next_hex):
                continue
            
            # Valid destination
            visited.add(next_hex)
            queue.append(next_hex)
            
            if next_hex != src:  # Don't return to start
                moves.append(Move(
                    kind=MoveKind.STEP,
                    src=src,
                    dst=next_hex,
                    piece=Piece.ANT
                ))
    
    return moves

# Direction vectors for movement
DIRECTIONS = [
    (1, 0),   # E
    (0, 1),   # NE
    (-1, 1),  # NW
    (-1, 0),  # W
    (0, -1),  # SW
    (1, -1),  # SE
]