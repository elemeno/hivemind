"""Board utilities and axial hex math."""

from typing import List, Set, Optional, Tuple, Dict
from hive.types import Hex, Board, Stack, Bug, Color, Piece

# Axial directions: E, NE, NW, W, SW, SE
DIRECTIONS = [
    (1, 0),  # E
    (0, 1),  # NE
    (-1, 1),  # NW
    (-1, 0),  # W
    (0, -1),  # SW
    (1, -1),  # SE
]


def neighbors(hex: Hex) -> List[Hex]:
    """Get all 6 neighbors of a hex coordinate."""
    q, r = hex
    return [(q + dq, r + dr) for dq, dr in DIRECTIONS]


def direction_index(src: Hex, dst: Hex) -> Optional[int]:
    """Get direction index (0-5) from src to dst if they are neighbors."""
    dq, dr = dst[0] - src[0], dst[1] - src[1]
    try:
        return DIRECTIONS.index((dq, dr))
    except ValueError:
        return None


def distance(a: Hex, b: Hex) -> int:
    """Manhattan distance between two hex coordinates."""
    aq, ar = a
    bq, br = b
    return (abs(aq - bq) + abs(aq + ar - bq - br) + abs(ar - br)) // 2


def top_bug(board: Board, hex: Hex) -> Optional[Bug]:
    """Get the top bug at a hex position."""
    stack = board.get(hex)
    if stack:
        return stack[-1]
    return None


def stack_height(board: Board, hex: Hex) -> int:
    """Get the height of the stack at a hex position."""
    stack = board.get(hex)
    return len(stack) if stack else 0


def is_occupied(board: Board, hex: Hex) -> bool:
    """Check if a hex is occupied."""
    return hex in board and len(board[hex]) > 0


def get_occupied_hexes(board: Board) -> Set[Hex]:
    """Get all occupied hex positions."""
    return {hex for hex, stack in board.items() if stack}


def get_frontier(board: Board) -> Set[Hex]:
    """Get all empty hexes adjacent to at least one occupied hex."""
    frontier = set()
    for hex in get_occupied_hexes(board):
        for neighbor in neighbors(hex):
            if not is_occupied(board, neighbor):
                frontier.add(neighbor)
    return frontier


def get_placement_hexes(board: Board, color: Color) -> Set[Hex]:
    """Get valid placement hexes for a color (adjacent to same color, not to opponent)."""
    if not board:
        # First move can go anywhere
        return {(0, 0)}

    if len(get_occupied_hexes(board)) == 1:
        # Second move must be adjacent to first
        return get_frontier(board)

    valid = set()
    occupied = get_occupied_hexes(board)

    for hex in occupied:
        top = top_bug(board, hex)
        if top and top.color == color:
            # Check neighbors
            for neighbor in neighbors(hex):
                if not is_occupied(board, neighbor):
                    # Check this hex doesn't touch opponent
                    valid_placement = True
                    for n2 in neighbors(neighbor):
                        if n2 != hex and is_occupied(board, n2):
                            n2_top = top_bug(board, n2)
                            if n2_top and n2_top.color != color:
                                valid_placement = False
                                break
                    if valid_placement:
                        valid.add(neighbor)

    return valid


def shoulder_hexes(src: Hex, dst: Hex) -> Tuple[Hex, Hex]:
    """Get the two shoulder hexes that flank the edge from src to dst.

    The shoulders are the two hexes adjacent to both src and dst.
    """
    # First check if dst is actually a neighbor of src
    if dst not in neighbors(src):
        raise ValueError(f"Invalid edge from {src} to {dst}: not neighbors")
    
    src_neighbors = set(neighbors(src))
    dst_neighbors = set(neighbors(dst))
    shoulders = src_neighbors & dst_neighbors

    if len(shoulders) != 2:
        raise ValueError(f"Invalid edge from {src} to {dst}: unexpected shoulder count")

    return tuple(shoulders)


def is_gate_blocked(board: Board, src: Hex, dst: Hex) -> bool:
    """Check if ground slide from src to dst is blocked by the gate rule.

    The slide is blocked if both shoulder hexes have pieces at the top level.
    """
    try:
        s1, s2 = shoulder_hexes(src, dst)
        return is_occupied(board, s1) and is_occupied(board, s2)
    except ValueError:
        return True  # Not neighbors, so blocked


def rotate_hex(hex: Hex, steps: int = 1) -> Hex:
    """Rotate a hex coordinate around origin by 60-degree steps."""
    q, r = hex
    s = -q - r

    steps = steps % 6
    for _ in range(steps):
        q, r, s = -r, -s, -q

    return (q, r)


def reflect_hex(hex: Hex, axis: int = 0) -> Hex:
    """Reflect a hex coordinate across an axis through origin.

    axis=0: reflect across q axis
    axis=1: reflect across r axis
    axis=2: reflect across s axis
    """
    q, r = hex
    s = -q - r

    if axis == 0:  # q axis
        return (q, s)
    elif axis == 1:  # r axis
        return (s, r)
    elif axis == 2:  # s axis
        return (r, q)
    else:
        raise ValueError(f"Invalid axis: {axis}")


def transform_hex(hex: Hex, rotation: int, reflection: bool) -> Hex:
    """Apply rotation and optional reflection to a hex coordinate."""
    result = rotate_hex(hex, rotation)
    if reflection:
        result = reflect_hex(result, 0)
    return result


def apply_move_to_board(board: Board, src: Optional[Hex], dst: Hex, bug: Bug) -> Board:
    """Apply a move to create a new board state (non-mutating)."""
    new_board = {hex: stack[:] for hex, stack in board.items()}

    if src is not None:
        # Remove bug from source
        if src in new_board and new_board[src]:
            # For now, assume we're moving the top bug
            new_board[src].pop()
            if not new_board[src]:
                del new_board[src]

    # Add bug to destination
    if dst not in new_board:
        new_board[dst] = []
    new_board[dst].append(bug)

    return new_board


def find_queen(board: Board, color: Color) -> Optional[Hex]:
    """Find the position of a player's queen on the board."""
    for hex, stack in board.items():
        if stack:
            top = stack[-1]
            if top.color == color and top.kind == Piece.QUEEN:
                return hex
    return None


def is_queen_surrounded(board: Board, color: Color) -> bool:
    """Check if a player's queen is completely surrounded (win condition for opponent)."""
    queen_pos = find_queen(board, color)
    if queen_pos is None:
        return False  # Queen not placed yet
    
    # Check all 6 neighbors
    for neighbor in neighbors(queen_pos):
        if not is_occupied(board, neighbor):
            return False  # Queen has at least one empty neighbor
    
    return True  # All 6 neighbors are occupied


def check_win_condition(board: Board) -> Optional[Color]:
    """Check if either player has won by surrounding the opponent's queen.
    
    Returns:
        Color of the winner if there's a win condition, None if game continues.
        If both queens are surrounded simultaneously, it's a draw (return None).
    """
    white_queen_surrounded = is_queen_surrounded(board, Color.WHITE)
    black_queen_surrounded = is_queen_surrounded(board, Color.BLACK)
    
    if white_queen_surrounded and black_queen_surrounded:
        return None  # Draw - both queens surrounded
    elif white_queen_surrounded:
        return Color.BLACK  # Black wins
    elif black_queen_surrounded:
        return Color.WHITE  # White wins
    else:
        return None  # Game continues
