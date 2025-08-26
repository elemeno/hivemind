"""Zobrist hashing for game states."""
import random
from typing import Dict, Tuple, Optional
from hive.types import GameState, Color, Piece, Hex, Bug

# Initialize Zobrist random numbers
random.seed(42)  # Fixed seed for reproducibility

# Maximum stack height we'll handle
MAX_STACK_HEIGHT = 10

# Generate random 64-bit integers for Zobrist hashing
def _random_bitstring() -> int:
    """Generate a random 64-bit integer."""
    return random.getrandbits(64)

# Zobrist tables
ZOBRIST_PIECES: Dict[Tuple[Hex, int, Color, Piece], int] = {}
ZOBRIST_TURN = {
    Color.WHITE: _random_bitstring(),
    Color.BLACK: _random_bitstring()
}
ZOBRIST_QUEEN_PLACED = {
    (Color.WHITE, True): _random_bitstring(),
    (Color.WHITE, False): 0,
    (Color.BLACK, True): _random_bitstring(), 
    (Color.BLACK, False): 0
}
ZOBRIST_RESERVES: Dict[Tuple[Color, Piece, int], int] = {}

# Initialize Zobrist tables
def _init_zobrist_tables():
    """Initialize all Zobrist random numbers."""
    # Pieces on board (position, stack level, color, piece type)
    for q in range(-20, 21):
        for r in range(-20, 21):
            hex = (q, r)
            for level in range(MAX_STACK_HEIGHT):
                for color in Color:
                    for piece in Piece:
                        ZOBRIST_PIECES[(hex, level, color, piece)] = _random_bitstring()
    
    # Reserves (color, piece, count)
    for color in Color:
        for piece in Piece:
            for count in range(10):  # Max count per piece type
                ZOBRIST_RESERVES[(color, piece, count)] = _random_bitstring()

# Initialize tables on module load
_init_zobrist_tables()

def hash_state(state: GameState) -> int:
    """Compute Zobrist hash for a game state."""
    h = 0
    
    # Hash board positions
    for hex, stack in state.board.items():
        for level, bug in enumerate(stack):
            key = (hex, level, bug.color, bug.kind)
            if key in ZOBRIST_PIECES:
                h ^= ZOBRIST_PIECES[key]
    
    # Hash turn
    h ^= ZOBRIST_TURN[state.to_move]
    
    # Hash queen placement status
    h ^= ZOBRIST_QUEEN_PLACED[(Color.WHITE, state.white_queen_placed)]
    h ^= ZOBRIST_QUEEN_PLACED[(Color.BLACK, state.black_queen_placed)]
    
    # Hash reserves
    for (color, piece), count in state.reserves.counts.items():
        key = (color, piece, count)
        if key in ZOBRIST_RESERVES:
            h ^= ZOBRIST_RESERVES[key]
    
    return h

def hash_board_only(board: Dict[Hex, list]) -> int:
    """Hash just the board position (for transposition detection)."""
    h = 0
    for hex, stack in board.items():
        for level, bug in enumerate(stack):
            key = (hex, level, bug.color, bug.kind)
            if key in ZOBRIST_PIECES:
                h ^= ZOBRIST_PIECES[key]
    return h

def update_hash_for_move(
    current_hash: int,
    board_before: Dict[Hex, list],
    board_after: Dict[Hex, list],
    src: Optional[Hex],
    dst: Hex,
    bug: Bug
) -> int:
    """Incrementally update hash after a move."""
    h = current_hash
    
    if src is not None:
        # Remove piece from source
        src_stack_before = board_before.get(src, [])
        if src_stack_before:
            # XOR out the old top piece
            level = len(src_stack_before) - 1
            key = (src, level, bug.color, bug.kind)
            if key in ZOBRIST_PIECES:
                h ^= ZOBRIST_PIECES[key]
    
    # Add piece to destination
    dst_stack_after = board_after.get(dst, [])
    if dst_stack_after:
        # XOR in the new top piece
        level = len(dst_stack_after) - 1
        key = (dst, level, bug.color, bug.kind)
        if key in ZOBRIST_PIECES:
            h ^= ZOBRIST_PIECES[key]
    
    return h

class HashTable:
    """Simple hash table for storing game positions."""
    
    def __init__(self, size: int = 1000000):
        self.size = size
        self.table: Dict[int, any] = {}
    
    def store(self, hash_value: int, data: any):
        """Store data with given hash."""
        self.table[hash_value % self.size] = data
    
    def lookup(self, hash_value: int) -> any:
        """Look up data by hash."""
        return self.table.get(hash_value % self.size)
    
    def clear(self):
        """Clear the hash table."""
        self.table.clear()