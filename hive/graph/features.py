"""Node and edge feature extraction for graph representation."""
import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from hive.types import GameState, Board, Color, Piece, Hex, Bug, Move, MoveKind
from hive.rules.board import (
    top_bug, stack_height, get_occupied_hexes, neighbors, is_occupied
)

# Node feature dimensions
TOP_ONE_HOT_DIM = 10  # 5 piece types × 2 colors
STACK_HEIGHT_BUCKET_DIM = 4  # (0, 1, 2, 3+)
IS_EMPTY_FRONTIER_DIM = 1
TOP_OWNER_DIM = 2  # White/Black ownership
RING_DEGREE_TOP_DIM = 7  # 0-6 occupied neighbors

BOARD_NODE_FEATURE_DIM = (
    TOP_ONE_HOT_DIM + STACK_HEIGHT_BUCKET_DIM + IS_EMPTY_FRONTIER_DIM +
    TOP_OWNER_DIM + RING_DEGREE_TOP_DIM
)  # Total: 24 dims

BENCH_NODE_FEATURE_DIM = BOARD_NODE_FEATURE_DIM  # Reuse same dim

def extract_board_node_features(
    board: Board,
    hex: Hex,
    is_frontier: bool
) -> np.ndarray:
    """Extract features for a board node (occupied or frontier)."""
    features = np.zeros(BOARD_NODE_FEATURE_DIM, dtype=np.float32)
    
    idx = 0
    
    # Top piece one-hot encoding (10 dims)
    top = top_bug(board, hex)
    if top is not None:
        piece_idx = top.kind.value * 2 + top.color.value
        features[idx + piece_idx] = 1.0
    # If frontier hex, all zeros (already initialized)
    idx += TOP_ONE_HOT_DIM
    
    # Stack height bucket (4 dims)
    height = stack_height(board, hex)
    if height == 0:
        features[idx] = 1.0
    elif height == 1:
        features[idx + 1] = 1.0
    elif height == 2:
        features[idx + 2] = 1.0
    else:  # 3+
        features[idx + 3] = 1.0
    idx += STACK_HEIGHT_BUCKET_DIM
    
    # Is empty frontier (1 dim)
    features[idx] = 1.0 if is_frontier else 0.0
    idx += IS_EMPTY_FRONTIER_DIM
    
    # Top owner (2 dims)
    if top is not None:
        if top.color == Color.WHITE:
            features[idx] = 1.0
        else:
            features[idx + 1] = 1.0
    # If no top piece, both remain 0
    idx += TOP_OWNER_DIM
    
    # Ring degree - number of occupied neighbors (7 dims)
    occupied_neighbors = sum(1 for n in neighbors(hex) if is_occupied(board, n))
    if occupied_neighbors < RING_DEGREE_TOP_DIM:
        features[idx + occupied_neighbors] = 1.0
    else:
        features[idx + RING_DEGREE_TOP_DIM - 1] = 1.0  # 6+ neighbors
    
    return features

def extract_bench_node_features(
    reserves_count: int,
    color: Color,
    piece: Piece
) -> np.ndarray:
    """Extract features for a bench node (piece reserves)."""
    features = np.zeros(BENCH_NODE_FEATURE_DIM, dtype=np.float32)
    
    # Use a simple encoding for bench nodes
    # Top one-hot: encode the piece type and color
    piece_idx = piece.value * 2 + color.value
    features[piece_idx] = min(reserves_count / 3.0, 1.0)  # Normalize by max count
    
    # Stack height: encode remaining count
    if reserves_count == 0:
        features[TOP_ONE_HOT_DIM] = 1.0
    elif reserves_count == 1:
        features[TOP_ONE_HOT_DIM + 1] = 1.0
    elif reserves_count == 2:
        features[TOP_ONE_HOT_DIM + 2] = 1.0
    else:  # 3+
        features[TOP_ONE_HOT_DIM + 3] = 1.0
    
    # Is frontier: always 0 for bench
    # Top owner: encode the color
    if color == Color.WHITE:
        features[TOP_ONE_HOT_DIM + STACK_HEIGHT_BUCKET_DIM + IS_EMPTY_FRONTIER_DIM] = 1.0
    else:
        features[TOP_ONE_HOT_DIM + STACK_HEIGHT_BUCKET_DIM + IS_EMPTY_FRONTIER_DIM + 1] = 1.0
    
    # Ring degree: encode piece count
    count_idx = min(reserves_count, RING_DEGREE_TOP_DIM - 1)
    features[TOP_ONE_HOT_DIM + STACK_HEIGHT_BUCKET_DIM + IS_EMPTY_FRONTIER_DIM + TOP_OWNER_DIM + count_idx] = 1.0
    
    return features

def extract_global_features(state: GameState) -> np.ndarray:
    """Extract global game state features."""
    # to_move[2] + queen_placed[2] + reserves[10] + ply_bucket[3] = 17 dims
    features = np.zeros(17, dtype=np.float32)
    
    idx = 0
    
    # To move (2 dims)
    if state.to_move == Color.WHITE:
        features[idx] = 1.0
    else:
        features[idx + 1] = 1.0
    idx += 2
    
    # Queen placed (2 dims)
    features[idx] = 1.0 if state.white_queen_placed else 0.0
    features[idx + 1] = 1.0 if state.black_queen_placed else 0.0
    idx += 2
    
    # Reserves summary (10 dims - one per piece type per color)
    for color in [Color.WHITE, Color.BLACK]:
        for piece in [Piece.QUEEN, Piece.ANT, Piece.SPIDER, Piece.BEETLE, Piece.GRASSHOPPER]:
            count = state.reserves.get(color, piece)
            
            # Special case: if queen is marked as placed, reserve count should be 0
            if piece == Piece.QUEEN:
                if color == Color.WHITE and state.white_queen_placed:
                    count = 0
                elif color == Color.BLACK and state.black_queen_placed:
                    count = 0
            
            features[idx] = count / 3.0  # Normalize by max count
            idx += 1
    
    # Ply bucket (3 dims: early/mid/late game)
    if state.ply < 10:
        features[idx] = 1.0
    elif state.ply < 30:
        features[idx + 1] = 1.0
    else:
        features[idx + 2] = 1.0
    
    return features

def extract_edge_features(
    move: Move,
    board: Board,
    src_hex: Optional[Hex] = None
) -> np.ndarray:
    """Extract features for candidate move edges."""
    # kind[6] + direction[7] + distance[4] + climb_flag + bench_flag + path_len[4] = 26 dims
    features = np.zeros(26, dtype=np.float32)
    
    idx = 0
    
    # Move kind one-hot (6 dims)
    kind_idx = move.kind.value
    if kind_idx < 6:
        features[idx + kind_idx] = 1.0
    idx += 6
    
    # Direction one-hot (7 dims: 6 directions + N/A)
    if src_hex is not None and move.src is not None:
        from hive.rules.board import direction_index
        dir_idx = direction_index(move.src, move.dst)
        if dir_idx is not None:
            features[idx + dir_idx] = 1.0
        else:
            features[idx + 6] = 1.0  # N/A
    else:
        features[idx + 6] = 1.0  # N/A for placements
    idx += 7
    
    # Distance bucket (4 dims: 1, 2, 3, 4+)
    if move.src is not None:
        from hive.rules.board import distance
        dist = distance(move.src, move.dst)
        if dist == 1:
            features[idx] = 1.0
        elif dist == 2:
            features[idx + 1] = 1.0
        elif dist == 3:
            features[idx + 2] = 1.0
        else:  # 4+
            features[idx + 3] = 1.0
    else:
        features[idx] = 1.0  # Placement distance = 1
    idx += 4
    
    # Climb flag
    features[idx] = 1.0 if move.kind == MoveKind.CLIMB else 0.0
    idx += 1
    
    # Bench flag
    features[idx] = 1.0 if move.kind == MoveKind.PLACE else 0.0
    idx += 1
    
    # Path length bucket for Spider (4 dims: 0, 1, 2, 3+)
    if move.path is not None:
        path_len = len(move.path)
        if path_len == 0:
            features[idx] = 1.0
        elif path_len == 1:
            features[idx + 1] = 1.0
        elif path_len == 2:
            features[idx + 2] = 1.0
        else:  # 3+
            features[idx + 3] = 1.0
    else:
        features[idx] = 1.0  # No path = 0 length
    
    return features

def get_feature_names() -> Dict[str, List[str]]:
    """Get human-readable feature names for debugging."""
    board_names = []
    
    # Top one-hot
    for piece in Piece:
        for color in Color:
            color_str = "W" if color == Color.WHITE else "B"
            board_names.append(f"top_{color_str}_{piece.name}")
    
    # Stack height
    for i in range(4):
        if i < 3:
            board_names.append(f"height_{i}")
        else:
            board_names.append("height_3+")
    
    # Other features
    board_names.append("is_frontier")
    board_names.extend(["owner_white", "owner_black"])
    
    # Ring degree
    for i in range(7):
        if i < 6:
            board_names.append(f"neighbors_{i}")
        else:
            board_names.append("neighbors_6+")
    
    global_names = [
        "to_move_white", "to_move_black",
        "white_queen_placed", "black_queen_placed"
    ]
    
    # Reserves
    for color in Color:
        for piece in Piece:
            color_str = "W" if color == Color.WHITE else "B"
            global_names.append(f"reserves_{color_str}_{piece.name}")
    
    global_names.extend(["ply_early", "ply_mid", "ply_late"])
    
    edge_names = []
    # Move kinds
    for kind in MoveKind:
        edge_names.append(f"kind_{kind.name}")
    
    # Directions
    directions = ["E", "NE", "NW", "W", "SW", "SE", "NA"]
    for d in directions:
        edge_names.append(f"dir_{d}")
    
    # Distance
    for i in range(4):
        if i < 3:
            edge_names.append(f"dist_{i+1}")
        else:
            edge_names.append("dist_4+")
    
    edge_names.extend(["climb_flag", "bench_flag"])
    
    # Path length
    for i in range(4):
        if i < 3:
            edge_names.append(f"path_len_{i}")
        else:
            edge_names.append("path_len_3+")
    
    return {
        "board": board_names,
        "global": global_names,
        "edge": edge_names
    }