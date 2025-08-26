"""Tests for graph builder and feature extraction."""
import pytest
import torch
import numpy as np
from hive.types import GameState, Board, Bug, Color, Piece, Move, MoveKind
from hive.graph.builder import build_graph, NodeIndex, transform_graph
from hive.graph.features import (
    extract_board_node_features,
    extract_bench_node_features,
    extract_global_features,
    extract_edge_features,
    BOARD_NODE_FEATURE_DIM
)
from hive.rules.board import get_occupied_hexes, get_frontier

def test_node_feature_dimensions():
    """Test that node features have correct dimensions."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT), Bug(Color.WHITE, Piece.BEETLE)]
    }
    
    # Test occupied hex features
    features = extract_board_node_features(board, (0, 0), False)
    assert features.shape == (BOARD_NODE_FEATURE_DIM,)
    assert len(features) == 24
    
    # Test frontier hex features  
    features = extract_board_node_features(board, (2, 0), True)
    assert features.shape == (BOARD_NODE_FEATURE_DIM,)
    
    # Test bench features
    features = extract_bench_node_features(2, Color.WHITE, Piece.ANT)
    assert features.shape == (BOARD_NODE_FEATURE_DIM,)

def test_board_node_features():
    """Test board node feature extraction."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
    }
    
    # Test queen features
    features = extract_board_node_features(board, (0, 0), False)
    
    # Check top piece one-hot (White Queen = index 0)
    assert features[0] == 1.0  # White Queen
    assert np.sum(features[:10]) == 1.0  # Only one piece type active
    
    # Check stack height (1 piece)
    assert features[11] == 1.0  # Height bucket 1
    assert np.sum(features[10:14]) == 1.0
    
    # Check not frontier
    assert features[14] == 0.0
    
    # Check owner (White)
    assert features[15] == 1.0
    assert features[16] == 0.0

def test_frontier_node_features():
    """Test frontier node feature extraction."""
    board: Board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)]
    }
    
    # Test frontier hex
    features = extract_board_node_features(board, (1, 0), True)
    
    # Top piece should be all zeros (empty)
    assert np.sum(features[:10]) == 0.0
    
    # Stack height should be 0
    assert features[10] == 1.0
    
    # Should be marked as frontier
    assert features[14] == 1.0
    
    # No owner
    assert features[15] == 0.0
    assert features[16] == 0.0

def test_bench_node_features():
    """Test bench node feature extraction."""
    # Test with remaining pieces
    features = extract_bench_node_features(3, Color.BLACK, Piece.SPIDER)
    
    # Should have encoded piece type and color
    spider_black_idx = Piece.SPIDER.value * 2 + Color.BLACK.value
    assert features[spider_black_idx] == 1.0  # 3/3 = 1.0
    
    # Count encoding in stack height
    assert features[13] == 1.0  # 3+ pieces
    
    # Color encoding
    assert features[16] == 1.0  # Black owner

def test_global_features():
    """Test global state feature extraction."""
    state = GameState.initial()
    state.white_queen_placed = True
    state.ply = 15
    
    features = extract_global_features(state)
    assert len(features) == 17
    
    # To move (White)
    assert features[0] == 1.0
    assert features[1] == 0.0
    
    # Queen placed
    assert features[2] == 1.0  # White queen placed
    assert features[3] == 0.0  # Black queen not placed
    
    # Reserves (should have initial counts)
    # Features 4-13 are reserves
    assert features[4] == 0.0  # White queen (already placed)
    assert features[5] == 1.0  # White ant (3/3)

def test_edge_features():
    """Test edge feature extraction."""
    # Test placement move
    move = Move(MoveKind.PLACE, None, (0, 0), Piece.QUEEN)
    features = extract_edge_features(move, {})
    
    assert len(features) == 26
    assert features[0] == 1.0  # PLACE kind
    assert features[22] == 1.0  # Bench flag

def test_build_graph_initial():
    """Test graph building from initial state."""
    state = GameState.initial()
    graph_data = build_graph(state)
    
    # Should have minimal graph (just origin and neighbors)
    assert graph_data.board_data.x.shape[1] == BOARD_NODE_FEATURE_DIM
    
    # Should have bench nodes (10 nodes)
    expected_nodes = 1 + 10  # Origin + 10 bench nodes
    assert graph_data.board_data.x.shape[0] == expected_nodes
    
    # Should have legal moves
    assert len(graph_data.legal_moves) > 0
    assert len(graph_data.candidate_edges) == len(graph_data.legal_moves)
    
    # Global features
    assert len(graph_data.global_features) == 17

def test_build_graph_with_pieces():
    """Test graph building with pieces on board."""
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    state.white_queen_placed = True
    state.black_queen_placed = False
    
    graph_data = build_graph(state)
    
    # Should have occupied + frontier + bench nodes
    occupied = len(get_occupied_hexes(state.board))
    frontier = len(get_frontier(state.board))
    bench = 10
    expected_nodes = occupied + frontier + bench
    
    assert graph_data.board_data.x.shape[0] == expected_nodes
    
    # Should have adjacency edges
    assert graph_data.board_data.edge_index.shape[0] == 2
    assert graph_data.board_data.edge_index.shape[1] > 0

def test_node_index_mapping():
    """Test node index bidirectional mapping."""
    state = GameState.initial()
    state.board = {(0, 0): [Bug(Color.WHITE, Piece.QUEEN)]}
    
    graph_data = build_graph(state)
    node_index = graph_data.node_index
    
    # Test hex mapping
    hex_idx = node_index.get_hex_idx((0, 0))
    assert hex_idx is not None
    assert node_index.idx_to_hex[hex_idx] == (0, 0)
    
    # Test bench mapping
    bench_idx = node_index.get_bench_idx(Color.WHITE, Piece.QUEEN)
    assert bench_idx is not None
    assert node_index.idx_to_bench[bench_idx] == (Color.WHITE, Piece.QUEEN)
    
    # Test type checks
    assert node_index.is_hex_node(hex_idx)
    assert not node_index.is_bench_node(hex_idx)
    assert node_index.is_bench_node(bench_idx)
    assert not node_index.is_hex_node(bench_idx)

def test_candidate_edges_match_moves():
    """Test that candidate edges match legal moves 1:1."""
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    state.white_queen_placed = True
    state.black_queen_placed = True
    
    graph_data = build_graph(state)
    
    # Should have 1:1 correspondence
    assert len(graph_data.candidate_edges) == len(graph_data.legal_moves)
    
    # Each candidate edge should correspond to a legal move
    for i, edge in enumerate(graph_data.candidate_edges):
        move = graph_data.legal_moves[i]
        assert edge.move == move

def test_frontier_nodes_not_occupied():
    """Test that frontier nodes are not marked as occupied."""
    state = GameState.initial()
    state.board = {(0, 0): [Bug(Color.WHITE, Piece.QUEEN)]}
    
    graph_data = build_graph(state)
    
    # Find frontier nodes in features
    node_features = graph_data.board_data.x
    
    for i, features in enumerate(node_features):
        if graph_data.node_index.is_hex_node(i):
            is_frontier = features[14].item()  # is_empty_frontier feature
            has_piece = torch.sum(features[:10]).item()  # top_one_hot sum
            
            if is_frontier > 0.5:
                # Frontier nodes should not have pieces
                assert has_piece == 0.0

def test_adjacency_edges_neighbors_only():
    """Test that adjacency edges only connect true neighbors."""
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (2, 0): [Bug(Color.BLACK, Piece.ANT)]  # Not adjacent
    }
    
    graph_data = build_graph(state)
    edge_index = graph_data.board_data.edge_index
    
    # Check each edge connects neighbors
    for i in range(edge_index.shape[1]):
        src_idx, dst_idx = edge_index[:, i].tolist()
        
        # Skip if not both hex nodes
        if not (graph_data.node_index.is_hex_node(src_idx) and 
                graph_data.node_index.is_hex_node(dst_idx)):
            continue
            
        src_hex = graph_data.node_index.idx_to_hex[src_idx]
        dst_hex = graph_data.node_index.idx_to_hex[dst_idx]
        
        # Should be neighbors
        from hive.rules.board import neighbors, distance
        assert dst_hex in neighbors(src_hex) or distance(src_hex, dst_hex) == 1

def test_graph_transformation():
    """Test graph geometric transformation."""
    state = GameState.initial()
    state.board = {(1, 0): [Bug(Color.WHITE, Piece.QUEEN)]}
    
    original_graph = build_graph(state)
    
    # Apply 60-degree rotation
    transformed_graph = transform_graph(original_graph, 1, False)
    
    # Original hex should be transformed
    original_hex = (1, 0)
    expected_new_hex = (0, 1)  # 60-degree rotation
    
    assert expected_new_hex in transformed_graph.node_index.hex_to_idx
    
    # Moves should be transformed too
    for orig_move, trans_move in zip(original_graph.legal_moves, transformed_graph.legal_moves):
        if orig_move.dst == original_hex:
            assert trans_move.dst == expected_new_hex