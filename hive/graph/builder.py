"""Graph builder for converting game states to PyTorch Geometric format."""
import torch
from torch_geometric.data import Data
import numpy as np
from typing import Dict, List, Tuple, Set, Optional, NamedTuple
from dataclasses import dataclass

from hive.types import GameState, Move, Hex, Color, Piece
from hive.rules.board import get_occupied_hexes, get_frontier, neighbors, is_occupied
from hive.rules.movegen import generate_moves
from hive.graph.features import (
    extract_board_node_features,
    extract_bench_node_features, 
    extract_global_features,
    extract_edge_features,
    BOARD_NODE_FEATURE_DIM
)

@dataclass
class NodeIndex:
    """Mapping between hex coordinates and node indices."""
    hex_to_idx: Dict[Hex, int]
    idx_to_hex: Dict[int, Hex]
    bench_to_idx: Dict[Tuple[Color, Piece], int]
    idx_to_bench: Dict[int, Tuple[Color, Piece]]
    
    def get_hex_idx(self, hex: Hex) -> Optional[int]:
        return self.hex_to_idx.get(hex)
    
    def get_bench_idx(self, color: Color, piece: Piece) -> Optional[int]:
        return self.bench_to_idx.get((color, piece))
    
    def is_bench_node(self, idx: int) -> bool:
        return idx in self.idx_to_bench
    
    def is_hex_node(self, idx: int) -> bool:
        return idx in self.idx_to_hex

@dataclass
class CandidateEdge:
    """Represents a candidate move edge for policy head."""
    src_idx: int
    dst_idx: int
    edge_attr: torch.Tensor
    move: Move

@dataclass
class GraphData:
    """Complete graph representation for a game state."""
    # PyTorch Geometric data for board adjacency
    board_data: Data
    
    # Candidate edges for policy evaluation
    candidate_edges: List[CandidateEdge]
    
    # Global state features
    global_features: torch.Tensor
    
    # Node index mapping
    node_index: NodeIndex
    
    # Legal moves (parallel to candidate_edges)
    legal_moves: List[Move]

def build_graph(state: GameState) -> GraphData:
    """Build complete graph representation from game state."""
    
    # Get board topology
    occupied = get_occupied_hexes(state.board)
    frontier = get_frontier(state.board)
    
    # Special case: if board is empty, include origin for first move
    if not occupied and not frontier:
        frontier = {(0, 0)}
    
    all_hexes = occupied | frontier
    
    # Create node index mapping
    node_index = _create_node_index(all_hexes)
    
    # Extract node features
    board_node_features = []
    
    # Board nodes (occupied + frontier)
    hex_nodes = sorted(all_hexes)  # Deterministic ordering
    for hex in hex_nodes:
        is_frontier_node = hex in frontier
        features = extract_board_node_features(state.board, hex, is_frontier_node)
        board_node_features.append(features)
    
    # Bench nodes (reserves)
    bench_features = []
    for color in [Color.WHITE, Color.BLACK]:
        for piece in [Piece.QUEEN, Piece.ANT, Piece.SPIDER, Piece.BEETLE, Piece.GRASSHOPPER]:
            count = state.reserves.get(color, piece)
            features = extract_bench_node_features(count, color, piece)
            bench_features.append(features)
    
    # Combine all node features
    all_node_features = board_node_features + bench_features
    # Convert list of numpy arrays to single numpy array before tensor conversion
    node_features_array = np.array(all_node_features, dtype=np.float32)
    node_features_tensor = torch.tensor(node_features_array, dtype=torch.float32)
    
    # Build board adjacency edges
    board_edge_index = _build_board_adjacency(hex_nodes, node_index)
    
    # Create PyTorch Geometric data
    board_data = Data(
        x=node_features_tensor,
        edge_index=board_edge_index
    )
    
    # Generate legal moves and candidate edges
    legal_moves = generate_moves(state)
    candidate_edges = _build_candidate_edges(legal_moves, node_index, state.board, state.to_move)
    
    # Extract global features
    global_features = torch.tensor(extract_global_features(state), dtype=torch.float32)
    
    return GraphData(
        board_data=board_data,
        candidate_edges=candidate_edges,
        global_features=global_features,
        node_index=node_index,
        legal_moves=legal_moves
    )

def _create_node_index(hexes: Set[Hex]) -> NodeIndex:
    """Create bidirectional mapping between hexes/bench and node indices."""
    hex_to_idx = {}
    idx_to_hex = {}
    
    # Board hexes get indices 0 to len(hexes)-1
    for i, hex in enumerate(sorted(hexes)):
        hex_to_idx[hex] = i
        idx_to_hex[i] = hex
    
    # Bench nodes get indices starting after board nodes
    bench_to_idx = {}
    idx_to_bench = {}
    next_idx = len(hexes)
    
    for color in [Color.WHITE, Color.BLACK]:
        for piece in [Piece.QUEEN, Piece.ANT, Piece.SPIDER, Piece.BEETLE, Piece.GRASSHOPPER]:
            bench_to_idx[(color, piece)] = next_idx
            idx_to_bench[next_idx] = (color, piece)
            next_idx += 1
    
    return NodeIndex(
        hex_to_idx=hex_to_idx,
        idx_to_hex=idx_to_hex,
        bench_to_idx=bench_to_idx,
        idx_to_bench=idx_to_bench
    )

def _build_board_adjacency(hexes: List[Hex], node_index: NodeIndex) -> torch.Tensor:
    """Build undirected adjacency edges between neighboring hexes."""
    edges = []
    
    for hex in hexes:
        hex_idx = node_index.get_hex_idx(hex)
        if hex_idx is None:
            continue
            
        for neighbor in neighbors(hex):
            neighbor_idx = node_index.get_hex_idx(neighbor)
            if neighbor_idx is not None:
                # Add both directions for undirected graph
                edges.append([hex_idx, neighbor_idx])
                edges.append([neighbor_idx, hex_idx])
    
    if not edges:
        # Empty graph - return empty edge index
        return torch.zeros((2, 0), dtype=torch.long)
    
    edge_index = torch.tensor(edges, dtype=torch.long).t()
    return edge_index

def _build_candidate_edges(
    moves: List[Move],
    node_index: NodeIndex,
    board,
    to_move: Color
) -> List[CandidateEdge]:
    """Build candidate edges for policy evaluation."""
    candidate_edges = []
    
    for move in moves:
        # Determine source and destination node indices
        if move.src is None:
            # Placement move: from bench to hex
            src_idx = node_index.get_bench_idx(to_move, move.piece)
        else:
            # Movement: from hex to hex
            src_idx = node_index.get_hex_idx(move.src)
        
        dst_idx = node_index.get_hex_idx(move.dst)
        
        if src_idx is None or dst_idx is None:
            continue
        
        # Extract edge features
        edge_attr = extract_edge_features(move, board, move.src)
        edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float32)
        
        candidate_edges.append(CandidateEdge(
            src_idx=src_idx,
            dst_idx=dst_idx,
            edge_attr=edge_attr_tensor,
            move=move
        ))
    
    return candidate_edges

def _infer_move_color(move: Move, state: GameState) -> Color:
    """Infer the color of the player making the move."""
    return state.to_move

def build_candidate_edge_tensors(candidate_edges: List[CandidateEdge]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert candidate edges to tensors for batch processing."""
    if not candidate_edges:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 26), dtype=torch.float32)
    
    edge_indices = []
    edge_attrs = []
    
    for edge in candidate_edges:
        edge_indices.append([edge.src_idx, edge.dst_idx])
        edge_attrs.append(edge.edge_attr)
    
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t()
    edge_attr = torch.stack(edge_attrs)
    
    return edge_index, edge_attr

def transform_graph(graph_data: GraphData, rotation: int, reflection: bool) -> GraphData:
    """Apply geometric transformation to graph for data augmentation."""
    from hive.rules.board import transform_hex
    
    # Transform hex coordinates
    new_hex_to_idx = {}
    new_idx_to_hex = {}
    
    for hex, idx in graph_data.node_index.hex_to_idx.items():
        new_hex = transform_hex(hex, rotation, reflection)
        new_hex_to_idx[new_hex] = idx
        new_idx_to_hex[idx] = new_hex
    
    # Update node index
    new_node_index = NodeIndex(
        hex_to_idx=new_hex_to_idx,
        idx_to_hex=new_idx_to_hex,
        bench_to_idx=graph_data.node_index.bench_to_idx,
        idx_to_bench=graph_data.node_index.idx_to_bench
    )
    
    # Transform moves
    new_moves = []
    new_candidate_edges = []
    
    for i, move in enumerate(graph_data.legal_moves):
        new_dst = transform_hex(move.dst, rotation, reflection)
        new_src = transform_hex(move.src, rotation, reflection) if move.src else None
        
        new_move = Move(
            kind=move.kind,
            src=new_src,
            dst=new_dst,
            piece=move.piece,
            path=tuple(transform_hex(h, rotation, reflection) for h in move.path) if move.path else None
        )
        
        new_moves.append(new_move)
        
        # Update candidate edge
        old_edge = graph_data.candidate_edges[i]
        new_candidate_edges.append(CandidateEdge(
            src_idx=old_edge.src_idx,
            dst_idx=old_edge.dst_idx, 
            edge_attr=old_edge.edge_attr,  # Features don't change
            move=new_move
        ))
    
    return GraphData(
        board_data=graph_data.board_data,  # Node features don't change
        candidate_edges=new_candidate_edges,
        global_features=graph_data.global_features,  # Global features don't change
        node_index=new_node_index,
        legal_moves=new_moves
    )