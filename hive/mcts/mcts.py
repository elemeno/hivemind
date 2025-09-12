"""Monte Carlo Tree Search implementation for Hive."""
import math
import time
import random
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

import torch
import numpy as np

from hive.types import GameState, Move, Color, Bug, Piece, MoveKind
from hive.rules.movegen import generate_moves
from hive.rules.hashing import hash_state
from hive.graph.builder import build_graph
from hive.nn.model import HiveNet

@dataclass
class MCTSConfig:
    """MCTS configuration parameters."""
    sims: int = 400
    c_puct: float = 1.5
    root_dirichlet_alpha: float = 0.3
    root_dirichlet_eps: float = 0.25
    temp_moves: int = 20
    resign_threshold: float = -0.9
    resign_moves: int = 5
    time_limit_ms: Optional[int] = None
    add_noise: bool = True

@dataclass 
class MCTSStats:
    """Statistics for an MCTS node."""
    visits: int = 0
    total_value: float = 0.0
    prior: float = 0.0
    
    @property
    def mean_value(self) -> float:
        """Average value (Q-value)."""
        return self.total_value / max(self.visits, 1)

class MCTSNode:
    """MCTS tree node."""
    
    def __init__(
        self,
        state: GameState,
        parent: Optional['MCTSNode'] = None,
        parent_move: Optional[Move] = None,
        prior: float = 0.0
    ):
        self.state = state
        self.parent = parent
        self.parent_move = parent_move
        self.prior = prior
        
        # Children indexed by move
        self.children: Dict[int, MCTSNode] = {}
        self.move_to_idx: Dict[Move, int] = {}
        self.idx_to_move: Dict[int, Move] = {}
        
        # MCTS statistics indexed by move
        self.stats: Dict[int, MCTSStats] = {}
        
        # Legal moves (set on expand)
        self.legal_moves: List[Move] = []
        self.is_expanded = False
        self.is_terminal = False
        
        # Neural network evaluation cache
        self.nn_value: Optional[float] = None
        self.nn_policy: Optional[torch.Tensor] = None
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node."""
        return not self.is_expanded
    
    def expand(self, legal_moves: List[Move], priors: torch.Tensor, value: float):
        """Expand node with legal moves and neural network evaluation."""
        self.legal_moves = legal_moves
        self.is_expanded = True
        self.nn_value = value
        self.nn_policy = priors
        
        if not legal_moves:
            self.is_terminal = True
            return
        
        # Create move indices
        for i, move in enumerate(legal_moves):
            self.move_to_idx[move] = i
            self.idx_to_move[i] = move
            self.stats[i] = MCTSStats(prior=priors[i].item() if i < len(priors) else 0.0)
    
    def select_child(self, config: MCTSConfig) -> Tuple[int, 'MCTSNode']:
        """Select best child using PUCT formula."""
        if not self.is_expanded:
            raise ValueError("Cannot select from unexpanded node")
        
        total_visits = sum(stats.visits for stats in self.stats.values())
        sqrt_total = math.sqrt(total_visits + 1)
        
        best_move_idx = None
        best_score = -float('inf')
        
        for move_idx, stats in self.stats.items():
            # PUCT score: Q + c_puct * P * sqrt(N_total) / (1 + N_child)
            q_value = stats.mean_value
            exploration = (config.c_puct * stats.prior * sqrt_total / (1 + stats.visits))
            score = q_value + exploration
            
            if score > best_score:
                best_score = score
                best_move_idx = move_idx
        
        if best_move_idx is None:
            raise ValueError("No legal moves available")
        
        # Create child node if not exists
        if best_move_idx not in self.children:
            move = self.idx_to_move[best_move_idx]
            child_state = apply_move(self.state, move)
            self.children[best_move_idx] = MCTSNode(
                state=child_state,
                parent=self,
                parent_move=move,
                prior=self.stats[best_move_idx].prior
            )
        
        return best_move_idx, self.children[best_move_idx]
    
    def backup(self, move_idx: int, value: float):
        """Backup value up the tree."""
        self.stats[move_idx].visits += 1
        self.stats[move_idx].total_value += value
        
        # Recursively backup to parent (with sign flip for opponent)
        if self.parent is not None:
            parent_move_idx = self.parent.move_to_idx[self.parent_move]
            self.parent.backup(parent_move_idx, -value)
    
    def get_visit_counts(self) -> torch.Tensor:
        """Get visit counts for all legal moves."""
        visits = torch.zeros(len(self.legal_moves))
        for i in range(len(self.legal_moves)):
            if i in self.stats:
                visits[i] = self.stats[i].visits
        return visits
    
    def get_action_probs(self, temperature: float = 1.0) -> torch.Tensor:
        """Get action probabilities from visit counts."""
        visits = self.get_visit_counts()
        
        if temperature == 0:
            # Argmax selection
            probs = torch.zeros_like(visits)
            probs[torch.argmax(visits)] = 1.0
        else:
            # Softmax with temperature
            if temperature != 1.0:
                visits = visits.pow(1.0 / temperature)
            probs = visits / visits.sum()
        
        return probs

class MCTS:
    """Monte Carlo Tree Search implementation."""
    
    def __init__(self, model: HiveNet, config: MCTSConfig, optimize: bool = True):
        from hive.utils import get_device, optimize_for_device
        
        # Set up device and optimize model
        self.device = get_device()
        if optimize:
            self.model = optimize_for_device(model, self.device)
        else:
            # For testing: keep model as-is
            self.model = model
        self.config = config
        
        # State cache for neural network evaluations
        self.eval_cache: Dict[int, Tuple[torch.Tensor, float]] = {}
        
        # Batch evaluation buffer for efficiency
        self.eval_buffer = []
        self.batch_size = 8  # Evaluate multiple positions at once
    
    def search(self, root_state: GameState) -> MCTSNode:
        """Run MCTS from root state."""
        root = MCTSNode(root_state)
        
        # Expand root node
        self._expand_node(root)
        
        # Add Dirichlet noise to root if configured
        if self.config.add_noise and root.is_expanded:
            self._add_root_noise(root)
        
        start_time = time.time()
        
        # Run simulations
        for sim in range(self.config.sims):
            # Check time limit
            if self.config.time_limit_ms is not None:
                elapsed_ms = (time.time() - start_time) * 1000
                if elapsed_ms > self.config.time_limit_ms:
                    break
            
            self._simulate(root)
        
        return root
    
    def _simulate(self, root: MCTSNode):
        """Run a single MCTS simulation."""
        path = []
        node = root
        
        # Selection - traverse down tree
        while node.is_expanded and not node.is_terminal:
            move_idx, node = node.select_child(self.config)
            path.append((node.parent, move_idx))
        
        # Expansion and Evaluation
        if not node.is_terminal:
            value = self._expand_node(node)
        else:
            value = self._evaluate_terminal(node)
        
        # Backup
        if path:
            # Backup from the last selected child
            parent, move_idx = path[-1]
            parent.backup(move_idx, value)
        else:
            # Root node - just update its evaluation cache
            pass
    
    def _expand_node(self, node: MCTSNode) -> float:
        """Expand a leaf node with neural network evaluation."""
        if node.is_expanded:
            return node.nn_value
        
        # Check cache
        state_hash = hash_state(node.state)
        if state_hash in self.eval_cache:
            priors, value = self.eval_cache[state_hash]
        else:
            priors, value = self._evaluate_state(node.state)
            self.eval_cache[state_hash] = (priors, value)
        
        # Generate legal moves
        legal_moves = generate_moves(node.state)
        
        # Expand node
        node.expand(legal_moves, priors, value)
        
        return value
    
    def _evaluate_state(self, state: GameState) -> Tuple[torch.Tensor, float]:
        """Evaluate state with neural network."""
        # Build graph representation
        graph_data = build_graph(state)
        
        # Move graph data to model device for compiled models
        device = next(self.model.parameters()).device
        board_data = graph_data.board_data.to(device)
        global_features = graph_data.global_features.to(device)
        
        # Move candidate edges to device
        candidate_edges = []
        if graph_data.candidate_edges:
            for edge in graph_data.candidate_edges:
                candidate_edges.append(type(edge)(
                    edge.src_idx,
                    edge.dst_idx, 
                    edge.edge_attr.to(device),
                    edge.move
                ))
        
        # Neural network forward pass
        with torch.no_grad():
            self.model.eval()
            values, policy_logits = self.model(
                board_data,
                global_features.unsqueeze(0),
                candidate_edges
            )
            
            value = values.squeeze().item()
            
            # Convert logits to probabilities
            if policy_logits is not None and policy_logits.numel() > 0:
                priors = torch.softmax(policy_logits.squeeze(), dim=0)
            else:
                # No legal moves
                priors = torch.tensor([])
        
        return priors, value
    
    def _evaluate_terminal(self, node: MCTSNode) -> float:
        """Evaluate terminal position."""
        # Check for game end conditions
        # For now, return small random value
        # TODO: Implement proper win/loss/draw detection
        return random.uniform(-0.1, 0.1)
    
    def _add_root_noise(self, root: MCTSNode):
        """Add Dirichlet noise to root node priors."""
        if not root.legal_moves:
            return
        
        alpha = self.config.root_dirichlet_alpha
        eps = self.config.root_dirichlet_eps
        
        # Generate Dirichlet noise
        noise = np.random.dirichlet([alpha] * len(root.legal_moves))
        
        # Mix with original priors
        for i, noise_val in enumerate(noise):
            if i in root.stats:
                original_prior = root.stats[i].prior
                root.stats[i].prior = (1 - eps) * original_prior + eps * noise_val
    
    def get_best_move(
        self,
        root: MCTSNode,
        temperature: float = 0.0
    ) -> Tuple[Move, torch.Tensor]:
        """Get best move and action probabilities from search."""
        if not root.legal_moves:
            raise ValueError("No legal moves available")
        
        action_probs = root.get_action_probs(temperature)
        
        if temperature == 0:
            # Argmax
            best_idx = torch.argmax(action_probs).item()
        else:
            # Sample from distribution
            best_idx = torch.multinomial(action_probs, 1).item()
        
        best_move = root.legal_moves[best_idx]
        return best_move, action_probs
    
    def should_resign(self, root: MCTSNode) -> bool:
        """Check if position is hopeless and should resign."""
        if root.nn_value is None:
            return False
        
        # Check if value is below threshold for multiple moves
        return root.nn_value < self.config.resign_threshold

def apply_move(state: GameState, move: Move) -> GameState:
    """Apply a move to create new game state."""
    from hive.rules.board import apply_move_to_board
    
    new_state = GameState(
        board=apply_move_to_board(
            state.board,
            move.src,
            move.dst,
            Bug(state.to_move, move.piece)
        ),
        reserves=state.reserves.copy(),  # Copy reserves to avoid mutation
        to_move=Color.BLACK if state.to_move == Color.WHITE else Color.WHITE,
        white_queen_placed=state.white_queen_placed,
        black_queen_placed=state.black_queen_placed,
        ply=state.ply + 1
    )
    
    # Update queen placement flags
    if move.piece == Piece.QUEEN and move.kind == MoveKind.PLACE:
        if state.to_move == Color.WHITE:
            new_state.white_queen_placed = True
        else:
            new_state.black_queen_placed = True
    
    # Update reserves for placements
    if move.kind == MoveKind.PLACE:
        new_state.reserves.remove(state.to_move, move.piece)
    
    return new_state

def run_mcts(
    model: HiveNet,
    state: GameState,
    config: MCTSConfig
) -> Tuple[Move, torch.Tensor, MCTSNode]:
    """Run MCTS and return best move with visit probabilities."""
    mcts = MCTS(model, config)
    root = mcts.search(state)
    
    # Determine temperature based on game phase
    temperature = 1.0 if state.ply < config.temp_moves else 0.0
    
    best_move, action_probs = mcts.get_best_move(root, temperature)
    
    return best_move, action_probs, root