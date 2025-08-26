"""Neural network heads for policy and value estimation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from hive.graph.builder import CandidateEdge

class PolicyHead(nn.Module):
    """Edge-based policy head for scoring candidate moves."""
    
    def __init__(
        self,
        node_dim: int = 192,
        global_dim: int = 384,  # Graph embedding dim (mean+max pooled)
        edge_dim: int = 26,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.node_dim = node_dim
        self.global_dim = global_dim
        self.edge_dim = edge_dim
        
        # Edge MLP for scoring individual candidate edges
        # Input: [src_emb + dst_emb + global_emb + edge_attr]
        input_dim = node_dim * 2 + global_dim + edge_dim
        
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), 
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)  # Single logit per edge
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize edge MLP weights."""
        for layer in self.edge_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        candidate_edges: List[CandidateEdge]
    ) -> torch.Tensor:
        """Forward pass for policy head.
        
        Args:
            node_embeddings: [num_nodes, node_dim] node representations
            graph_embedding: [batch_size, global_dim] global graph representation
            candidate_edges: List of candidate move edges
            
        Returns:
            logits: [batch_size, num_candidates] unnormalized policy logits
        """
        if not candidate_edges:
            # No legal moves - return empty tensor
            batch_size = graph_embedding.size(0)
            return torch.zeros(batch_size, 0, device=graph_embedding.device)
        
        batch_size = graph_embedding.size(0)
        num_edges = len(candidate_edges)
        
        # Prepare edge features
        edge_features = []
        
        for edge in candidate_edges:
            # Get source and destination embeddings
            src_emb = node_embeddings[edge.src_idx]  # [node_dim]
            dst_emb = node_embeddings[edge.dst_idx]  # [node_dim]
            
            # Broadcast global embedding if needed
            if batch_size == 1:
                global_emb = graph_embedding.squeeze(0)  # [global_dim]
            else:
                # For batched processing, we'd need batch info
                global_emb = graph_embedding[0]  # Assume single graph for now
            
            # Edge attributes
            edge_attr = edge.edge_attr  # [edge_dim]
            
            # Concatenate all features
            edge_feat = torch.cat([
                src_emb,      # [node_dim]
                dst_emb,      # [node_dim]  
                global_emb,   # [global_dim]
                edge_attr     # [edge_dim]
            ], dim=0)  # [input_dim]
            
            edge_features.append(edge_feat)
        
        # Stack edge features
        edge_features = torch.stack(edge_features, dim=0)  # [num_edges, input_dim]
        
        # Pass through edge MLP
        logits = self.edge_mlp(edge_features)  # [num_edges, 1]
        logits = logits.squeeze(-1)  # [num_edges]
        
        # Reshape for batch dimension
        logits = logits.unsqueeze(0)  # [1, num_edges] for single graph
        
        return logits

class MultiHeadPolicyHead(nn.Module):
    """Multi-head attention based policy head (alternative implementation)."""
    
    def __init__(
        self,
        node_dim: int = 192,
        global_dim: int = 384,
        edge_dim: int = 26,
        num_heads: int = 8,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.node_dim = node_dim
        self.global_dim = global_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0
        
        # Attention projections
        self.q_proj = nn.Linear(node_dim, hidden_dim)
        self.k_proj = nn.Linear(node_dim, hidden_dim)
        self.v_proj = nn.Linear(node_dim, hidden_dim)
        
        # Global context projection
        self.global_proj = nn.Linear(global_dim, hidden_dim)
        
        # Edge feature projection
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, 1)
        
        self.scale = self.head_dim ** -0.5
        self.dropout = nn.Dropout(0.1)
        
    def forward(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        candidate_edges: List[CandidateEdge]
    ) -> torch.Tensor:
        """Multi-head attention policy forward pass."""
        if not candidate_edges:
            batch_size = graph_embedding.size(0)
            return torch.zeros(batch_size, 0, device=graph_embedding.device)
        
        batch_size = graph_embedding.size(0)
        num_edges = len(candidate_edges)
        
        # Get global context
        global_ctx = self.global_proj(graph_embedding)  # [batch, hidden]
        if batch_size == 1:
            global_ctx = global_ctx.squeeze(0)  # [hidden]
        
        edge_scores = []
        
        for edge in candidate_edges:
            # Source and destination nodes
            src_emb = node_embeddings[edge.src_idx]
            dst_emb = node_embeddings[edge.dst_idx]
            edge_attr = edge.edge_attr
            
            # Queries from source, keys from destination
            q = self.q_proj(src_emb).view(self.num_heads, self.head_dim)
            k = self.k_proj(dst_emb).view(self.num_heads, self.head_dim)
            v = self.v_proj(dst_emb).view(self.num_heads, self.head_dim)
            
            # Attention score
            attn = torch.sum(q * k, dim=-1) * self.scale  # [num_heads]
            attn = F.softmax(attn, dim=0)
            
            # Attended value
            attended = torch.sum(attn.unsqueeze(-1) * v, dim=0)  # [head_dim]
            
            # Add global context and edge features
            edge_ctx = self.edge_proj(edge_attr)  # [hidden]
            combined = attended + global_ctx + edge_ctx  # Broadcasting
            
            # Final score
            score = self.out_proj(combined)  # [1]
            edge_scores.append(score)
        
        # Stack scores
        logits = torch.stack(edge_scores, dim=0)  # [num_edges]
        logits = logits.unsqueeze(0)  # [1, num_edges]
        
        return logits

class HierarchicalPolicyHead(nn.Module):
    """Hierarchical policy head that first selects piece type, then destination."""
    
    def __init__(
        self,
        node_dim: int = 192,
        global_dim: int = 384,
        edge_dim: int = 26,
        num_pieces: int = 5
    ):
        super().__init__()
        
        self.num_pieces = num_pieces
        
        # Piece type selection head
        self.piece_head = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_pieces)
        )
        
        # Destination selection head (conditioned on piece type)
        self.dest_head = PolicyHead(node_dim, global_dim, edge_dim)
        
    def forward(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        candidate_edges: List[CandidateEdge]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hierarchical policy forward pass.
        
        Returns:
            piece_logits: [batch, num_pieces] piece type probabilities
            edge_logits: [batch, num_edges] edge probabilities
        """
        # Piece type logits
        piece_logits = self.piece_head(graph_embedding)
        
        # Edge logits
        edge_logits = self.dest_head(node_embeddings, graph_embedding, candidate_edges)
        
        return piece_logits, edge_logits

def compute_policy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Compute policy loss with optional masking.
    
    Args:
        logits: [batch, num_actions] unnormalized logits
        targets: [batch, num_actions] target probabilities (π from MCTS)
        mask: [batch, num_actions] optional mask for legal actions
        
    Returns:
        loss: Scalar cross-entropy loss
    """
    if mask is not None:
        # Mask illegal actions with large negative values
        logits = logits.masked_fill(~mask, -1e9)
    
    # Compute log probabilities
    log_probs = F.log_softmax(logits, dim=-1)
    
    # Cross-entropy with target distribution
    loss = -torch.sum(targets * log_probs, dim=-1)
    
    return loss.mean()