"""Lightweight neural network optimized for M4 Max inference speed."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data
from typing import Tuple, Optional, List

from hive.graph.builder import GraphData, CandidateEdge

class FastHiveGNN(nn.Module):
    """Lightweight GNN optimized for fast inference on M4 Max."""
    
    def __init__(
        self,
        input_dim: int = 16,  # Reduced from 24
        hidden_dim: int = 128,  # Reduced from 192
        num_layers: int = 3,    # Reduced from 5
        dropout: float = 0.05   # Less dropout for speed
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Simpler architecture for speed
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Fewer GNN layers
        self.gnn_layers = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim, cached=True, add_self_loops=True)
            for _ in range(num_layers)
        ])
        
        # Skip layer norms for speed
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optimized forward pass."""
        x, edge_index = data.x, data.edge_index
        batch = getattr(data, 'batch', torch.zeros(x.size(0), dtype=torch.long, device=x.device))
        
        # Input projection
        h = self.input_proj(x)
        h = self.activation(h)
        
        # GNN layers (no residuals for speed)
        for gnn_layer in self.gnn_layers:
            h = gnn_layer(h, edge_index)
            h = self.activation(h)
            h = self.dropout(h)
        
        # Single pooling for speed
        graph_embedding = global_mean_pool(h, batch)
        
        return h, graph_embedding

class FastPolicyHead(nn.Module):
    """Lightweight policy head for fast inference."""
    
    def __init__(
        self,
        node_dim: int = 128,
        global_dim: int = 128,
        edge_dim: int = 20,  # Reduced
        hidden_dim: int = 128  # Reduced
    ):
        super().__init__()
        
        # Single layer MLP for speed
        input_dim = node_dim * 2 + global_dim + edge_dim
        self.edge_scorer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(
        self,
        node_embeddings: torch.Tensor,
        graph_embedding: torch.Tensor,
        candidate_edges: List[CandidateEdge]
    ) -> torch.Tensor:
        """Fast policy computation."""
        if not candidate_edges:
            return torch.zeros(1, 0, device=node_embeddings.device)
        
        # Vectorized edge feature computation
        edge_features = []
        for edge in candidate_edges:
            src_emb = node_embeddings[edge.src_idx]
            dst_emb = node_embeddings[edge.dst_idx]
            global_emb = graph_embedding.squeeze(0) if graph_embedding.dim() > 1 else graph_embedding
            
            edge_feat = torch.cat([src_emb, dst_emb, global_emb, edge.edge_attr], dim=0)
            edge_features.append(edge_feat)
        
        # Batch computation
        edge_features = torch.stack(edge_features, dim=0)
        logits = self.edge_scorer(edge_features).squeeze(-1)
        
        return logits.unsqueeze(0)

class FastValueHead(nn.Module):
    """Lightweight value head."""
    
    def __init__(self, graph_dim: int = 128, global_dim: int = 12):
        super().__init__()
        
        # Simple MLP
        self.net = nn.Sequential(
            nn.Linear(graph_dim + global_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh()
        )
    
    def forward(self, graph_emb: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        x = torch.cat([graph_emb, global_features], dim=-1)
        return self.net(x)

class FastHiveNet(nn.Module):
    """Complete fast Hive network optimized for M4 Max."""
    
    def __init__(
        self,
        node_dim: int = 16,
        hidden_dim: int = 128,
        gnn_layers: int = 3,
        edge_dim: int = 20,
        global_dim: int = 12
    ):
        super().__init__()
        
        self.backbone = FastHiveGNN(
            input_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=gnn_layers
        )
        
        self.value_head = FastValueHead(
            graph_dim=hidden_dim,
            global_dim=global_dim
        )
        
        self.policy_head = FastPolicyHead(
            node_dim=hidden_dim,
            global_dim=hidden_dim,
            edge_dim=edge_dim
        )
        
        # Initialize for fast inference
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
    
    @torch.jit.export
    def forward(
        self,
        graph_data: Data,
        global_features: torch.Tensor,
        candidate_edges: Optional[List[CandidateEdge]] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Optimized forward pass with JIT support."""
        # GNN backbone
        node_embeddings, graph_embedding = self.backbone(graph_data)
        
        # Value head
        values = self.value_head(graph_embedding, global_features)
        
        # Policy head
        if candidate_edges is not None:
            policy_logits = self.policy_head(
                node_embeddings,
                graph_embedding,
                candidate_edges
            )
        else:
            policy_logits = None
        
        return values, policy_logits

def create_fast_model(config: dict) -> FastHiveNet:
    """Create optimized model from configuration."""
    model = FastHiveNet(
        node_dim=config.get('node_dim', 16),
        hidden_dim=config.get('hidden_dim', 128),
        gnn_layers=config.get('gnn_layers', 3),
        edge_dim=config.get('edge_dim', 20),
        global_dim=config.get('global_dim', 12)
    )
    
    # Optimize for inference
    model.eval()
    
    # Try to compile with PyTorch 2.0
    if hasattr(torch, 'compile'):
        model = torch.compile(model, mode="reduce-overhead", backend="inductor")
    
    return model