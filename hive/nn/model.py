"""Neural network models for Hive AI."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Tuple, Optional, List

from hive.graph.builder import GraphData, CandidateEdge

class HiveGNN(nn.Module):
    """Graph Neural Network backbone for Hive position evaluation."""
    
    def __init__(
        self,
        input_dim: int = 24,
        hidden_dim: int = 192,
        num_layers: int = 5,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # GNN layers with residual connections
        self.gnn_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.gnn_layers.append(
                GCNConv(hidden_dim, hidden_dim)
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        # Global pooling for graph-level representation
        self.global_pool_type = "mean_max"  # Combine mean and max pooling
        
    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through GNN.
        
        Args:
            data: PyTorch Geometric Data object
            
        Returns:
            node_embeddings: [num_nodes, hidden_dim]
            graph_embedding: [batch_size, hidden_dim * 2] (mean + max pool)
        """
        x, edge_index = data.x, data.edge_index
        batch = getattr(data, 'batch', None)
        
        # Input projection
        h = self.input_proj(x)
        h = F.relu(h)
        
        # GNN layers with residuals
        for i, (gnn_layer, layer_norm) in enumerate(zip(self.gnn_layers, self.layer_norms)):
            h_in = h
            
            # GNN convolution
            h = gnn_layer(h, edge_index)
            h = F.relu(h)
            h = self.dropout(h)
            
            # Layer norm
            h = layer_norm(h)
            
            # Residual connection (skip first layer)
            if i > 0:
                h = h + h_in
        
        # Global pooling
        if batch is None:
            # Single graph
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        
        # Combine mean and max pooling
        mean_pool = global_mean_pool(h, batch)
        max_pool = global_max_pool(h, batch)
        graph_embedding = torch.cat([mean_pool, max_pool], dim=-1)
        
        return h, graph_embedding

class ValueHead(nn.Module):
    """Value estimation head."""
    
    def __init__(
        self,
        graph_dim: int = 384,  # 192 * 2 from mean+max pool
        global_dim: int = 17,
        hidden_dim: int = 256
    ):
        super().__init__()
        
        input_dim = graph_dim + global_dim
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()  # Output in (-1, 1)
        )
        
        # Xavier initialization
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, graph_emb: torch.Tensor, global_features: torch.Tensor) -> torch.Tensor:
        """Forward pass for value estimation.
        
        Args:
            graph_emb: [batch_size, graph_dim] from GNN
            global_features: [batch_size, global_dim] global state features
            
        Returns:
            values: [batch_size, 1] value estimates in (-1, 1)
        """
        x = torch.cat([graph_emb, global_features], dim=-1)
        return self.net(x)

class HiveNet(nn.Module):
    """Complete Hive neural network with GNN backbone and heads."""
    
    def __init__(
        self,
        node_dim: int = 24,
        hidden_dim: int = 192,
        gnn_layers: int = 5,
        edge_dim: int = 26,
        global_dim: int = 17
    ):
        super().__init__()
        
        self.backbone = HiveGNN(
            input_dim=node_dim,
            hidden_dim=hidden_dim,
            num_layers=gnn_layers
        )
        
        self.value_head = ValueHead(
            graph_dim=hidden_dim * 2,  # mean + max pooling
            global_dim=global_dim
        )
        
        # Import policy head from heads.py
        from hive.nn.heads import PolicyHead
        self.policy_head = PolicyHead(
            node_dim=hidden_dim,
            global_dim=hidden_dim * 2,
            edge_dim=edge_dim
        )
    
    def forward(
        self,
        graph_data: Data,
        global_features: torch.Tensor,
        candidate_edges: Optional[List[CandidateEdge]] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass through complete network.
        
        Args:
            graph_data: Board adjacency graph
            global_features: Global state features
            candidate_edges: Candidate move edges for policy
            
        Returns:
            values: [batch_size, 1] position values
            policy_logits: [batch_size, num_candidates] or None if no candidates
        """
        # GNN backbone
        node_embeddings, graph_embedding = self.backbone(graph_data)
        
        # Value head
        values = self.value_head(graph_embedding, global_features)
        
        # Policy head (if candidate edges provided)
        if candidate_edges is not None:
            policy_logits = self.policy_head(
                node_embeddings, 
                graph_embedding, 
                candidate_edges
            )
        else:
            policy_logits = None
        
        return values, policy_logits

def create_model(config: dict) -> HiveNet:
    """Create model from configuration."""
    return HiveNet(
        node_dim=config.get('node_dim', 24),
        hidden_dim=config.get('hidden_dim', 192),
        gnn_layers=config.get('gnn_layers', 5),
        edge_dim=config.get('edge_dim', 26),
        global_dim=config.get('global_dim', 17)
    )

# Model initialization helpers
def init_weights(module):
    """Initialize model weights."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_summary(model: nn.Module) -> str:
    """Generate model summary string."""
    total_params = count_parameters(model)
    
    summary = []
    summary.append(f"Model: {model.__class__.__name__}")
    summary.append(f"Total parameters: {total_params:,}")
    
    if hasattr(model, 'backbone'):
        backbone_params = count_parameters(model.backbone)
        summary.append(f"Backbone parameters: {backbone_params:,}")
    
    if hasattr(model, 'value_head'):
        value_params = count_parameters(model.value_head)
        summary.append(f"Value head parameters: {value_params:,}")
    
    if hasattr(model, 'policy_head'):
        policy_params = count_parameters(model.policy_head)
        summary.append(f"Policy head parameters: {policy_params:,}")
    
    return "\n".join(summary)