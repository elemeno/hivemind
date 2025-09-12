"""Create an initial untrained model checkpoint."""
import torch
import sys
sys.path.append('.')

from hive.nn.model import create_model

# Create model with default configuration
config = {
    'node_dim': 24,
    'hidden_dim': 192,
    'gnn_layers': 5,
    'edge_dim': 26,
    'global_dim': 17
}

model = create_model(config)

# Save initial checkpoint
checkpoint = {
    'step': 0,
    'model_state_dict': model.state_dict(),
    'config': config,
    'best_val_loss': float('inf'),
    'steps_without_improvement': 0
}

# Create checkpoints directory
import os
os.makedirs('checkpoints', exist_ok=True)

# Save as initial model
torch.save(checkpoint, 'checkpoints/initial.pt')
torch.save(checkpoint, 'checkpoints/best.pt')
torch.save(checkpoint, 'checkpoints/latest.pt')

print("Created initial model checkpoints:")
print("  - checkpoints/initial.pt")
print("  - checkpoints/best.pt")
print("  - checkpoints/latest.pt")
print("\nYou can now run self-play with: poetry run hive selfplay --games 10 --sims 50")