#!/usr/bin/env python
"""Create fast model optimized for M4 Max."""
import sys
sys.path.append('.')

import os
import torch
from hive.nn.fast_model import create_fast_model

def main():
    print("Creating M4 Max optimized model...")
    
    # Create optimized configuration
    config = {
        'node_dim': 16,    # Reduced from 24
        'hidden_dim': 128, # Reduced from 192  
        'gnn_layers': 3,   # Reduced from 5
        'edge_dim': 20,    # Reduced from 26
        'global_dim': 12   # Reduced from 17
    }
    
    # Create model
    model = create_fast_model(config)
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Configuration: {config}")
    
    # Create checkpoints directory
    os.makedirs('checkpoints', exist_ok=True)
    
    # Save checkpoint
    checkpoint = {
        'step': 0,
        'model_state_dict': model.state_dict(),
        'config': config,
        'best_val_loss': float('inf'),
        'steps_without_improvement': 0,
        'model_type': 'fast'
    }
    
    # Save multiple copies
    torch.save(checkpoint, 'checkpoints/fast_initial.pt')
    torch.save(checkpoint, 'checkpoints/fast_best.pt')
    torch.save(checkpoint, 'checkpoints/fast_latest.pt')
    
    print("Created fast model checkpoints:")
    print("  - checkpoints/fast_initial.pt")
    print("  - checkpoints/fast_best.pt") 
    print("  - checkpoints/fast_latest.pt")
    print("\nNow you can run:")
    print("  poetry run hive benchmark")
    print("  poetry run hive selfplay --fast --workers 8 --games 10 --sims 100 --model checkpoints/fast_initial.pt")
    
if __name__ == "__main__":
    main()