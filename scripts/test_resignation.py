#!/usr/bin/env python3
"""Test script to compare game lengths with and without resignation."""

import torch
from hive.train.selfplay import SelfPlayGenerator, SelfPlayConfig
from hive.nn.model import create_model
import time

def test_resignation_settings():
    """Test different resignation settings and compare game lengths."""
    
    # Create a simple model (we'll use random weights)
    model_config = {
        'node_dim': 24,
        'hidden_dim': 192,
        'gnn_layers': 5,
        'edge_dim': 26,
        'global_dim': 17
    }
    model = create_model(model_config)
    model.eval()
    
    # Test configs
    configs = [
        ("Resignation Disabled", SelfPlayConfig(
            games=5,
            mcts_sims=50,  # Reduced for testing
            disable_resignation=True,
            max_moves=50,
            output_dir="test_no_resign"
        )),
        ("Resignation Enabled (Conservative)", SelfPlayConfig(
            games=5,
            mcts_sims=50,
            disable_resignation=False,
            resign_threshold=-0.95,
            resign_moves=10,
            max_moves=50,
            output_dir="test_conservative_resign"
        )),
        ("Resignation Enabled (Aggressive)", SelfPlayConfig(
            games=5,
            mcts_sims=50,
            disable_resignation=False,
            resign_threshold=-0.9,
            resign_moves=5,
            max_moves=50,
            output_dir="test_aggressive_resign"
        ))
    ]
    
    results = {}
    
    for name, config in configs:
        print(f"\n=== Testing: {name} ===")
        generator = SelfPlayGenerator(model, config)
        
        start_time = time.time()
        games = generator.generate_games()
        duration = time.time() - start_time
        
        # Analyze results
        game_lengths = [len(game.positions) for game in games]
        resignations = sum(1 for game in games if game.white_resigned or game.black_resigned)
        
        results[name] = {
            'avg_length': sum(game_lengths) / len(game_lengths),
            'min_length': min(game_lengths),
            'max_length': max(game_lengths),
            'total_positions': sum(game_lengths),
            'resignations': resignations,
            'duration': duration
        }
        
        print(f"Average game length: {results[name]['avg_length']:.1f}")
        print(f"Min/Max length: {results[name]['min_length']}/{results[name]['max_length']}")
        print(f"Total positions: {results[name]['total_positions']}")
        print(f"Resignations: {results[name]['resignations']}/{len(games)}")
        print(f"Duration: {duration:.1f}s")
    
    # Compare results
    print(f"\n=== Comparison ===")
    for name, stats in results.items():
        print(f"{name:30}: Avg={stats['avg_length']:4.1f}, Resign={stats['resignations']}/5")

if __name__ == "__main__":
    test_resignation_settings()