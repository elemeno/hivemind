#!/usr/bin/env python
"""Benchmark script to measure performance on M4 Max."""
import sys
sys.path.append('.')

import time
import torch
import numpy as np
from typing import Dict, List
import multiprocessing as mp

from hive.types import GameState
from hive.rules.movegen import generate_moves
from hive.graph.builder import build_graph
from hive.nn.fast_model import create_fast_model
from hive.utils import get_device, get_device_info, Timer, profile_memory

def benchmark_move_generation(iterations: int = 10000) -> Dict:
    """Benchmark move generation speed."""
    state = GameState.initial()
    
    # Warm up
    for _ in range(100):
        moves = generate_moves(state)
    
    # Benchmark
    start = time.perf_counter()
    total_moves = 0
    
    for _ in range(iterations):
        moves = generate_moves(state)
        total_moves += len(moves)
    
    elapsed = time.perf_counter() - start
    
    return {
        "iterations": iterations,
        "total_time_ms": elapsed * 1000,
        "positions_per_second": iterations / elapsed,
        "avg_moves_per_position": total_moves / iterations,
        "time_per_position_us": (elapsed / iterations) * 1_000_000
    }

def benchmark_graph_building(iterations: int = 1000) -> Dict:
    """Benchmark graph construction speed."""
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)],
        (0, 1): [Bug(Color.WHITE, Piece.SPIDER)]
    }
    
    # Warm up
    for _ in range(10):
        graph_data = build_graph(state)
    
    # Benchmark
    start = time.perf_counter()
    
    for _ in range(iterations):
        graph_data = build_graph(state)
    
    elapsed = time.perf_counter() - start
    
    return {
        "iterations": iterations,
        "total_time_ms": elapsed * 1000,
        "graphs_per_second": iterations / elapsed,
        "time_per_graph_ms": (elapsed / iterations) * 1000
    }

def benchmark_neural_network(batch_sizes: List[int] = [1, 4, 8, 16]) -> Dict:
    """Benchmark neural network inference at different batch sizes."""
    from hive.types import Bug, Color, Piece
    
    # Create test state
    state = GameState.initial()
    state.board = {
        (0, 0): [Bug(Color.WHITE, Piece.QUEEN)],
        (1, 0): [Bug(Color.BLACK, Piece.ANT)]
    }
    
    # Build graph
    graph_data = build_graph(state)
    
    # Create model
    device = get_device()
    model = create_fast_model({
        'node_dim': 16,
        'hidden_dim': 128,
        'gnn_layers': 3
    })
    model = model.to(device)
    model.eval()
    
    results = {}
    
    for batch_size in batch_sizes:
        # Create batched input
        x = graph_data.board_data.x.to(device)
        edge_index = graph_data.board_data.edge_index.to(device)
        global_features = graph_data.global_features.to(device)
        
        # Replicate for batch
        if batch_size > 1:
            x = x.repeat(batch_size, 1)
            global_features = global_features.repeat(batch_size, 1)
        
        # Warm up
        with torch.no_grad():
            for _ in range(10):
                values, _ = model(
                    graph_data.board_data.to(device),
                    global_features.unsqueeze(0) if batch_size == 1 else global_features,
                    None
                )
        
        # Benchmark
        iterations = 100
        start = time.perf_counter()
        
        with torch.no_grad():
            for _ in range(iterations):
                values, _ = model(
                    graph_data.board_data.to(device),
                    global_features.unsqueeze(0) if batch_size == 1 else global_features,
                    None
                )
                
                # Synchronize for accurate timing on MPS
                if device.type == "mps":
                    torch.mps.synchronize()
        
        elapsed = time.perf_counter() - start
        
        results[f"batch_{batch_size}"] = {
            "batch_size": batch_size,
            "iterations": iterations,
            "total_time_ms": elapsed * 1000,
            "inferences_per_second": (iterations * batch_size) / elapsed,
            "ms_per_inference": (elapsed / (iterations * batch_size)) * 1000
        }
    
    return results

def benchmark_mcts(simulations: int = 100) -> Dict:
    """Benchmark MCTS performance."""
    from hive.mcts.mcts import MCTS, MCTSConfig
    
    # Create model
    device = get_device()
    model = create_fast_model({
        'node_dim': 16,
        'hidden_dim': 128,
        'gnn_layers': 3
    })
    model = model.to(device)
    
    # MCTS config
    config = MCTSConfig(sims=simulations, add_noise=False)
    
    # Create MCTS
    mcts = MCTS(model, config)
    
    # Test state
    state = GameState.initial()
    
    # Benchmark
    start = time.perf_counter()
    root = mcts.search(state)
    elapsed = time.perf_counter() - start
    
    # Get statistics
    total_visits = sum(stats.visits for stats in root.stats.values())
    
    return {
        "simulations": simulations,
        "total_time_ms": elapsed * 1000,
        "simulations_per_second": simulations / elapsed,
        "ms_per_simulation": (elapsed / simulations) * 1000,
        "actual_visits": total_visits,
        "cache_size": len(mcts.eval_cache)
    }

def benchmark_parallel_generation() -> Dict:
    """Benchmark parallel self-play generation."""
    from hive.train.parallel_selfplay import generate_game_worker, worker_init
    
    # Initialize worker
    model_path = "checkpoints/initial.pt"
    config = {
        'model': {'node_dim': 16, 'hidden_dim': 128, 'gnn_layers': 3},
        'mcts_sims': 50,
        'temp_moves': 20,
        'resign_threshold': -0.9
    }
    
    try:
        worker_init(model_path, config)
    except:
        print("Warning: Could not load model, using random weights")
        return {}
    
    # Benchmark single game generation
    start = time.perf_counter()
    result = generate_game_worker(0, max_moves=50)
    elapsed = time.perf_counter() - start
    
    return {
        "game_length": result['length'],
        "generation_time_ms": elapsed * 1000,
        "moves_per_second": result['length'] / elapsed
    }

def main():
    """Run all benchmarks."""
    print("=" * 60)
    print("HiveMind Performance Benchmark on M4 Max")
    print("=" * 60)
    
    # System info
    device_info = get_device_info()
    print("\n📱 Device Information:")
    for key, value in device_info.items():
        print(f"  {key}: {value}")
    
    # CPU info
    print(f"\n💻 CPU Cores: {mp.cpu_count()}")
    print(f"  Performance cores (estimated): {mp.cpu_count() // 2}")
    
    # Move generation benchmark
    print("\n🎯 Move Generation Benchmark:")
    move_bench = benchmark_move_generation(10000)
    print(f"  Positions/sec: {move_bench['positions_per_second']:.0f}")
    print(f"  Time per position: {move_bench['time_per_position_us']:.2f} μs")
    print(f"  Avg moves: {move_bench['avg_moves_per_position']:.1f}")
    
    # Graph building benchmark
    print("\n🔨 Graph Building Benchmark:")
    graph_bench = benchmark_graph_building(1000)
    print(f"  Graphs/sec: {graph_bench['graphs_per_second']:.0f}")
    print(f"  Time per graph: {graph_bench['time_per_graph_ms']:.2f} ms")
    
    # Neural network benchmark
    print("\n🧠 Neural Network Inference:")
    nn_bench = benchmark_neural_network([1, 4, 8, 16])
    for batch_name, stats in nn_bench.items():
        print(f"  Batch {stats['batch_size']}:")
        print(f"    Inferences/sec: {stats['inferences_per_second']:.0f}")
        print(f"    ms/inference: {stats['ms_per_inference']:.3f}")
    
    # MCTS benchmark
    print("\n🌲 MCTS Benchmark (100 simulations):")
    mcts_bench = benchmark_mcts(100)
    print(f"  Simulations/sec: {mcts_bench['simulations_per_second']:.0f}")
    print(f"  ms/simulation: {mcts_bench['ms_per_simulation']:.2f}")
    print(f"  Cache size: {mcts_bench['cache_size']}")
    
    # Memory profiling
    print("\n💾 Memory Usage:")
    memory = profile_memory()
    print(f"  Current: {memory.get('current_gb', 0):.2f} GB")
    if 'peak_gb' in memory:
        print(f"  Peak: {memory['peak_gb']:.2f} GB")
    print(f"  Device: {memory['device']}")
    
    # Overall performance score
    print("\n🏆 Performance Summary:")
    print(f"  Move generation: {move_bench['positions_per_second']:.0f} pos/s")
    print(f"  Neural network: {nn_bench['batch_1']['inferences_per_second']:.0f} inf/s")
    print(f"  MCTS: {mcts_bench['simulations_per_second']:.0f} sims/s")
    
    # Estimate self-play speed
    moves_per_game = 100
    mcts_sims = 400
    est_time_per_game = moves_per_game * mcts_sims / mcts_bench['simulations_per_second']
    est_games_per_hour = 3600 / est_time_per_game
    
    print(f"\n📊 Estimated Self-Play Performance:")
    print(f"  Time per game (400 sims): {est_time_per_game:.1f} seconds")
    print(f"  Games per hour: {est_games_per_hour:.0f}")
    print(f"  With 8 workers: {est_games_per_hour * 8:.0f} games/hour")
    
    print("\n✅ Benchmark complete!")

if __name__ == "__main__":
    main()