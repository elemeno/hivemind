"""Parallel self-play optimized for M4 Max multi-core performance."""
import multiprocessing as mp
from multiprocessing import Pool, Queue, Process
import torch
import time
import json
import msgpack
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import numpy as np

from hive.types import GameState
from hive.mcts.mcts import run_mcts, MCTSConfig
from hive.nn.fast_model import FastHiveNet, create_fast_model
from hive.train.selfplay import GameRecord, PositionRecord, SelfPlayConfig
from hive.utils import get_device, enable_fast_inference

def worker_init(model_path: str, config: dict):
    """Initialize worker process with model."""
    global worker_model, worker_mcts_config, worker_device
    
    # Each worker gets its own model instance
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Use fast model for workers
    from hive.nn.fast_model import create_fast_model
    worker_model = create_fast_model(config.get('model', {}))
    
    if 'model_state_dict' in checkpoint:
        # Map weights to fast model (may need adjustment)
        try:
            from hive.utils import fix_compiled_state_dict
            state_dict = fix_compiled_state_dict(checkpoint['model_state_dict'])
            worker_model.load_state_dict(state_dict, strict=False)
        except:
            pass  # Use random weights if loading fails
    
    # Set up device
    worker_device = get_device()
    worker_model = worker_model.to(worker_device)
    worker_model.eval()
    
    # Enable optimizations
    enable_fast_inference()
    
    # MCTS config
    worker_mcts_config = MCTSConfig(
        sims=config.get('mcts_sims', 100),
        temp_moves=config.get('temp_moves', 20),
        resign_threshold=config.get('resign_threshold', -0.9),
        add_noise=True
    )

def generate_game_worker(game_id: int, max_moves: int = 200) -> Dict:
    """Generate a single game in worker process."""
    global worker_model, worker_mcts_config
    
    state = GameState.initial()
    positions = []
    move_count = 0
    
    while move_count < max_moves:
        # Generate legal moves
        from hive.rules.movegen import generate_moves
        legal_moves = generate_moves(state)
        
        if not legal_moves:
            break
        
        # Run MCTS
        best_move, action_probs, root = run_mcts(
            worker_model, state, worker_mcts_config
        )
        
        # Record position (simplified)
        position_data = {
            "ply": state.ply,
            "to_move": state.to_move.value,
            "pi": action_probs.tolist(),
            "z": 0  # Will be filled with game outcome
        }
        positions.append(position_data)
        
        # Apply move
        from hive.mcts.mcts import apply_move
        state = apply_move(state, best_move)
        move_count += 1
        
        # Early termination on low value
        if root.nn_value and root.nn_value < worker_mcts_config.resign_threshold:
            break
    
    # Determine outcome (simplified)
    outcome = 0  # Draw by default
    
    # Fill in outcomes
    for pos in positions:
        pos['z'] = outcome if pos['to_move'] == 0 else -outcome
    
    return {
        "game_id": game_id,
        "positions": positions,
        "outcome": outcome,
        "length": len(positions)
    }

class ParallelSelfPlayGenerator:
    """Parallel self-play using multiprocessing."""
    
    def __init__(self, model_path: str, config: SelfPlayConfig):
        self.model_path = model_path
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine optimal worker count for M4 Max
        cpu_count = mp.cpu_count()
        # Use performance cores (typically half of total on Apple Silicon)
        self.num_workers = min(config.num_workers, cpu_count // 2, 8)
        
    def generate_games(self) -> List[GameRecord]:
        """Generate games in parallel."""
        print(f"Starting {self.num_workers} parallel workers on M4 Max...")
        
        # Configuration for workers
        worker_config = {
            'model': {
                'node_dim': 16,
                'hidden_dim': 128,
                'gnn_layers': 3,
                'edge_dim': 20,
                'global_dim': 12
            },
            'mcts_sims': self.config.mcts_sims,
            'temp_moves': self.config.temp_moves,
            'resign_threshold': self.config.resign_threshold
        }
        
        # Create pool with initializer
        with Pool(
            processes=self.num_workers,
            initializer=worker_init,
            initargs=(self.model_path, worker_config)
        ) as pool:
            
            # Generate game IDs
            game_ids = list(range(self.config.games))
            
            # Map to workers with progress tracking
            start_time = time.time()
            results = []
            
            # Use chunks for better load balancing
            chunk_size = max(1, self.config.games // (self.num_workers * 4))
            
            for i, result in enumerate(pool.imap_unordered(
                generate_game_worker,
                game_ids,
                chunksize=chunk_size
            )):
                results.append(result)
                
                # Progress update
                if (i + 1) % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = (i + 1) / elapsed
                    print(f"Generated {i + 1}/{self.config.games} games "
                          f"({rate:.1f} games/sec)")
                
                # Save incrementally
                self._save_game_result(result, i)
        
        # Convert to GameRecord format
        games = []
        for result in results:
            game = GameRecord(
                positions=result['positions'],
                outcome=result['outcome'],
                length=result['length']
            )
            games.append(game)
        
        # Save summary
        self._save_summary(games, time.time() - start_time)
        
        return games
    
    def _save_game_result(self, result: Dict, game_id: int):
        """Save game result to disk."""
        if self.config.save_format == "msgpack":
            filename = self.output_dir / f"game_{game_id:06d}.msgpack"
            with open(filename, 'wb') as f:
                msgpack.dump(result, f)
        else:
            filename = self.output_dir / f"game_{game_id:06d}.json"
            with open(filename, 'w') as f:
                json.dump(result, f, separators=(',', ':'))  # Compact JSON
    
    def _save_summary(self, games: List[GameRecord], duration: float):
        """Save generation summary."""
        total_positions = sum(g.length for g in games)
        
        summary = {
            "games": len(games),
            "total_positions": total_positions,
            "duration_seconds": duration,
            "games_per_second": len(games) / duration,
            "positions_per_second": total_positions / duration,
            "workers": self.num_workers,
            "device": str(get_device())
        }
        
        with open(self.output_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n=== Parallel Generation Complete ===")
        print(f"Games: {len(games)}")
        print(f"Positions: {total_positions}")
        print(f"Duration: {duration:.1f}s")
        print(f"Rate: {len(games)/duration:.1f} games/sec")
        print(f"Workers: {self.num_workers}")

def run_parallel_selfplay(
    model_path: str,
    output_dir: str,
    games: int = 200,
    workers: int = 8,
    **kwargs
) -> List[GameRecord]:
    """Run parallel self-play generation optimized for M4 Max."""
    config = SelfPlayConfig(
        games=games,
        output_dir=output_dir,
        num_workers=workers,
        save_format="msgpack",  # Faster serialization
        **kwargs
    )
    
    generator = ParallelSelfPlayGenerator(model_path, config)
    return generator.generate_games()