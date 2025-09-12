"""Self-play data generation for training."""
import json
import msgpack
import time
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import torch
import numpy as np

from hive.types import GameState, Move, Color, Piece, MoveKind
from hive.mcts.mcts import run_mcts, MCTSConfig
from hive.nn.model import HiveNet
from hive.rules.hashing import hash_state
from hive.rules.movegen import generate_moves
from hive.rules.board import get_occupied_hexes, check_win_condition

@dataclass
class SelfPlayConfig:
    """Configuration for self-play generation."""
    games: int = 200
    max_moves: int = 200
    mcts_sims: int = 400
    temp_moves: int = 20
    resign_threshold: float = -0.95
    resign_moves: int = 10
    output_dir: str = "selfplay_data"
    save_format: str = "json"  # "json" or "msgpack"
    disable_resignation: bool = False  # Disable resignation during bootstrap training
    
    # Parallel processing
    num_workers: int = 1
    
    # Model path for loading
    model_path: Optional[str] = None

@dataclass
class GameRecord:
    """Record of a single self-play game."""
    positions: List[Dict[str, Any]]
    outcome: int  # 1 for white win, -1 for black win, 0 for draw
    length: int
    white_resigned: bool = False
    black_resigned: bool = False

@dataclass
class PositionRecord:
    """Record of a single position for training."""
    state_key: str
    ply: int
    to_move: int
    board: Dict[str, List[List[str]]]
    reserves: Dict[str, int] 
    queen_placed: Dict[str, bool]
    legal_moves: List[Dict[str, Any]]
    pi: List[float]  # MCTS visit probabilities
    z: int  # Game outcome from this player's POV

class SelfPlayWorker:
    """Worker for generating self-play games."""
    
    def __init__(self, model: HiveNet, config: SelfPlayConfig):
        self.model = model
        self.config = config
        self.mcts_config = MCTSConfig(
            sims=config.mcts_sims,
            temp_moves=config.temp_moves,
            resign_threshold=config.resign_threshold
        )
    
    def generate_game(self, game_id: int) -> GameRecord:
        """Generate a single self-play game."""
        state = GameState.initial()
        positions = []
        move_count = 0
        
        # Track consecutive low values for resign detection
        consecutive_low_values = {Color.WHITE: 0, Color.BLACK: 0}
        
        while move_count < self.config.max_moves:
            # Check for immediate win condition
            winner = check_win_condition(state.board)
            if winner is not None:
                # Game ended by queen being surrounded
                outcome = 1 if winner == Color.WHITE else -1
                # Fill in outcomes for all positions
                for i, pos_data in enumerate(positions):
                    pos_record = PositionRecord(**pos_data)
                    if pos_record.to_move == 0:  # White
                        pos_record.z = outcome
                    else:  # Black
                        pos_record.z = -outcome
                    positions[i] = asdict(pos_record)
                
                return GameRecord(
                    positions=positions,
                    outcome=outcome,
                    length=len(positions),
                    white_resigned=False,
                    black_resigned=False
                )
            
            # Check for game end conditions
            legal_moves = generate_moves(state)
            if not legal_moves:
                # No legal moves - game over (stalemate/draw)
                break
            
            # Run MCTS
            best_move, action_probs, root = run_mcts(
                self.model, state, self.mcts_config
            )
            
            # Check for resignation (only if not disabled)
            if not self.config.disable_resignation:
                should_resign = root.nn_value < self.config.resign_threshold
                if should_resign:
                    consecutive_low_values[state.to_move] += 1
                    if consecutive_low_values[state.to_move] >= self.config.resign_moves:
                        # Player resigns
                        outcome = -1 if state.to_move == Color.WHITE else 1
                        white_resigned = state.to_move == Color.WHITE
                        black_resigned = state.to_move == Color.BLACK
                        
                        return GameRecord(
                            positions=positions,
                            outcome=outcome,
                            length=len(positions),
                            white_resigned=white_resigned,
                            black_resigned=black_resigned
                        )
                else:
                    consecutive_low_values[state.to_move] = 0
            
            # Record position
            position_record = self._create_position_record(
                state, legal_moves, action_probs, 0  # outcome filled later
            )
            positions.append(position_record)
            
            # Make move
            state = self._apply_move(state, best_move)
            move_count += 1
        
        # Game ended naturally - determine outcome
        outcome = self._determine_outcome(state)
        
        # Fill in outcomes for all positions
        for i, pos_data in enumerate(positions):
            pos_record = PositionRecord(**pos_data)
            # Outcome from perspective of player to move
            if pos_record.to_move == 0:  # White
                pos_record.z = outcome
            else:  # Black
                pos_record.z = -outcome
            positions[i] = asdict(pos_record)
        
        return GameRecord(
            positions=positions,
            outcome=outcome,
            length=len(positions),
            white_resigned=False,
            black_resigned=False
        )
    
    def _create_position_record(
        self,
        state: GameState,
        legal_moves: List[Move],
        action_probs: torch.Tensor,
        outcome: int
    ) -> Dict[str, Any]:
        """Create training record for a position."""
        # Convert board to serializable format
        board_dict = {}
        for hex, stack in state.board.items():
            hex_key = f"({hex[0]},{hex[1]})"
            stack_list = []
            for bug in stack:
                color_str = "W" if bug.color == Color.WHITE else "B"
                piece_str = ["Q", "A", "S", "B", "G"][bug.kind.value]
                stack_list.append([color_str, piece_str])
            board_dict[hex_key] = stack_list
        
        # Convert reserves
        reserves_dict = {}
        for (color, piece), count in state.reserves.counts.items():
            key = f"({color.value},{piece.value})"
            reserves_dict[key] = count
        
        # Convert legal moves
        moves_list = []
        for move in legal_moves:
            move_dict = {
                "kind": move.kind.name,
                "src": list(move.src) if move.src else None,
                "dst": list(move.dst),
                "piece": move.piece.name
            }
            if move.path:
                move_dict["path"] = [list(h) for h in move.path]
            moves_list.append(move_dict)
        
        return PositionRecord(
            state_key=str(hash_state(state)),
            ply=state.ply,
            to_move=state.to_move.value,
            board=board_dict,
            reserves=reserves_dict,
            queen_placed={
                "W": state.white_queen_placed,
                "B": state.black_queen_placed
            },
            legal_moves=moves_list,
            pi=action_probs.tolist() if action_probs.dim() > 0 else [action_probs.item()],
            z=outcome  # Will be filled later
        ).__dict__
    
    def _apply_move(self, state: GameState, move: Move) -> GameState:
        """Apply move to create new state."""
        from hive.mcts.mcts import apply_move
        return apply_move(state, move)
    
    def _determine_outcome(self, state: GameState) -> int:
        """Determine game outcome based on win conditions."""
        winner = check_win_condition(state.board)
        
        if winner is None:
            return 0  # Draw or no winner yet
        elif winner == Color.WHITE:
            return 1  # White wins
        else:  # winner == Color.BLACK
            return -1  # Black wins

class SelfPlayGenerator:
    """Main self-play data generator."""
    
    def __init__(self, model: HiveNet, config: SelfPlayConfig):
        self.model = model
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_games(self) -> List[GameRecord]:
        """Generate multiple self-play games."""
        if self.config.num_workers > 1:
            return self._generate_parallel()
        else:
            return self._generate_sequential()
    
    def _generate_sequential(self) -> List[GameRecord]:
        """Generate games sequentially."""
        worker = SelfPlayWorker(self.model, self.config)
        games = []
        
        for game_id in range(self.config.games):
            print(f"Generating game {game_id + 1}/{self.config.games}")
            game = worker.generate_game(game_id)
            games.append(game)
            
            # Save game incrementally
            self._save_game(game, game_id)
        
        return games
    
    def _generate_parallel(self) -> List[GameRecord]:
        """Generate games in parallel."""
        # For multiprocessing, we need to serialize the model
        # This is complex with PyTorch models, so for now use sequential
        # TODO: Implement proper parallel generation
        return self._generate_sequential()
    
    def _save_game(self, game: GameRecord, game_id: int):
        """Save a single game to disk."""
        if self.config.save_format == "json":
            filename = self.output_dir / f"game_{game_id:06d}.json"
            with open(filename, 'w') as f:
                json.dump(asdict(game), f, indent=2)
        elif self.config.save_format == "msgpack":
            filename = self.output_dir / f"game_{game_id:06d}.msgpack"
            with open(filename, 'wb') as f:
                msgpack.dump(asdict(game), f)
        else:
            raise ValueError(f"Unknown save format: {self.config.save_format}")
    
    def save_all_games(self, games: List[GameRecord]):
        """Save all games to a single file."""
        if self.config.save_format == "json":
            filename = self.output_dir / "all_games.json"
            with open(filename, 'w') as f:
                json.dump([asdict(game) for game in games], f, indent=2)
        elif self.config.save_format == "msgpack":
            filename = self.output_dir / "all_games.msgpack"
            with open(filename, 'wb') as f:
                msgpack.dump([asdict(game) for game in games], f)
    
    def generate_and_save(self) -> List[GameRecord]:
        """Generate games and save to disk."""
        print(f"Generating {self.config.games} self-play games...")
        start_time = time.time()
        
        games = self.generate_games()
        
        # Save summary
        self._save_summary(games, time.time() - start_time)
        
        return games
    
    def _save_summary(self, games: List[GameRecord], duration: float):
        """Save summary statistics."""
        total_positions = sum(len(game.positions) for game in games)
        avg_length = total_positions / len(games) if games else 0
        
        outcomes = [game.outcome for game in games]
        white_wins = sum(1 for o in outcomes if o == 1)
        black_wins = sum(1 for o in outcomes if o == -1)
        draws = sum(1 for o in outcomes if o == 0)
        
        resignations = sum(1 for game in games if game.white_resigned or game.black_resigned)
        
        summary = {
            "games": len(games),
            "total_positions": total_positions,
            "avg_game_length": avg_length,
            "duration_seconds": duration,
            "positions_per_second": total_positions / duration if duration > 0 else 0,
            "outcomes": {
                "white_wins": white_wins,
                "black_wins": black_wins, 
                "draws": draws
            },
            "resignations": resignations,
            "config": asdict(self.config)
        }
        
        summary_file = self.output_dir / "summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Generated {len(games)} games with {total_positions} positions")
        print(f"Average game length: {avg_length:.1f}")
        print(f"Duration: {duration:.1f}s ({total_positions/duration:.1f} pos/s)")
        print(f"Outcomes - W: {white_wins}, B: {black_wins}, D: {draws}")
        print(f"Resignations: {resignations}")

def create_selfplay_config(**kwargs) -> SelfPlayConfig:
    """Create self-play configuration with overrides."""
    return SelfPlayConfig(**kwargs)

def run_selfplay(model_path: str, output_dir: str, games: int = 200, **kwargs):
    """Run self-play generation from model checkpoint."""
    # Load model checkpoint
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Create model from checkpoint
    from hive.nn.model import create_model
    
    if 'config' in checkpoint:
        model_config = checkpoint['config']
    else:
        # Default config if not in checkpoint
        model_config = {
            'node_dim': 24,
            'hidden_dim': 192,
            'gnn_layers': 5,
            'edge_dim': 26,
            'global_dim': 17
        }
    
    model = create_model(model_config)
    
    # Load model weights if available
    if 'model_state_dict' in checkpoint:
        from hive.utils import fix_compiled_state_dict
        state_dict = fix_compiled_state_dict(checkpoint['model_state_dict'])
        model.load_state_dict(state_dict)
    
    model.eval()
    
    # Create config
    config = create_selfplay_config(
        games=games,
        output_dir=output_dir,
        model_path=model_path,
        **kwargs
    )
    
    # Generate games
    generator = SelfPlayGenerator(model, config)
    return generator.generate_and_save()