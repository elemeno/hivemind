"""Head-to-head model evaluation for autonomous training."""

import time
import random
from typing import Dict, Any, Tuple, Optional
from pathlib import Path

import torch
import typer

from hive.types import GameState, Color
from hive.nn.model import create_model, HiveNet
from hive.mcts.mcts import MCTS, MCTSConfig
from hive.rules.movegen import generate_moves
from hive.rules.board import check_win_condition
from hive.utils import fix_compiled_state_dict


class ModelEvaluator:
    """Evaluates two models by playing them against each other."""
    
    def __init__(self, model_a_path: str, model_b_path: str, mcts_config: MCTSConfig):
        self.model_a = self._load_model(model_a_path, "Model A")
        self.model_b = self._load_model(model_b_path, "Model B")
        self.mcts_config = mcts_config
        
        # Create MCTS instances (without optimization for deterministic evaluation)
        self.mcts_a = MCTS(self.model_a, mcts_config, optimize=False)
        self.mcts_b = MCTS(self.model_b, mcts_config, optimize=False)
    
    def _load_model(self, model_path: str, name: str) -> HiveNet:
        """Load a model from checkpoint."""
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Extract model configuration
        if 'config' in checkpoint:
            model_config = checkpoint['config']
        else:
            # Default configuration
            model_config = {
                'node_dim': 24,
                'hidden_dim': 192,
                'gnn_layers': 5,
                'edge_dim': 26,
                'global_dim': 17
            }
        
        # Create model
        model = create_model(model_config)
        
        # Load weights
        if 'model_state_dict' in checkpoint:
            state_dict = fix_compiled_state_dict(checkpoint['model_state_dict'])
            model.load_state_dict(state_dict)
        
        model.eval()
        return model
    
    def play_game(self, model_a_color: Color, max_moves: int = 200) -> Dict[str, Any]:
        """Play a single game between the two models."""
        state = GameState.initial()
        move_count = 0
        game_history = []
        
        # Determine which MCTS to use for each color
        white_mcts = self.mcts_a if model_a_color == Color.WHITE else self.mcts_b
        black_mcts = self.mcts_b if model_a_color == Color.WHITE else self.mcts_a
        
        while move_count < max_moves:
            # Check for win condition
            winner = check_win_condition(state.board)
            if winner is not None:
                return self._create_game_result(winner, move_count, "win", game_history, model_a_color)
            
            # Check for legal moves
            legal_moves = generate_moves(state)
            if not legal_moves:
                # Stalemate/draw
                return self._create_game_result(None, move_count, "stalemate", game_history, model_a_color)
            
            # Select MCTS based on current player
            current_mcts = white_mcts if state.to_move == Color.WHITE else black_mcts
            
            # Run MCTS and get best move
            try:
                root = current_mcts.search(state)
                if not root.children:
                    # No valid moves found
                    break
                
                best_move = current_mcts.select_move(root, temperature=0.0)  # Deterministic play
                
                # Apply move
                from hive.mcts.mcts import apply_move
                state = apply_move(state, best_move)
                
                # Record move
                game_history.append({
                    'ply': state.ply - 1,
                    'player': 'white' if state.to_move == Color.BLACK else 'black',  # Previous player
                    'move': str(best_move)
                })
                
                move_count += 1
                
            except Exception as e:
                typer.echo(f"Error during move: {e}")
                break
        
        # Game ended by move limit
        return self._create_game_result(None, move_count, "max_moves", game_history, model_a_color)
    
    def _create_game_result(
        self, 
        winner: Optional[Color], 
        moves: int, 
        end_reason: str,
        history: list,
        model_a_color: Color
    ) -> Dict[str, Any]:
        """Create a standardized game result."""
        if winner is None:
            result = "draw"
            model_a_result = "draw"
        elif winner == model_a_color:
            result = "model_a_win"
            model_a_result = "win"
        else:
            result = "model_b_win" 
            model_a_result = "loss"
        
        return {
            "result": result,
            "model_a_result": model_a_result,
            "winner": winner.name if winner else None,
            "moves": moves,
            "end_reason": end_reason,
            "model_a_color": model_a_color.name,
            "history": history
        }


def evaluate_models(
    model_a_path: str,
    model_b_path: str,
    games: int = 200,
    sims: int = 400,
    show_progress: bool = True
) -> Dict[str, Any]:
    """Evaluate two models by playing them against each other.
    
    Args:
        model_a_path: Path to first model (typically the new/latest model)
        model_b_path: Path to second model (typically the current best model)
        games: Number of games to play
        sims: MCTS simulations per move
        show_progress: Whether to show progress during evaluation
    
    Returns:
        Dictionary with evaluation results
    """
    if show_progress:
        typer.echo(f"⚔️  Evaluating {Path(model_a_path).name} vs {Path(model_b_path).name}")
        typer.echo(f"🎮 Playing {games} games with {sims} sims per move...")
    
    # Create MCTS configuration  
    mcts_config = MCTSConfig(
        sims=sims,
        temp_moves=0,  # No temperature for evaluation
        c_puct=1.5,
        root_dirichlet_alpha=0.0,  # No noise for deterministic evaluation
        root_dirichlet_eps=0.0
    )
    
    # Create evaluator
    evaluator = ModelEvaluator(model_a_path, model_b_path, mcts_config)
    
    # Play games
    start_time = time.time()
    results = []
    model_a_wins = 0
    model_b_wins = 0
    draws = 0
    
    for game_num in range(games):
        # Alternate colors for fairness
        model_a_color = Color.WHITE if game_num % 2 == 0 else Color.BLACK
        
        try:
            game_result = evaluator.play_game(model_a_color)
            results.append(game_result)
            
            # Update counters
            if game_result["result"] == "model_a_win":
                model_a_wins += 1
            elif game_result["result"] == "model_b_win":
                model_b_wins += 1
            else:
                draws += 1
            
            # Show progress
            if show_progress and (game_num + 1) % 20 == 0:
                win_rate = model_a_wins / (game_num + 1)
                typer.echo(f"  Game {game_num + 1}/{games}: Win rate {win_rate:.1%} "
                          f"(W:{model_a_wins} L:{model_b_wins} D:{draws})")
                
        except Exception as e:
            if show_progress:
                typer.echo(f"  Game {game_num + 1} failed: {e}")
            draws += 1  # Count failures as draws
    
    # Calculate statistics
    duration = time.time() - start_time
    total_games = len(results)
    win_rate = model_a_wins / total_games if total_games > 0 else 0.0
    avg_game_length = sum(r["moves"] for r in results) / total_games if results else 0
    
    evaluation_results = {
        "model_a_path": model_a_path,
        "model_b_path": model_b_path,
        "total_games": total_games,
        "model_a_wins": model_a_wins,
        "model_b_wins": model_b_wins,
        "draws": draws,
        "win_rate": win_rate,
        "avg_game_length": avg_game_length,
        "duration_seconds": duration,
        "games_per_second": total_games / duration if duration > 0 else 0,
        "detailed_results": results
    }
    
    if show_progress:
        typer.echo(f"📊 Evaluation complete in {duration:.1f}s:")
        typer.echo(f"   Model A wins: {model_a_wins} ({win_rate:.1%})")
        typer.echo(f"   Model B wins: {model_b_wins} ({model_b_wins/total_games:.1%})")
        typer.echo(f"   Draws: {draws} ({draws/total_games:.1%})")
        typer.echo(f"   Avg game length: {avg_game_length:.1f} moves")
    
    return evaluation_results


def quick_evaluation(
    model_a_path: str,
    model_b_path: str,
    games: int = 50,
    sims: int = 200
) -> float:
    """Quick evaluation returning just the win rate."""
    results = evaluate_models(
        model_a_path=model_a_path,
        model_b_path=model_b_path,
        games=games,
        sims=sims,
        show_progress=False
    )
    return results["win_rate"]


def tournament_evaluation(
    model_paths: list,
    games_per_pair: int = 100,
    sims: int = 400
) -> Dict[str, Any]:
    """Run a round-robin tournament between multiple models."""
    typer.echo(f"🏆 Running tournament with {len(model_paths)} models")
    
    results = {}
    for i, model_a in enumerate(model_paths):
        for j, model_b in enumerate(model_paths):
            if i < j:  # Avoid duplicate pairings
                pair_key = f"{Path(model_a).stem}_vs_{Path(model_b).stem}"
                typer.echo(f"⚔️  {pair_key}")
                
                pair_results = evaluate_models(
                    model_a_path=model_a,
                    model_b_path=model_b,
                    games=games_per_pair,
                    sims=sims
                )
                results[pair_key] = pair_results
    
    return results