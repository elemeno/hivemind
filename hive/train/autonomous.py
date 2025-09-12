"""Autonomous AlphaZero training orchestrator."""

import time
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

import torch
import typer

from hive.train.selfplay import run_selfplay
from hive.train.parallel_selfplay import run_parallel_selfplay
from hive.train.trainer import run_training
from hive.train.evaluator import evaluate_models
from hive.train.model_manager import ModelManager
from hive.utils import get_device_info, configure_for_device


@dataclass
class AutoTrainingConfig:
    """Configuration for autonomous training."""
    
    # Training cycles
    max_iterations: int = 100
    bootstrap_iterations: int = 5  # Initial iterations with resignation disabled
    
    # Selfplay configuration
    games_per_iteration: int = 200
    bootstrap_games: int = 100  # Fewer games during bootstrap
    mcts_sims: int = 400
    workers: int = 8  # For parallel selfplay
    
    # Training configuration
    training_steps: int = 2000
    batch_size: int = 128
    
    # Evaluation configuration
    eval_games: int = 200
    eval_interval: int = 5  # Evaluate every N iterations
    promotion_threshold: float = 0.55  # Win rate to promote new model
    
    # Data management
    max_data_dirs: int = 10  # Keep last N data directories
    cleanup_old_data: bool = True
    
    # Output directories
    base_output_dir: str = "autonomous_training"
    checkpoint_dir: str = "checkpoints"
    
    # Device optimization
    use_m4_optimizations: bool = True
    

class AutonomousTrainer:
    """Manages the complete autonomous AlphaZero training pipeline."""
    
    def __init__(self, config: AutoTrainingConfig):
        self.config = config
        self.base_dir = Path(config.base_output_dir)
        self.checkpoint_dir = Path(config.checkpoint_dir)
        
        # Create directories
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model manager
        self.model_manager = ModelManager(self.checkpoint_dir)
        
        # Training state
        self.iteration = 0
        self.best_model_iteration = 0
        self.training_history = []
        
        # Configure device for optimal performance
        if config.use_m4_optimizations:
            configure_for_device()
            device_info = get_device_info()
            typer.echo(f"🚀 Configured for {device_info['device']}")
    
    def run(self) -> None:
        """Run the complete autonomous training pipeline."""
        typer.echo("🤖 Starting Autonomous AlphaZero Training")
        typer.echo("=" * 50)
        
        # Initialize or resume training
        self._initialize_training()
        
        try:
            while self.iteration < self.config.max_iterations:
                self.iteration += 1
                typer.echo(f"\n🔄 Starting Iteration {self.iteration}/{self.config.max_iterations}")
                
                # Run one training iteration
                iteration_stats = self._run_iteration()
                
                # Save progress
                self._save_training_state(iteration_stats)
                
                # Show progress
                self._show_progress(iteration_stats)
                
                # Check for convergence
                if self._check_convergence():
                    typer.echo("🎯 Training converged! Stopping early.")
                    break
                    
        except KeyboardInterrupt:
            typer.echo("\n⏹️  Training interrupted by user")
        except Exception as e:
            typer.echo(f"\n❌ Training failed: {e}")
            raise
        
        typer.echo(f"\n✅ Autonomous training completed after {self.iteration} iterations")
        self._show_final_summary()
    
    def _initialize_training(self) -> None:
        """Initialize or resume training from existing state."""
        state_file = self.base_dir / "training_state.json"
        
        if state_file.exists():
            # Resume from existing state
            with open(state_file) as f:
                state = json.load(f)
            self.iteration = state.get("iteration", 0)
            self.best_model_iteration = state.get("best_model_iteration", 0)
            self.training_history = state.get("history", [])
            typer.echo(f"📁 Resuming training from iteration {self.iteration}")
        else:
            # Start fresh - ensure we have an initial model
            if not self.model_manager.has_model("best"):
                typer.echo("🔧 Creating initial random model...")
                self._create_initial_model()
            typer.echo("🌟 Starting fresh training")
    
    def _create_initial_model(self) -> None:
        """Create an initial random model for bootstrap training."""
        from scripts.create_initial_model import create_and_save_initial_model
        initial_path = self.checkpoint_dir / "initial.pt"
        create_and_save_initial_model(str(initial_path))
        
        # Copy as best model to start with
        shutil.copy(initial_path, self.checkpoint_dir / "best.pt")
        typer.echo(f"✅ Created initial model at {initial_path}")
    
    def _run_iteration(self) -> Dict[str, Any]:
        """Run a single training iteration: selfplay -> train -> evaluate."""
        iteration_start = time.time()
        
        # Determine if this is a bootstrap iteration
        is_bootstrap = self.iteration <= self.config.bootstrap_iterations
        games_count = self.config.bootstrap_games if is_bootstrap else self.config.games_per_iteration
        
        # Phase 1: Generate self-play games
        typer.echo(f"🎮 Generating {games_count} self-play games...")
        selfplay_stats = self._run_selfplay(games_count, is_bootstrap)
        
        # Phase 2: Train on the data  
        typer.echo("🧠 Training neural network...")
        training_stats = self._run_training()
        
        # Phase 3: Evaluate if it's time
        eval_stats = {}
        if self.iteration % self.config.eval_interval == 0:
            typer.echo("⚔️  Evaluating models...")
            eval_stats = self._run_evaluation()
        
        # Compile iteration statistics
        iteration_time = time.time() - iteration_start
        return {
            "iteration": self.iteration,
            "timestamp": time.time(),
            "duration_seconds": iteration_time,
            "is_bootstrap": is_bootstrap,
            "selfplay": selfplay_stats,
            "training": training_stats,
            "evaluation": eval_stats
        }
    
    def _run_selfplay(self, games_count: int, is_bootstrap: bool) -> Dict[str, Any]:
        """Generate self-play games."""
        output_dir = self.base_dir / f"iteration_{self.iteration:03d}"
        
        # Use current best model
        model_path = self.checkpoint_dir / "best.pt"
        
        # Use standard selfplay for reliability
        # Note: Parallel selfplay temporarily disabled due to tensor dimension issues
        games = run_selfplay(
            model_path=str(model_path),
            output_dir=str(output_dir),
            games=games_count,
            mcts_sims=self.config.mcts_sims,
            disable_resignation=is_bootstrap
        )
        
        # Calculate statistics
        avg_length = sum(len(game.positions) for game in games) / len(games)
        resignations = sum(1 for game in games if game.white_resigned or game.black_resigned)
        
        return {
            "games_generated": len(games),
            "avg_game_length": avg_length,
            "resignations": resignations,
            "output_dir": str(output_dir)
        }
    
    def _run_training(self) -> Dict[str, Any]:
        """Train the neural network on recent data."""
        # Collect recent data directories
        data_dirs = []
        for i in range(max(1, self.iteration - 4), self.iteration + 1):  # Last 5 iterations
            iteration_dir = self.base_dir / f"iteration_{i:03d}"
            if iteration_dir.exists():
                data_dirs.append(str(iteration_dir))
        
        if not data_dirs:
            raise ValueError("No training data found!")
        
        # Run training
        trainer = run_training(
            data_dirs=data_dirs,
            max_steps=self.config.training_steps,
            batch_size=self.config.batch_size,
            checkpoint_dir=str(self.checkpoint_dir),
            resume_from=None  # Always start fresh for each iteration
        )
        
        return {
            "training_steps": self.config.training_steps,
            "data_dirs": len(data_dirs),
            "final_loss": getattr(trainer, 'final_loss', None)
        }
    
    def _run_evaluation(self) -> Dict[str, Any]:
        """Evaluate latest model against current best."""
        best_model = self.checkpoint_dir / "best.pt"
        latest_model = self.checkpoint_dir / "latest.pt"
        
        if not latest_model.exists():
            # Copy final.pt to latest.pt if needed
            final_model = self.checkpoint_dir / "final.pt"
            if final_model.exists():
                shutil.copy(final_model, latest_model)
        
        # Run head-to-head evaluation
        results = evaluate_models(
            model_a_path=str(latest_model),
            model_b_path=str(best_model),
            games=self.config.eval_games,
            sims=self.config.mcts_sims
        )
        
        # Check if new model should be promoted
        win_rate = results["model_a_wins"] / results["total_games"]
        if win_rate >= self.config.promotion_threshold:
            # Promote new model
            shutil.copy(latest_model, best_model)
            self.best_model_iteration = self.iteration
            typer.echo(f"🏆 New best model! Win rate: {win_rate:.1%}")
        
        return {
            "win_rate": win_rate,
            "promoted": win_rate >= self.config.promotion_threshold,
            "games_played": results["total_games"],
            "model_a_wins": results["model_a_wins"],
            "model_b_wins": results["model_b_wins"],
            "draws": results["draws"]
        }
    
    def _save_training_state(self, iteration_stats: Dict[str, Any]) -> None:
        """Save current training state and history."""
        self.training_history.append(iteration_stats)
        
        state = {
            "iteration": self.iteration,
            "best_model_iteration": self.best_model_iteration,
            "config": asdict(self.config),
            "history": self.training_history[-50:]  # Keep last 50 iterations
        }
        
        state_file = self.base_dir / "training_state.json"
        with open(state_file, "w") as f:
            json.dump(state, f, indent=2)
        
        # Cleanup old data if needed
        if self.config.cleanup_old_data:
            self._cleanup_old_data()
    
    def _cleanup_old_data(self) -> None:
        """Remove old selfplay data directories to save space."""
        iteration_dirs = list(self.base_dir.glob("iteration_*"))
        if len(iteration_dirs) > self.config.max_data_dirs:
            # Sort by iteration number and remove oldest
            iteration_dirs.sort(key=lambda p: int(p.name.split("_")[1]))
            for old_dir in iteration_dirs[:-self.config.max_data_dirs]:
                shutil.rmtree(old_dir)
                typer.echo(f"🗑️  Cleaned up {old_dir.name}")
    
    def _show_progress(self, stats: Dict[str, Any]) -> None:
        """Display progress information."""
        duration = stats["duration_seconds"]
        selfplay = stats["selfplay"]
        training = stats["training"]
        
        typer.echo(f"⏱️  Iteration completed in {duration:.1f}s")
        typer.echo(f"🎮 Games: {selfplay['games_generated']}, Avg length: {selfplay['avg_game_length']:.1f}")
        typer.echo(f"🧠 Training: {training['training_steps']} steps on {training['data_dirs']} data dirs")
        
        if "evaluation" in stats and stats["evaluation"]:
            eval_stats = stats["evaluation"]
            typer.echo(f"⚔️  Evaluation: {eval_stats['win_rate']:.1%} win rate")
            if eval_stats["promoted"]:
                typer.echo("🏆 Model promoted to best!")
    
    def _check_convergence(self) -> bool:
        """Check if training has converged."""
        if len(self.training_history) < 10:
            return False
        
        # Check if no model improvements in last 20 iterations
        recent_evaluations = [
            h["evaluation"] for h in self.training_history[-20:] 
            if "evaluation" in h and h["evaluation"]
        ]
        
        if len(recent_evaluations) < 3:
            return False
        
        # No promotions in recent evaluations suggests convergence
        recent_promotions = sum(1 for e in recent_evaluations if e.get("promoted", False))
        return recent_promotions == 0
    
    def _show_final_summary(self) -> None:
        """Display final training summary."""
        typer.echo("\n" + "=" * 50)
        typer.echo("🏁 TRAINING SUMMARY")
        typer.echo("=" * 50)
        
        total_games = sum(h["selfplay"]["games_generated"] for h in self.training_history)
        total_time = sum(h["duration_seconds"] for h in self.training_history)
        
        typer.echo(f"Total iterations: {len(self.training_history)}")
        typer.echo(f"Total games generated: {total_games:,}")
        typer.echo(f"Total training time: {total_time/3600:.1f} hours")
        typer.echo(f"Best model from iteration: {self.best_model_iteration}")
        
        # Show model performance over time
        evaluations = [h["evaluation"] for h in self.training_history[-10:] 
                      if "evaluation" in h and h["evaluation"]]
        if evaluations:
            avg_win_rate = sum(e["win_rate"] for e in evaluations) / len(evaluations)
            typer.echo(f"Recent avg win rate: {avg_win_rate:.1%}")
        
        typer.echo(f"\n📁 Results saved in: {self.base_dir}")
        typer.echo(f"🏆 Best model: {self.checkpoint_dir}/best.pt")


def run_autonomous_training(
    max_iterations: int = 100,
    bootstrap_iterations: int = 5,
    games_per_iteration: int = 200,
    mcts_sims: int = 400,
    training_steps: int = 2000,
    eval_interval: int = 5,
    workers: int = 8,
    use_m4_optimizations: bool = True
) -> None:
    """Run autonomous AlphaZero training pipeline."""
    
    config = AutoTrainingConfig(
        max_iterations=max_iterations,
        bootstrap_iterations=bootstrap_iterations,
        games_per_iteration=games_per_iteration,
        bootstrap_games=min(games_per_iteration, 50),  # Use smaller of the two for bootstrap
        mcts_sims=mcts_sims,
        training_steps=training_steps,
        eval_interval=eval_interval,
        workers=workers,
        use_m4_optimizations=use_m4_optimizations
    )
    
    trainer = AutonomousTrainer(config)
    trainer.run()