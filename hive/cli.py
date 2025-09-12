"""Command-line interface for Hive AI."""
import sys
import typer
from typing import Optional, List
from pathlib import Path

app = typer.Typer()

@app.command()
def selfplay(
    games: int = typer.Option(200, help="Number of games to generate"),
    sims: int = typer.Option(400, help="MCTS simulations per move"),
    model: str = typer.Option("checkpoints/best.pt", help="Path to model checkpoint"),
    output_dir: str = typer.Option("selfplay_data", help="Output directory for games"),
    workers: int = typer.Option(1, help="Number of parallel workers"),
    fast: bool = typer.Option(False, help="Use fast parallel generation for M4 Max"),
    disable_resignation: bool = typer.Option(False, help="Disable resignation for bootstrap training"),
):
    """Generate self-play training data."""
    typer.echo(f"Generating {games} self-play games...")
    
    if fast and workers > 1:
        # Use optimized parallel generation
        typer.echo(f"Using fast parallel generation with {workers} workers...")
        from hive.train.parallel_selfplay import run_parallel_selfplay
        
        try:
            games_generated = run_parallel_selfplay(
                model_path=model,
                output_dir=output_dir,
                games=games,
                workers=workers,
                mcts_sims=sims,
                disable_resignation=disable_resignation
            )
            typer.echo(f"Successfully generated {len(games_generated)} games!")
        except Exception as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
    else:
        # Use standard generation
        from hive.train.selfplay import run_selfplay
        
        try:
            games_generated = run_selfplay(
                model_path=model,
                output_dir=output_dir,
                games=games,
                mcts_sims=sims,
                num_workers=workers,
                disable_resignation=disable_resignation
            )
            typer.echo(f"Successfully generated {len(games_generated)} games!")
        except Exception as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)

@app.command()
def train(
    data_dirs: List[str] = typer.Argument(..., help="Directories containing training data"),
    steps: int = typer.Option(10000, help="Number of training steps"),
    batch_size: int = typer.Option(128, help="Batch size"),
    lr: float = typer.Option(3e-4, help="Learning rate"),
    checkpoint_dir: str = typer.Option("checkpoints", help="Checkpoint directory"),
    resume: Optional[str] = typer.Option(None, help="Resume from checkpoint"),
):
    """Train the neural network."""
    typer.echo(f"Training for {steps} steps...")
    
    from hive.train.trainer import run_training
    
    try:
        trainer = run_training(
            data_dirs=data_dirs,
            max_steps=steps,
            batch_size=batch_size,
            lr=lr,
            checkpoint_dir=checkpoint_dir,
            resume_from=resume
        )
        typer.echo("Training completed successfully!")
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

@app.command()
def autotrain(
    iterations: int = typer.Option(100, help="Maximum training iterations"),
    bootstrap: int = typer.Option(5, help="Bootstrap iterations with resignation disabled"),
    games: int = typer.Option(200, help="Games per iteration"),
    sims: int = typer.Option(400, help="MCTS simulations per move"),
    training_steps: int = typer.Option(2000, help="Training steps per iteration"),
    eval_interval: int = typer.Option(5, help="Evaluate every N iterations"),
    workers: int = typer.Option(8, help="Parallel workers for selfplay"),
    fast: bool = typer.Option(True, help="Use M4 Max optimizations"),
):
    """Run autonomous AlphaZero training pipeline."""
    typer.echo("🤖 Starting Autonomous AlphaZero Training Pipeline")
    
    from hive.train.autonomous import run_autonomous_training
    
    try:
        run_autonomous_training(
            max_iterations=iterations,
            bootstrap_iterations=bootstrap,
            games_per_iteration=games,
            mcts_sims=sims,
            training_steps=training_steps,
            eval_interval=eval_interval,
            workers=workers,
            use_m4_optimizations=fast
        )
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

@app.command()
def eval(
    games: int = typer.Option(200, help="Number of evaluation games"),
    model_a: str = typer.Option("checkpoints/best.pt", help="Path to first model"),
    model_b: str = typer.Option("checkpoints/latest.pt", help="Path to second model"),
    sims: int = typer.Option(400, help="MCTS simulations per move"),
):
    """Evaluate two models against each other."""
    typer.echo(f"Evaluating {model_a} vs {model_b} over {games} games...")
    
    from hive.train.evaluator import evaluate_models
    
    try:
        results = evaluate_models(
            model_a_path=model_a,
            model_b_path=model_b,
            games=games,
            sims=sims
        )
        
        # Show detailed results
        typer.echo(f"\n📊 Final Results:")
        typer.echo(f"Model A ({Path(model_a).name}): {results['model_a_wins']} wins ({results['win_rate']:.1%})")
        typer.echo(f"Model B ({Path(model_b).name}): {results['model_b_wins']} wins ({results['model_b_wins']/results['total_games']:.1%})")
        typer.echo(f"Draws: {results['draws']} ({results['draws']/results['total_games']:.1%})")
        
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    
@app.command()
def play(
    model: str = typer.Option("checkpoints/best.pt", help="Path to model checkpoint"),
    sims: int = typer.Option(400, help="MCTS simulations per move"),
):
    """Play against the AI (human vs AI)."""
    typer.echo("Interactive play not yet implemented!")

@app.command() 
def doctor():
    """Run diagnostic tests and benchmarks."""
    typer.echo("Running diagnostic tests...")
    
    import subprocess
    import time
    from hive.utils import configure_for_device, get_optimal_dataloader_config
    
    # Configure device optimally
    configure_for_device()
    
    # Run unit tests
    typer.echo("\n=== Running Unit Tests ===")
    try:
        result = subprocess.run(["python", "-m", "pytest", "tests/", "-v"], 
                              capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            typer.echo("✅ All tests passed!")
        else:
            typer.echo("❌ Some tests failed:")
            typer.echo(result.stdout)
            typer.echo(result.stderr)
    except subprocess.TimeoutExpired:
        typer.echo("⏰ Tests timed out")
    except FileNotFoundError:
        typer.echo("❌ pytest not found - install with: pip install pytest")
    
    # Benchmark move generation
    typer.echo("\n=== Benchmarking Move Generation ===")
    try:
        from hive.types import GameState
        from hive.rules.movegen import generate_moves
        
        state = GameState.initial()
        start_time = time.time()
        
        # Generate moves for initial position many times
        for _ in range(1000):
            moves = generate_moves(state)
        
        elapsed = time.time() - start_time
        moves_per_sec = 1000 / elapsed
        
        typer.echo(f"Move generation: {moves_per_sec:.0f} positions/sec")
        typer.echo(f"Initial position has {len(moves)} legal moves")
        
    except Exception as e:
        typer.echo(f"❌ Benchmark failed: {e}")
    
    # Test neural network
    typer.echo("\n=== Testing Neural Network ===")
    try:
        import torch
        from hive.nn.model import create_model
        from hive.graph.builder import build_graph
        
        # Create small test model
        config = {'hidden_dim': 64, 'gnn_layers': 2}
        model = create_model(config)
        
        # Test forward pass
        state = GameState.initial()
        graph_data = build_graph(state)
        
        with torch.no_grad():
            values, policy_logits = model(
                graph_data.board_data,
                graph_data.global_features.unsqueeze(0),
                graph_data.candidate_edges
            )
        
        typer.echo(f"✅ Neural network forward pass successful")
        typer.echo(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        typer.echo(f"Value output: {values.item():.4f}")
        typer.echo(f"Policy shape: {policy_logits.shape if policy_logits is not None else 'None'}")
        
    except Exception as e:
        typer.echo(f"❌ Neural network test failed: {e}")
    
    typer.echo("\n=== System Info ===")
    import torch
    typer.echo(f"PyTorch version: {torch.__version__}")
    typer.echo(f"MPS available: {torch.backends.mps.is_available()}")
    typer.echo(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        typer.echo(f"CUDA devices: {torch.cuda.device_count()}")
    
    # Show optimal configuration
    typer.echo("\n=== Optimal Configuration ===")
    optimal_config = get_optimal_dataloader_config()
    for key, value in optimal_config.items():
        typer.echo(f"  {key}: {value}")
    
    typer.echo("\n✅ Device configured optimally!")
    typer.echo("🏥 Diagnostic complete!")

@app.command()
def benchmark():
    """Run performance benchmarks optimized for M4 Max."""
    typer.echo("Running performance benchmarks...")
    
    import subprocess
    result = subprocess.run([sys.executable, "scripts/benchmark.py"], capture_output=True, text=True)
    typer.echo(result.stdout)
    if result.stderr:
        typer.echo(result.stderr, err=True)

@app.command()
def version():
    """Show version information."""
    typer.echo("HiveMind v0.1.0")
    typer.echo("AlphaZero-style Hive AI with graph neural networks")
    
    from hive.utils import get_device_info
    info = get_device_info()
    typer.echo(f"Device: {info['device']}")
    if 'backend' in info:
        typer.echo(f"Backend: {info['backend']}")

if __name__ == "__main__":
    app()