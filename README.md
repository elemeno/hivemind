# HiveMind

AlphaZero-style AI for the board game Hive, implemented with PyTorch and graph neural networks.

## Features

- Graph-based board representation (sparse hex graph)
- Monte Carlo Tree Search (MCTS) with neural network guidance
- Self-play training pipeline
- Support for base Hive pieces: Queen, Ant, Spider, Beetle, Grasshopper

## Installation

```bash
poetry install
```

## Quick Start

### Autonomous Training (Recommended)
```bash
# Run complete autonomous AlphaZero training
poetry run python -m hive.cli autotrain

# Or with custom parameters
poetry run python -m hive.cli autotrain --iterations 50 --games 100 --workers 4
```

📖 **[See AUTONOMOUS_TRAINING.md for detailed documentation](AUTONOMOUS_TRAINING.md)**

### Manual Training Steps
```bash
# Run diagnostic tests
poetry run python -m hive.cli doctor

# Generate self-play games
poetry run python -m hive.cli selfplay --games 200 --sims 400

# Train the model
poetry run python -m hive.cli train selfplay_data --steps 10000

# Evaluate two checkpoints
poetry run python -m hive.cli eval --games 100
```

## Project Structure

- `hive/` - Core game engine and AI implementation
  - `rules/` - Game rules and move generation
  - `graph/` - Graph representation and features
  - `nn/` - Neural network models
  - `mcts/` - Monte Carlo Tree Search
  - `train/` - Training pipeline
- `tests/` - Comprehensive test suite
- `scripts/` - Utility scripts