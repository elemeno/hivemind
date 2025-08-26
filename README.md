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

```bash
# Run diagnostic tests
hive doctor

# Generate self-play games
hive selfplay --games 200 --sims 400

# Train the model
hive train --steps 10000

# Evaluate two checkpoints
hive eval --games 200 --a path/to/a.pt --b path/to/b.pt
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