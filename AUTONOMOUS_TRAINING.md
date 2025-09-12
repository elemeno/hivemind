# Autonomous AlphaZero Training

This document explains how to use the autonomous training system that automatically handles the complete AlphaZero training pipeline without manual intervention.

## Overview

The autonomous training system orchestrates:
1. **Self-play generation** - Creates training games using the current best model
2. **Neural network training** - Trains on recent self-play data  
3. **Model evaluation** - Tests new models against the current best
4. **Model promotion** - Automatically promotes better models
5. **Progress tracking** - Monitors performance and convergence

## Quick Start

### Basic Usage
```bash
# Start autonomous training with default settings
poetry run python -m hive.cli autotrain
```

### Custom Settings
```bash
# Run for 50 iterations with smaller batches
poetry run python -m hive.cli autotrain \
  --iterations 50 \
  --games 100 \
  --training-steps 1000 \
  --workers 4
```

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--iterations` | 100 | Maximum training iterations |
| `--bootstrap` | 5 | Bootstrap iterations (resignation disabled) |
| `--games` | 200 | Games per iteration |
| `--training-steps` | 2000 | Neural network training steps per iteration |
| `--eval-interval` | 5 | Evaluate models every N iterations |
| `--workers` | 8 | Parallel workers for selfplay |
| `--fast` | True | Use M4 Max optimizations |

## Training Phases

### 1. Bootstrap Phase (Iterations 1-5)
- **Resignation disabled** - Ensures meaningful games from random model
- **Smaller game counts** - Faster iteration during initial learning
- **Focus on exploration** - Model learns basic game mechanics

### 2. Normal Phase (Iterations 6+)
- **Resignation enabled** - More efficient training on meaningful positions
- **Full game counts** - Comprehensive training data
- **Regular evaluation** - Model quality tracking and promotion

## Directory Structure

During autonomous training, the following directories are created:

```
autonomous_training/
├── training_state.json          # Current training state
├── iteration_001/               # Self-play games from iteration 1
│   ├── game_000000.json
│   └── summary.json
├── iteration_002/               # Self-play games from iteration 2
│   └── ...
└── ...

checkpoints/
├── best.pt                      # Current best model
├── latest.pt                    # Most recently trained model
├── model_registry.json          # Model metadata and history
└── snapshot_iter_XXX_***.pt     # Periodic snapshots
```

## Monitoring Progress

The system provides real-time progress updates:

```
🔄 Starting Iteration 15/100
🎮 Games: 200, Avg length: 28.5
🧠 Training: 2000 steps on 5 data dirs
⚔️  Evaluation: 58.0% win rate
🏆 Model promoted to best!
```

### Key Metrics
- **Game length** - Indicates model improvement (longer = better strategy)
- **Win rate** - New model performance vs current best
- **Resignation rate** - Should decrease as model improves
- **Training loss** - Neural network learning progress

## Model Management

The system automatically manages model versions:

### Promotion Rules
- New model evaluated against current best every 5 iterations
- Promotion occurs when win rate ≥ 55% over 200 games
- Failed promotions keep the current best model

### Model Snapshots
- Periodic snapshots saved for analysis
- Old snapshots automatically cleaned up
- Model registry tracks all versions with metadata

## Resuming Training

The system supports graceful interruption and resuming:

```bash
# Start training
poetry run python -m hive.cli autotrain --iterations 100

# ... interrupt with Ctrl+C ...

# Resume training (automatically continues from last iteration)
poetry run python -m hive.cli autotrain --iterations 100
```

Training state is automatically saved after each iteration.

## Performance Optimization

### M4 Max Optimization (Default)
- **Parallel self-play** - Uses all CPU cores efficiently
- **MPS acceleration** - Apple Silicon GPU for neural networks
- **Fast model variants** - Optimized architectures for Apple Silicon
- **Memory management** - Efficient tensor operations

### Manual Optimization
```bash
# Maximum performance on M4 Max
poetry run python -m hive.cli autotrain \
  --workers 12 \
  --fast \
  --games 500

# Conservative settings for lower-end hardware  
poetry run python -m hive.cli autotrain \
  --workers 2 \
  --no-fast \
  --games 50
```

## Convergence Detection

Training automatically stops when:
- Maximum iterations reached
- No model improvements for 20 consecutive evaluations
- Manual interruption (Ctrl+C)

## Troubleshooting

### Common Issues

**Training stuck on selfplay**
- Reduce `--games` or `--workers` for slower hardware
- Check disk space for output directories

**Memory errors**
- Reduce `--training-steps` or batch size
- Use `--no-fast` to disable optimizations

**Model evaluation failures**
- Check that both `best.pt` and `latest.pt` exist
- Verify model compatibility (same architecture)

### Debug Information
```bash
# Run with verbose output
PYTHONPATH=. poetry run python -m hive.cli autotrain --games 10

# Check system compatibility
poetry run python -m hive.cli doctor
```

## Advanced Usage

### Custom Evaluation
```bash
# Compare specific models manually
poetry run python -m hive.cli eval \
  --model-a checkpoints/snapshot_iter_050_1234567.pt \
  --model-b checkpoints/best.pt \
  --games 500
```

### Export for Inference
```python
from hive.train.model_manager import ModelManager

manager = ModelManager("checkpoints")
manager.export_model_for_inference("best", "production_model.pt")
```

## Expected Timeline

On M4 Max with default settings:
- **Iteration time**: 5-15 minutes (depending on game length)
- **Bootstrap phase**: 30-60 minutes (5 iterations)
- **Initial improvement**: 2-4 hours (20 iterations)
- **Meaningful play**: 8-12 hours (50+ iterations)
- **Strong play**: 24-48 hours (100+ iterations)

Results may vary based on hardware, configuration, and random initialization.

## Next Steps

After autonomous training completes:
1. **Analyze results** - Review training history and model performance
2. **Export model** - Create production-ready inference model
3. **Fine-tuning** - Run additional targeted training if needed
4. **Tournament play** - Evaluate against external engines or humans

The autonomous training system handles the complex orchestration of AlphaZero training, letting you focus on analysis and improvement rather than manual coordination of training components.