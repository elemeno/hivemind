"""Training loop and utilities for Hive neural network."""
import time
import math
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from hive.nn.model import HiveNet, model_summary, count_parameters
from hive.train.dataset import TrainingConfig, load_training_data, DataBuffer

@dataclass
class TrainerConfig:
    """Configuration for training."""
    # Model architecture
    hidden_dim: int = 192
    gnn_layers: int = 5
    
    # Training hyperparameters
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 128
    
    # Loss weights
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    regularization_weight: float = 1e-4
    
    # Optimizer and scheduling
    optimizer: str = "adamw"
    lr_schedule: str = "cosine"
    warmup_steps: int = 1000
    
    # EMA (Exponential Moving Average)
    use_ema: bool = True
    ema_decay: float = 0.999
    
    # Training loop
    max_steps: int = 100000
    eval_interval: int = 1000
    save_interval: int = 5000
    log_interval: int = 100
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    resume_from: Optional[str] = None
    save_best_only: bool = False
    
    # Early stopping
    patience: int = 10000  # Steps without improvement
    min_delta: float = 1e-4  # Minimum improvement threshold

class EMAModel:
    """Exponential Moving Average of model parameters."""
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, model: nn.Module):
        """Update EMA parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + 
                    (1 - self.decay) * param.data
                )
    
    def apply_shadow(self, model: nn.Module):
        """Apply EMA parameters to model."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
    
    def restore(self, model: nn.Module):
        """Restore original parameters."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

class HiveTrainer:
    """Main training class for Hive neural network."""
    
    def __init__(self, config: TrainerConfig, data_config: TrainingConfig):
        self.config = config
        self.data_config = data_config
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        model_config = {
            'hidden_dim': config.hidden_dim,
            'gnn_layers': config.gnn_layers
        }
        self.model = HiveNet(**model_config)
        
        # Move to device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Training on device: {self.device}")
        print(model_summary(self.model))
        
        # Initialize optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        
        # Initialize EMA if enabled
        self.ema = EMAModel(self.model, config.ema_decay) if config.use_ema else None
        
        # Training state
        self.step = 0
        self.best_val_loss = float('inf')
        self.steps_without_improvement = 0
        self.start_time = time.time()
        
        # TensorBoard logging
        self.writer = SummaryWriter(
            log_dir=self.checkpoint_dir / "logs" / f"run_{int(time.time())}"
        )
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_steps,
            eta_min=config.lr * 0.01
        )
    
    def compute_loss(
        self, 
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute AlphaZero-style loss."""
        # Forward pass
        values, policy_logits = self.model(
            batch['node_features'].to(self.device),
            batch['global_features'].to(self.device),
            # TODO: Handle candidate edges properly in batch
            None  # Simplified for now
        )
        
        # Value loss (MSE)
        value_targets = batch['value_targets'].to(self.device)
        value_loss = F.mse_loss(values, value_targets)
        
        # Policy loss (cross-entropy with soft targets)
        if policy_logits is not None and policy_logits.numel() > 0:
            policy_targets = batch['policy_targets'].to(self.device)
            
            # Mask for legal moves (non-zero targets)
            legal_mask = policy_targets.sum(dim=1) > 0
            
            if legal_mask.any():
                policy_log_probs = F.log_softmax(policy_logits[legal_mask], dim=1)
                policy_loss = -torch.sum(
                    policy_targets[legal_mask] * policy_log_probs
                ) / legal_mask.sum()
            else:
                policy_loss = torch.tensor(0.0, device=self.device)
        else:
            policy_loss = torch.tensor(0.0, device=self.device)
        
        # L2 regularization
        l2_reg = sum(p.pow(2).sum() for p in self.model.parameters())
        
        # Total loss
        total_loss = (
            self.config.value_loss_weight * value_loss +
            self.config.policy_loss_weight * policy_loss +
            self.config.regularization_weight * l2_reg
        )
        
        # Metrics
        metrics = {
            'total_loss': total_loss.item(),
            'value_loss': value_loss.item(),
            'policy_loss': policy_loss.item(),
            'l2_reg': l2_reg.item(),
            'value_mae': F.l1_loss(values, value_targets).item()
        }
        
        return total_loss, metrics
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass and loss computation
        loss, metrics = self.compute_loss(batch)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        # Optimizer step
        self.optimizer.step()
        self.scheduler.step()
        
        # Update EMA
        if self.ema:
            self.ema.update(self.model)
        
        # Update step counter
        self.step += 1
        
        # Add learning rate to metrics
        metrics['learning_rate'] = self.scheduler.get_last_lr()[0]
        
        return metrics
    
    def evaluate(self, val_loader) -> Dict[str, float]:
        """Evaluate on validation set."""
        self.model.eval()
        
        # Use EMA parameters if available
        if self.ema:
            self.ema.apply_shadow(self.model)
        
        total_metrics = {}
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                loss, metrics = self.compute_loss(batch)
                
                # Accumulate metrics
                for key, value in metrics.items():
                    total_metrics[key] = total_metrics.get(key, 0.0) + value
                
                num_batches += 1
                
                # Limit validation batches for speed
                if num_batches >= 100:
                    break
        
        # Restore original parameters
        if self.ema:
            self.ema.restore(self.model)
        
        # Average metrics
        avg_metrics = {
            f"val_{key}": value / num_batches 
            for key, value in total_metrics.items()
        }
        
        return avg_metrics
    
    def save_checkpoint(
        self, 
        filename: str = None, 
        is_best: bool = False
    ):
        """Save model checkpoint."""
        if filename is None:
            filename = f"checkpoint_step_{self.step}.pt"
        
        checkpoint_path = self.checkpoint_dir / filename
        
        # Prepare checkpoint data
        checkpoint = {
            'step': self.step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': asdict(self.config),
            'data_config': asdict(self.data_config),
            'best_val_loss': self.best_val_loss,
            'steps_without_improvement': self.steps_without_improvement
        }
        
        # Add EMA if used
        if self.ema:
            checkpoint['ema_shadow'] = self.ema.shadow
        
        # Save checkpoint
        torch.save(checkpoint, checkpoint_path)
        
        # Also save as latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        
        # Save as best if applicable
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
        
        print(f"Saved checkpoint: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load training state
        self.step = checkpoint['step']
        self.best_val_loss = checkpoint['best_val_loss']
        self.steps_without_improvement = checkpoint['steps_without_improvement']
        
        # Load EMA if available
        if self.ema and 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']
        
        print(f"Loaded checkpoint from step {self.step}")
    
    def train(self, train_loader, val_loader):
        """Main training loop."""
        print(f"Starting training from step {self.step}")
        print(f"Total parameters: {count_parameters(self.model):,}")
        
        # Resume from checkpoint if specified
        if self.config.resume_from:
            self.load_checkpoint(self.config.resume_from)
        
        # Training loop
        while self.step < self.config.max_steps:
            epoch_start_time = time.time()
            
            for batch in train_loader:
                # Training step
                train_metrics = self.train_step(batch)
                
                # Logging
                if self.step % self.config.log_interval == 0:
                    self._log_metrics(train_metrics, prefix="train")
                    
                    elapsed = time.time() - self.start_time
                    print(f"Step {self.step:,}: "
                          f"Loss={train_metrics['total_loss']:.4f}, "
                          f"V={train_metrics['value_loss']:.4f}, "
                          f"P={train_metrics['policy_loss']:.4f}, "
                          f"LR={train_metrics['learning_rate']:.2e}, "
                          f"Time={elapsed:.0f}s")
                
                # Evaluation
                if self.step % self.config.eval_interval == 0:
                    val_metrics = self.evaluate(val_loader)
                    self._log_metrics(val_metrics, prefix="")
                    
                    val_loss = val_metrics['val_total_loss']
                    
                    # Check for improvement
                    if val_loss < self.best_val_loss - self.config.min_delta:
                        self.best_val_loss = val_loss
                        self.steps_without_improvement = 0
                        is_best = True
                    else:
                        self.steps_without_improvement += self.config.eval_interval
                        is_best = False
                    
                    print(f"Validation: Loss={val_loss:.4f} "
                          f"(Best={self.best_val_loss:.4f})")
                    
                    # Save checkpoint
                    if not self.config.save_best_only or is_best:
                        self.save_checkpoint(is_best=is_best)
                    
                    # Early stopping
                    if (self.config.patience > 0 and 
                        self.steps_without_improvement >= self.config.patience):
                        print(f"Early stopping after {self.steps_without_improvement} "
                              f"steps without improvement")
                        return
                
                # Periodic saving
                if (self.step % self.config.save_interval == 0 and
                    not self.config.save_best_only):
                    self.save_checkpoint()
                
                # Check if done
                if self.step >= self.config.max_steps:
                    break
        
        # Final save
        self.save_checkpoint(filename="final.pt")
        self.writer.close()
        
        print(f"Training completed after {self.step} steps")
    
    def _log_metrics(self, metrics: Dict[str, float], prefix: str = ""):
        """Log metrics to TensorBoard."""
        for key, value in metrics.items():
            if prefix:
                key = f"{prefix}/{key}"
            self.writer.add_scalar(key, value, self.step)

def create_trainer_config(**kwargs) -> TrainerConfig:
    """Create trainer configuration with overrides."""
    return TrainerConfig(**kwargs)

def run_training(
    data_dirs: List[str],
    checkpoint_dir: str = "checkpoints",
    max_steps: int = 100000,
    **kwargs
):
    """Run complete training pipeline."""
    # Create configurations
    data_config = TrainingConfig(
        data_dirs=data_dirs,
        **{k: v for k, v in kwargs.items() if k in TrainingConfig.__dataclass_fields__}
    )
    
    trainer_config = create_trainer_config(
        checkpoint_dir=checkpoint_dir,
        max_steps=max_steps,
        **{k: v for k, v in kwargs.items() if k in TrainerConfig.__dataclass_fields__}
    )
    
    # Load data
    print("Loading training data...")
    train_loader, val_loader = load_training_data(data_config)
    
    # Create trainer and run
    trainer = HiveTrainer(trainer_config, data_config)
    trainer.train(train_loader, val_loader)
    
    return trainer