"""Model versioning and management for autonomous training."""

import time
import shutil
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

import torch


@dataclass
class ModelInfo:
    """Information about a model checkpoint."""
    name: str
    path: str
    iteration: int
    timestamp: float
    file_size: int
    win_rate: Optional[float] = None
    games_evaluated: Optional[int] = None
    notes: str = ""


class ModelManager:
    """Manages model checkpoints, versioning, and promotion."""
    
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.registry_file = self.checkpoint_dir / "model_registry.json"
        self.registry = self._load_registry()
    
    def _load_registry(self) -> Dict[str, Any]:
        """Load model registry from disk."""
        if self.registry_file.exists():
            with open(self.registry_file) as f:
                return json.load(f)
        else:
            return {
                "models": {},
                "best_model": None,
                "latest_model": None,
                "promotion_history": []
            }
    
    def _save_registry(self) -> None:
        """Save model registry to disk."""
        with open(self.registry_file, "w") as f:
            json.dump(self.registry, f, indent=2)
    
    def has_model(self, name: str) -> bool:
        """Check if a model exists."""
        model_path = self.checkpoint_dir / f"{name}.pt"
        return model_path.exists()
    
    def register_model(
        self,
        name: str,
        iteration: int,
        win_rate: Optional[float] = None,
        games_evaluated: Optional[int] = None,
        notes: str = ""
    ) -> ModelInfo:
        """Register a new model in the registry."""
        model_path = self.checkpoint_dir / f"{name}.pt"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_info = ModelInfo(
            name=name,
            path=str(model_path),
            iteration=iteration,
            timestamp=time.time(),
            file_size=model_path.stat().st_size,
            win_rate=win_rate,
            games_evaluated=games_evaluated,
            notes=notes
        )
        
        self.registry["models"][name] = asdict(model_info)
        self._save_registry()
        
        return model_info
    
    def promote_model(
        self,
        source_name: str,
        target_name: str = "best",
        win_rate: float = 0.0,
        games_evaluated: int = 0
    ) -> bool:
        """Promote a model to best/latest status."""
        source_path = self.checkpoint_dir / f"{source_name}.pt"
        target_path = self.checkpoint_dir / f"{target_name}.pt"
        
        if not source_path.exists():
            return False
        
        # Copy model file
        shutil.copy2(source_path, target_path)
        
        # Update registry
        if target_name == "best":
            self.registry["best_model"] = source_name
            
            # Record promotion in history
            promotion_record = {
                "timestamp": time.time(),
                "iteration": self.registry["models"].get(source_name, {}).get("iteration", 0),
                "promoted_model": source_name,
                "win_rate": win_rate,
                "games_evaluated": games_evaluated
            }
            self.registry["promotion_history"].append(promotion_record)
            
            # Keep only last 20 promotions
            self.registry["promotion_history"] = self.registry["promotion_history"][-20:]
        
        elif target_name == "latest":
            self.registry["latest_model"] = source_name
        
        # Update model info with evaluation results
        if source_name in self.registry["models"]:
            self.registry["models"][source_name]["win_rate"] = win_rate
            self.registry["models"][source_name]["games_evaluated"] = games_evaluated
        
        self._save_registry()
        return True
    
    def create_snapshot(self, model_name: str, iteration: int, notes: str = "") -> str:
        """Create a timestamped snapshot of a model."""
        source_path = self.checkpoint_dir / f"{model_name}.pt"
        if not source_path.exists():
            raise FileNotFoundError(f"Source model not found: {source_path}")
        
        # Create snapshot filename
        timestamp = int(time.time())
        snapshot_name = f"snapshot_iter_{iteration:03d}_{timestamp}"
        snapshot_path = self.checkpoint_dir / f"{snapshot_name}.pt"
        
        # Copy model
        shutil.copy2(source_path, snapshot_path)
        
        # Register snapshot
        self.register_model(
            name=snapshot_name,
            iteration=iteration,
            notes=f"Snapshot of {model_name}. {notes}"
        )
        
        return snapshot_name
    
    def cleanup_old_models(self, keep_count: int = 10) -> List[str]:
        """Remove old model snapshots, keeping only the most recent ones."""
        # Get all snapshot models
        snapshots = [
            (name, info) for name, info in self.registry["models"].items()
            if name.startswith("snapshot_")
        ]
        
        if len(snapshots) <= keep_count:
            return []
        
        # Sort by iteration (newest first)
        snapshots.sort(key=lambda x: x[1]["iteration"], reverse=True)
        
        # Remove old snapshots
        removed_models = []
        for name, info in snapshots[keep_count:]:
            model_path = Path(info["path"])
            if model_path.exists():
                model_path.unlink()
                removed_models.append(name)
            
            # Remove from registry
            del self.registry["models"][name]
        
        self._save_registry()
        return removed_models
    
    def get_model_info(self, name: str) -> Optional[ModelInfo]:
        """Get information about a specific model."""
        if name in self.registry["models"]:
            info_dict = self.registry["models"][name]
            return ModelInfo(**info_dict)
        return None
    
    def list_models(self) -> List[ModelInfo]:
        """List all registered models."""
        models = []
        for name, info_dict in self.registry["models"].items():
            models.append(ModelInfo(**info_dict))
        
        # Sort by iteration (newest first)
        models.sort(key=lambda m: m.iteration, reverse=True)
        return models
    
    def get_best_model_path(self) -> Optional[str]:
        """Get path to the current best model."""
        best_path = self.checkpoint_dir / "best.pt"
        return str(best_path) if best_path.exists() else None
    
    def get_latest_model_path(self) -> Optional[str]:
        """Get path to the latest model."""
        latest_path = self.checkpoint_dir / "latest.pt"
        return str(latest_path) if latest_path.exists() else None
    
    def get_promotion_history(self) -> List[Dict[str, Any]]:
        """Get history of model promotions."""
        return self.registry.get("promotion_history", [])
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics about model management."""
        models = self.list_models()
        
        stats = {
            "total_models": len(models),
            "best_model": self.registry.get("best_model"),
            "latest_model": self.registry.get("latest_model"),
            "total_promotions": len(self.registry.get("promotion_history", [])),
            "total_disk_usage": sum(m.file_size for m in models),
            "models_with_evaluation": len([m for m in models if m.win_rate is not None])
        }
        
        if self.registry.get("promotion_history"):
            latest_promotion = self.registry["promotion_history"][-1]
            stats["latest_promotion"] = {
                "iteration": latest_promotion.get("iteration", 0),
                "win_rate": latest_promotion.get("win_rate", 0.0),
                "timestamp": latest_promotion.get("timestamp", 0)
            }
        
        return stats
    
    def export_model_for_inference(self, model_name: str, output_path: str) -> bool:
        """Export a model for inference (stripped of training-specific data)."""
        source_path = self.checkpoint_dir / f"{model_name}.pt"
        if not source_path.exists():
            return False
        
        # Load checkpoint
        checkpoint = torch.load(source_path, map_location='cpu')
        
        # Create inference-only checkpoint
        inference_checkpoint = {
            'model_state_dict': checkpoint.get('model_state_dict'),
            'config': checkpoint.get('config', {}),
            'metadata': {
                'exported_from': model_name,
                'export_timestamp': time.time(),
                'inference_only': True
            }
        }
        
        # Save stripped checkpoint
        torch.save(inference_checkpoint, output_path)
        return True
    
    def validate_models(self) -> Dict[str, List[str]]:
        """Validate all registered models and report issues."""
        issues = {
            "missing_files": [],
            "corrupted_files": [],
            "registry_mismatches": []
        }
        
        for name, info in self.registry["models"].items():
            model_path = Path(info["path"])
            
            # Check if file exists
            if not model_path.exists():
                issues["missing_files"].append(name)
                continue
            
            # Check file size mismatch
            actual_size = model_path.stat().st_size
            expected_size = info.get("file_size", 0)
            if actual_size != expected_size:
                issues["registry_mismatches"].append(
                    f"{name}: size mismatch ({actual_size} vs {expected_size})"
                )
            
            # Try to load checkpoint
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                if 'model_state_dict' not in checkpoint:
                    issues["corrupted_files"].append(f"{name}: missing model_state_dict")
            except Exception as e:
                issues["corrupted_files"].append(f"{name}: load error - {e}")
        
        return issues