"""Utility functions for device management and performance."""
import torch
import time
from typing import Optional, Callable, Any
from functools import wraps

def get_device() -> torch.device:
    """Get the best available device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        # M1/M2/M3/M4 Mac with Metal Performance Shaders
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def get_device_info() -> dict:
    """Get information about available compute devices."""
    info = {
        "device": str(get_device()),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": torch.get_num_threads(),
    }
    
    if torch.backends.mps.is_available():
        info["backend"] = "Metal Performance Shaders"
        info["optimization"] = "Apple Silicon optimized"
    elif torch.cuda.is_available():
        info["backend"] = "CUDA"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory"] = f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    else:
        info["backend"] = "CPU"
        
    return info

_mps_compile_warning_shown = False

def optimize_for_device(model: torch.nn.Module, device: Optional[torch.device] = None, compile_model: bool = True) -> torch.nn.Module:
    """Optimize model for the target device."""
    import os
    global _mps_compile_warning_shown
    
    if device is None:
        device = get_device()
    
    model = model.to(device)
    
    # Check environment variable to disable compilation
    disable_compile = os.getenv('HIVE_DISABLE_COMPILE', '').lower() in ('1', 'true', 'yes')
    
    # Disable compilation on MPS for now due to PyTorch Geometric compatibility issues
    if device.type == "mps":
        compile_model = False
        if not disable_compile and not _mps_compile_warning_shown:
            print("ℹ️  Disabling torch.compile on MPS due to PyTorch Geometric compatibility issues")
            _mps_compile_warning_shown = True
    
    # PyTorch 2.0+ optimizations
    if compile_model and not disable_compile and hasattr(torch, 'compile'):
        try:
            # Configure dynamo for better compatibility
            torch._dynamo.config.capture_scalar_outputs = True
            
            # Graph compilation for faster inference
            model = torch.compile(model, mode="reduce-overhead")
            print("🚀 Model compiled with torch.compile for faster inference")
        except Exception as e:
            print(f"Warning: torch.compile failed, using uncompiled model: {e}")
            # Fall back to uncompiled model if compilation fails
            pass
    
    # Set to evaluation mode for inference
    model.eval()
    
    # Enable MPS optimizations if available
    if device.type == "mps":
        # Use automatic mixed precision for M-series chips
        torch.set_float32_matmul_precision('high')
    
    return model

def benchmark(func: Callable) -> Callable:
    """Decorator to benchmark function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"{func.__name__} took {(end - start) * 1000:.2f}ms")
        return result
    return wrapper

class Timer:
    """Context manager for timing code blocks."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.perf_counter() - self.start_time
        print(f"{self.name}: {elapsed * 1000:.2f}ms")

def enable_fast_inference():
    """Enable all available inference optimizations."""
    # Disable gradient computation
    torch.set_grad_enabled(False)
    
    # Use faster algorithms when available
    if hasattr(torch.backends.cudnn, 'benchmark'):
        torch.backends.cudnn.benchmark = True
    
    # Enable MPS optimizations
    if torch.backends.mps.is_available():
        # Use Metal Performance Shaders graph optimization
        torch.mps.set_per_process_memory_fraction(0.0)  # Let MPS manage memory
        
def profile_memory():
    """Profile memory usage."""
    if torch.backends.mps.is_available():
        # MPS memory profiling
        current = torch.mps.current_allocated_memory() / 1e9
        peak = torch.mps.driver_allocated_memory() / 1e9
        return {"current_gb": current, "peak_gb": peak, "device": "mps"}
    elif torch.cuda.is_available():
        current = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        return {"current_gb": current, "peak_gb": peak, "device": "cuda"}
    else:
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        return {"current_gb": memory_info.rss / 1e9, "device": "cpu"}

def get_optimal_dataloader_config() -> dict:
    """Get optimal DataLoader configuration for current device."""
    device = get_device()
    
    if device.type == "mps":
        # Apple Silicon optimizations
        return {
            "pin_memory": False,  # Not supported on MPS
            "num_workers": 4,     # Fewer workers for unified memory
            "persistent_workers": True,  # Keep workers alive
            "prefetch_factor": 2,        # Prefetch batches
        }
    elif device.type == "cuda":
        # NVIDIA GPU optimizations
        return {
            "pin_memory": True,   # Faster GPU transfers
            "num_workers": 8,     # More workers for data loading
            "persistent_workers": True,
            "prefetch_factor": 4,
        }
    else:
        # CPU fallback
        return {
            "pin_memory": False,
            "num_workers": 4,
            "persistent_workers": False,
            "prefetch_factor": 2,
        }

def configure_for_device():
    """Configure PyTorch optimally for the current device."""
    device = get_device()
    
    if device.type == "mps":
        print("🍎 Configuring for Apple Silicon (MPS)")
        # MPS-specific optimizations
        torch.set_float32_matmul_precision('high')
        
        # Set memory fraction if available
        if hasattr(torch.mps, 'set_per_process_memory_fraction'):
            torch.mps.set_per_process_memory_fraction(0.0)  # Auto-manage
            
    elif device.type == "cuda":
        print("🟢 Configuring for NVIDIA GPU (CUDA)")
        # CUDA optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
    else:
        print("💻 Configuring for CPU")
        # CPU optimizations
        torch.set_num_threads(torch.get_num_threads())
    
    # Global optimizations
    enable_fast_inference()

def fix_compiled_state_dict(state_dict):
    """Remove _orig_mod. prefix from torch.compile state dict keys."""
    if not any(key.startswith('_orig_mod.') for key in state_dict.keys()):
        return state_dict
    
    fixed_dict = {}
    for key, value in state_dict.items():
        if key.startswith('_orig_mod.'):
            new_key = key[len('_orig_mod.'):]
            fixed_dict[new_key] = value
        else:
            fixed_dict[key] = value
    
    return fixed_dict