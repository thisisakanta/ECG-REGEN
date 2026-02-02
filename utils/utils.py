"""
Utility functions for ECG-ReGen
"""

import torch
import numpy as np
import random
import os
from typing import Dict, Any


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def save_config(config: Any, save_path: str):
    """
    Save configuration to file
    
    Args:
        config: Configuration object
        save_path: Path to save config
    """
    import json
    
    config_dict = config.get_config_dict()
    
    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"Config saved to {save_path}")


def load_config(load_path: str) -> Dict[str, Any]:
    """
    Load configuration from file
    
    Args:
        load_path: Path to config file
    
    Returns:
        Configuration dictionary
    """
    import json
    
    with open(load_path, 'r') as f:
        config_dict = json.load(f)
    
    print(f"Config loaded from {load_path}")
    return config_dict


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def create_directories(config):
    """
    Create necessary directories for training
    
    Args:
        config: Configuration object
    """
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.FAISS_INDEX_PATH, exist_ok=True)
    os.makedirs(config.EMBEDDINGS_PATH, exist_ok=True)
    print("Directories created")
