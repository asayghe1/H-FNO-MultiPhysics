"""
Utility Functions for H-FNO

This module provides helper functions for:
    - Reproducibility (seed setting)
    - Device management
    - Checkpoint loading/saving
    - Model analysis
    - Visualization
"""

import torch
import torch.nn as nn
import numpy as np
import random
from pathlib import Path
from typing import Optional, Dict, Union, Tuple
import logging
import json
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")


def get_device(device: str = "auto") -> torch.device:
    """
    Get the appropriate device for computation.
    
    Args:
        device: "auto", "cuda", "cpu", or specific device like "cuda:0"
        
    Returns:
        torch.device object
    """
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            logger.info("CUDA not available, using CPU")
    
    return torch.device(device)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
        trainable_only: If True, only count trainable parameters
        
    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_summary(model: nn.Module, input_shape: Tuple[int, ...]) -> Dict:
    """
    Generate a summary of the model.
    
    Args:
        model: PyTorch model
        input_shape: Shape of input tensor (without batch dimension)
        
    Returns:
        Dictionary with model statistics
    """
    device = next(model.parameters()).device
    x = torch.randn(1, *input_shape).to(device)
    
    # Count parameters
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)
    
    # Measure memory
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(x)
        memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    else:
        memory_mb = 0
    
    # Measure inference time
    model.eval()
    with torch.no_grad():
        # Warmup
        for _ in range(10):
            _ = model(x)
        
        # Timing
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        import time
        start = time.time()
        n_runs = 100
        for _ in range(n_runs):
            _ = model(x)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        
        inference_time_ms = (time.time() - start) / n_runs * 1000
    
    summary = {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "memory_mb": memory_mb,
        "inference_time_ms": inference_time_ms,
        "input_shape": input_shape,
    }
    
    return summary


def save_checkpoint(
    model: nn.Module,
    path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    config: Optional[Dict] = None,
    **kwargs
) -> None:
    """
    Save a model checkpoint.
    
    Args:
        model: Model to save
        path: Path to save checkpoint
        optimizer: Optional optimizer state
        scheduler: Optional scheduler state
        epoch: Current epoch
        loss: Current loss value
        config: Model configuration
        **kwargs: Additional data to save
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    
    if epoch is not None:
        checkpoint["epoch"] = epoch
    
    if loss is not None:
        checkpoint["loss"] = loss
    
    if config is not None:
        checkpoint["config"] = config
    
    checkpoint.update(kwargs)
    
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: Union[str, Path],
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: str = "auto",
) -> Dict:
    """
    Load a model checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Optional model to load weights into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load to
        
    Returns:
        Checkpoint dictionary
    """
    device = get_device(device)
    checkpoint = torch.load(path, map_location=device)
    
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Model weights loaded")
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Optimizer state loaded")
    
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info("Scheduler state loaded")
    
    return checkpoint


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        pred: Predictions
        target: Ground truth
        
    Returns:
        Dictionary of metrics
    """
    pred = pred.detach().cpu()
    target = target.detach().cpu()
    
    # MSE
    mse = torch.mean((pred - target) ** 2).item()
    
    # RMSE
    rmse = np.sqrt(mse)
    
    # MAE
    mae = torch.mean(torch.abs(pred - target)).item()
    
    # Relative L2 Error
    rel_l2 = (torch.norm(pred - target) / torch.norm(target)).item()
    
    # R² Score
    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - target.mean()) ** 2)
    r2 = 1 - (ss_res / ss_tot).item()
    
    # Max Error
    max_error = torch.max(torch.abs(pred - target)).item()
    
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "relative_l2": rel_l2,
        "r2": r2,
        "max_error": max_error,
    }


def plot_comparison(
    pred: torch.Tensor,
    target: torch.Tensor,
    input: Optional[torch.Tensor] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Prediction vs Ground Truth",
) -> None:
    """
    Plot comparison between prediction and ground truth.
    
    Args:
        pred: Prediction tensor (C, H, W)
        target: Target tensor (C, H, W)
        input: Optional input tensor
        save_path: Optional path to save figure
        title: Figure title
    """
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    
    if pred.ndim == 3:
        pred = pred[0]  # Take first channel
        target = target[0]
    
    error = np.abs(pred - target)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Prediction
    im1 = axes[0].imshow(pred, cmap='jet')
    axes[0].set_title('Prediction')
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0])
    
    # Ground Truth
    im2 = axes[1].imshow(target, cmap='jet')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1])
    
    # Error
    im3 = axes[2].imshow(error, cmap='hot')
    axes[2].set_title(f'Absolute Error (max={error.max():.4f})')
    axes[2].axis('off')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    plt.close()


def plot_training_history(
    history: Dict[str, list],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Plot training history.
    
    Args:
        history: Dictionary with 'train_loss' and 'val_loss' lists
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].set_yscale('log')
    axes[0].grid(True)
    
    # Learning rate
    if 'lr' in history:
        axes[1].plot(history['lr'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].set_yscale('log')
        axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Figure saved to {save_path}")
    
    plt.close()


def export_onnx(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    save_path: Union[str, Path],
    opset_version: int = 14,
) -> None:
    """
    Export model to ONNX format.
    
    Args:
        model: Model to export
        input_shape: Input shape (with batch dimension)
        save_path: Path to save ONNX model
        opset_version: ONNX opset version
    """
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(input_shape).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        opset_version=opset_version,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'},
        },
    )
    
    logger.info(f"Model exported to ONNX: {save_path}")


if __name__ == "__main__":
    # Test utilities
    logging.basicConfig(level=logging.INFO)
    
    print("Testing utilities...")
    
    # Test seed setting
    set_seed(42)
    
    # Test device
    device = get_device()
    print(f"Device: {device}")
    
    # Test model summary
    from models import HFNO, HFNOConfig
    config = HFNOConfig(in_channels=4, out_channels=1, num_layers=2)
    model = HFNO(config)
    
    summary = model_summary(model, (4, 64, 64))
    print(f"Model summary: {summary}")
    
    # Test metrics
    pred = torch.randn(10, 1, 64, 64)
    target = torch.randn(10, 1, 64, 64)
    metrics = compute_metrics(pred, target)
    print(f"Metrics: {metrics}")
    
    print("All tests passed!")
