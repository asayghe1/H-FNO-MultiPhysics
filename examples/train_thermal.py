#!/usr/bin/env python
"""
Training Script for Thermal Sensor H-FNO Model

This script trains an H-FNO model for thermal sensor (RTD) response prediction.

Usage:
    python train_thermal.py --config configs/thermal.yaml
    python train_thermal.py --epochs 100 --batch_size 16
"""

import argparse
import logging
import yaml
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from hfno import HFNO, HFNOConfig
from hfno.data import create_dataloaders, generate_synthetic_data
from hfno.train import Trainer, TrainingConfig
from hfno.utils import set_seed, get_device, model_summary, plot_training_history

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = {}
    
    # Override with command line arguments
    seed = args.seed or config.get('seed', 42)
    set_seed(seed)
    
    # Device
    device = get_device(args.device or config.get('hardware', {}).get('device', 'auto'))
    
    # Data path
    data_path = args.data_path or config.get('data', {}).get('data_path', 'data/thermal')
    
    # Check if data exists, otherwise generate synthetic data
    data_path = Path(data_path)
    if not data_path.exists():
        logger.warning(f"Data not found at {data_path}. Generating synthetic data...")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate_synthetic_data(
            n_samples=1000,
            resolution=64,
            in_channels=4,
            out_channels=1,
            save_path=data_path / "thermal_data.h5"
        )
        data_path = data_path / "thermal_data.h5"
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    batch_size = args.batch_size or config.get('training', {}).get('batch_size', 32)
    train_loader, val_loader, test_loader = create_dataloaders(
        data_path,
        batch_size=batch_size,
        train_ratio=config.get('data', {}).get('train_ratio', 0.8),
        val_ratio=config.get('data', {}).get('val_ratio', 0.1),
        num_workers=config.get('hardware', {}).get('num_workers', 4),
        seed=seed,
    )
    
    # Create model
    logger.info("Creating H-FNO model...")
    model_config = config.get('model', {})
    hfno_config = HFNOConfig(
        in_channels=model_config.get('in_channels', 4),
        out_channels=model_config.get('out_channels', 1),
        hidden_channels=model_config.get('hidden_channels', 64),
        num_layers=model_config.get('num_layers', 4),
        num_modes=model_config.get('num_modes', 12),
        use_local_conv=model_config.get('use_local_conv', True),
        local_kernel_size=model_config.get('local_kernel_size', 3),
        dropout=model_config.get('dropout', 0.0),
        activation=model_config.get('activation', 'gelu'),
    )
    model = HFNO(hfno_config)
    
    # Model summary
    logger.info(f"Model parameters: {model.count_parameters():,}")
    
    # Training configuration
    train_config = config.get('training', {})
    training_config = TrainingConfig(
        epochs=args.epochs or train_config.get('epochs', 500),
        batch_size=batch_size,
        learning_rate=args.lr or train_config.get('learning_rate', 1e-3),
        weight_decay=train_config.get('weight_decay', 1e-4),
        scheduler=train_config.get('scheduler', 'cosine'),
        min_lr=train_config.get('min_lr', 1e-6),
        gradient_clip=train_config.get('gradient_clip', 1.0),
        loss_fn=train_config.get('loss_fn', 'mse'),
        checkpoint_dir=config.get('checkpoint', {}).get('save_dir', 'checkpoints/thermal'),
        log_dir=config.get('logging', {}).get('log_dir', 'runs/thermal'),
        save_every=config.get('checkpoint', {}).get('save_every', 50),
        save_best=config.get('checkpoint', {}).get('save_best', True),
        early_stopping=config.get('early_stopping', {}).get('enabled', True),
        patience=config.get('early_stopping', {}).get('patience', 50),
        device=str(device),
        seed=seed,
    )
    
    # Create trainer and train
    logger.info("Starting training...")
    trainer = Trainer(model, train_loader, val_loader, training_config)
    history = trainer.train()
    
    # Save final model
    trainer.save_checkpoint("final_model.pt")
    
    # Plot training history
    plot_training_history(history, save_path="training_history.png")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            test_loss += torch.nn.functional.mse_loss(pred, y).item()
    
    test_loss /= len(test_loader)
    logger.info(f"Test Loss: {test_loss:.6f}")
    
    logger.info("Training complete!")
    
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train H-FNO for thermal sensor prediction")
    
    parser.add_argument("--config", type=str, default="configs/thermal.yaml",
                        help="Path to configuration file")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to training data")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=None,
                        help="Learning rate")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu/auto)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    
    args = parser.parse_args()
    main(args)
