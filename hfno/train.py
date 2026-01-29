"""
Training Utilities for H-FNO

This module provides training functionality including:
    - Trainer class for model training
    - Physics-informed loss functions
    - Learning rate scheduling
    - Checkpointing and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Callable, Tuple
from pathlib import Path
import logging
import time
from tqdm import tqdm
import json

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    
    # Training parameters
    epochs: int = 500
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    
    # Learning rate schedule
    scheduler: str = "cosine"  # "cosine", "step", "plateau", "none"
    scheduler_patience: int = 20
    scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    warmup_epochs: int = 10
    
    # Loss function
    loss_fn: str = "mse"  # "mse", "l1", "huber", "physics"
    physics_weight: float = 0.1  # Weight for physics loss
    
    # Regularization
    gradient_clip: float = 1.0
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 50
    save_best: bool = True
    
    # Logging
    log_dir: str = "runs"
    log_every: int = 10
    
    # Early stopping
    early_stopping: bool = True
    patience: int = 50
    
    # Device
    device: str = "auto"  # "auto", "cuda", "cpu"
    
    # Reproducibility
    seed: int = 42


class PhysicsInformedLoss(nn.Module):
    """
    Physics-informed loss combining data loss and PDE residual.
    
    For thermal problems: ∇²T = 0 (Laplace equation)
    For acoustic problems: ∇²p + k²p = 0 (Helmholtz equation)
    For flow problems: ∇·u = 0 (continuity)
    """
    
    def __init__(
        self,
        data_weight: float = 1.0,
        physics_weight: float = 0.1,
        physics_type: str = "laplace",
    ):
        super().__init__()
        self.data_weight = data_weight
        self.physics_weight = physics_weight
        self.physics_type = physics_type
        self.mse = nn.MSELoss()
    
    def compute_laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """Compute Laplacian using finite differences."""
        # Pad for boundary handling
        u_pad = nn.functional.pad(u, (1, 1, 1, 1), mode='replicate')
        
        # Second derivatives
        d2u_dx2 = u_pad[:, :, 1:-1, 2:] - 2*u_pad[:, :, 1:-1, 1:-1] + u_pad[:, :, 1:-1, :-2]
        d2u_dy2 = u_pad[:, :, 2:, 1:-1] - 2*u_pad[:, :, 1:-1, 1:-1] + u_pad[:, :, :-2, 1:-1]
        
        return d2u_dx2 + d2u_dy2
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.
        
        Args:
            pred: Model predictions
            target: Ground truth
            
        Returns:
            Total loss and dictionary of individual losses
        """
        # Data loss
        data_loss = self.mse(pred, target)
        
        # Physics loss
        if self.physics_type == "laplace":
            laplacian = self.compute_laplacian(pred)
            physics_loss = torch.mean(laplacian ** 2)
        else:
            physics_loss = torch.tensor(0.0, device=pred.device)
        
        # Total loss
        total_loss = self.data_weight * data_loss + self.physics_weight * physics_loss
        
        losses = {
            "total": total_loss.item(),
            "data": data_loss.item(),
            "physics": physics_loss.item(),
        }
        
        return total_loss, losses


class Trainer:
    """
    Trainer class for H-FNO models.
    
    Handles training loop, validation, checkpointing, and logging.
    
    Args:
        model: The model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Set device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
        
        self.model = self.model.to(self.device)
        logger.info(f"Using device: {self.device}")
        
        # Setup loss function
        self._setup_loss()
        
        # Setup optimizer
        self._setup_optimizer()
        
        # Setup scheduler
        self._setup_scheduler()
        
        # Setup logging
        self._setup_logging()
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {"train_loss": [], "val_loss": [], "lr": []}
    
    def _setup_loss(self):
        """Setup loss function."""
        if self.config.loss_fn == "mse":
            self.criterion = nn.MSELoss()
        elif self.config.loss_fn == "l1":
            self.criterion = nn.L1Loss()
        elif self.config.loss_fn == "huber":
            self.criterion = nn.HuberLoss()
        elif self.config.loss_fn == "physics":
            self.criterion = PhysicsInformedLoss(
                physics_weight=self.config.physics_weight
            )
        else:
            raise ValueError(f"Unknown loss function: {self.config.loss_fn}")
    
    def _setup_optimizer(self):
        """Setup optimizer."""
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler."""
        if self.config.scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs,
                eta_min=self.config.min_lr,
            )
        elif self.config.scheduler == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.scheduler_patience,
                gamma=self.config.scheduler_factor,
            )
        elif self.config.scheduler == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config.scheduler_factor,
                patience=self.config.scheduler_patience,
                min_lr=self.config.min_lr,
            )
        else:
            self.scheduler = None
    
    def _setup_logging(self):
        """Setup TensorBoard logging."""
        log_dir = Path(self.config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        
        # Create checkpoint directory
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(self.device), y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            pred = self.model(x)
            
            # Compute loss
            if isinstance(self.criterion, PhysicsInformedLoss):
                loss, _ = self.criterion(pred, y)
            else:
                loss = self.criterion(pred, y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        
        for x, y in self.val_loader:
            x, y = x.to(self.device), y.to(self.device)
            pred = self.model(x)
            
            if isinstance(self.criterion, PhysicsInformedLoss):
                loss, _ = self.criterion(pred, y)
            else:
                loss = self.criterion(pred, y)
            
            total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, epochs: Optional[int] = None) -> Dict[str, List[float]]:
        """
        Full training loop.
        
        Args:
            epochs: Number of epochs (overrides config if provided)
            
        Returns:
            Training history
        """
        epochs = epochs or self.config.epochs
        logger.info(f"Starting training for {epochs} epochs")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            self.epoch = epoch + 1
            
            # Training
            train_loss = self.train_epoch()
            
            # Validation
            val_loss = self.validate()
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Log metrics
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(current_lr)
            
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)
            self.writer.add_scalar("LR", current_lr, epoch)
            
            # Print progress
            if epoch % self.config.log_every == 0:
                logger.info(
                    f"Epoch {epoch}/{epochs} | "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_loss:.6f} | "
                    f"LR: {current_lr:.2e}"
                )
            
            # Save checkpoint
            if epoch % self.config.save_every == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch}.pt")
            
            # Save best model
            if self.config.save_best and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint("best_model.pt")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.config.early_stopping and self.patience_counter >= self.config.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time/60:.2f} minutes")
        
        self.writer.close()
        return self.history
    
    def save_checkpoint(self, filename: str):
        """Save a checkpoint."""
        checkpoint_path = Path(self.config.checkpoint_dir) / filename
        
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
            "config": self.config.__dict__,
        }
        
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, filename: str):
        """Load a checkpoint."""
        checkpoint_path = Path(self.config.checkpoint_dir) / filename
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]
        
        if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        logger.info(f"Loaded checkpoint from {checkpoint_path}")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    **kwargs
) -> Tuple[nn.Module, Dict]:
    """
    Convenience function to train a model.
    
    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        **kwargs: Training configuration parameters
        
    Returns:
        Trained model and training history
    """
    config = TrainingConfig(**kwargs)
    trainer = Trainer(model, train_loader, val_loader, config)
    history = trainer.train()
    return model, history


if __name__ == "__main__":
    # Test training
    from models import HFNO, HFNOConfig
    from data import generate_synthetic_data, SensorDataset, create_dataloaders
    
    logging.basicConfig(level=logging.INFO)
    
    # Generate test data
    print("Generating test data...")
    generate_synthetic_data(n_samples=200, save_path="test_train_data.h5")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        "test_train_data.h5",
        batch_size=16,
    )
    
    # Create model
    config = HFNOConfig(in_channels=4, out_channels=1, num_layers=2)
    model = HFNO(config)
    
    # Train
    print("Training...")
    train_config = TrainingConfig(epochs=10, log_every=1)
    trainer = Trainer(model, train_loader, val_loader, train_config)
    history = trainer.train()
    
    print("Training complete!")
    
    # Clean up
    Path("test_train_data.h5").unlink()
