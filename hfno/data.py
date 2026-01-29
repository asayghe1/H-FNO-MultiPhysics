"""
Dataset Classes for H-FNO Multi-Physics Sensor Response Prediction

This module provides dataset classes for loading and preprocessing sensor simulation data.

Supported sensor types:
    - Thermal (RTD sensors)
    - Acoustic (microphone arrays)
    - Flow (orifice plate sensors)

Data format: HDF5 files with input/output pairs
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import h5py
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union
import logging

logger = logging.getLogger(__name__)


class SensorDataset(Dataset):
    """
    Base dataset class for sensor simulation data.
    
    Loads input-output pairs from HDF5 files and applies preprocessing.
    
    Args:
        data_path: Path to HDF5 file or directory containing data
        input_key: Key for input data in HDF5 file
        output_key: Key for output data in HDF5 file
        normalize: Whether to normalize data
        transform: Optional transform to apply to data
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        input_key: str = "inputs",
        output_key: str = "outputs",
        normalize: bool = True,
        transform: Optional[callable] = None,
    ):
        self.data_path = Path(data_path)
        self.input_key = input_key
        self.output_key = output_key
        self.normalize = normalize
        self.transform = transform
        
        # Load data
        self._load_data()
        
        # Compute normalization statistics
        if normalize:
            self._compute_stats()
    
    def _load_data(self):
        """Load data from HDF5 file."""
        if self.data_path.is_file():
            with h5py.File(self.data_path, 'r') as f:
                self.inputs = torch.tensor(f[self.input_key][:], dtype=torch.float32)
                self.outputs = torch.tensor(f[self.output_key][:], dtype=torch.float32)
        else:
            # Load from directory of files
            input_list = []
            output_list = []
            for file_path in sorted(self.data_path.glob("*.h5")):
                with h5py.File(file_path, 'r') as f:
                    input_list.append(f[self.input_key][:])
                    output_list.append(f[self.output_key][:])
            self.inputs = torch.tensor(np.concatenate(input_list), dtype=torch.float32)
            self.outputs = torch.tensor(np.concatenate(output_list), dtype=torch.float32)
        
        logger.info(f"Loaded {len(self.inputs)} samples from {self.data_path}")
        logger.info(f"Input shape: {self.inputs.shape}, Output shape: {self.outputs.shape}")
    
    def _compute_stats(self):
        """Compute mean and std for normalization."""
        self.input_mean = self.inputs.mean(dim=(0, 2, 3), keepdim=True)
        self.input_std = self.inputs.std(dim=(0, 2, 3), keepdim=True) + 1e-8
        self.output_mean = self.outputs.mean(dim=(0, 2, 3), keepdim=True)
        self.output_std = self.outputs.std(dim=(0, 2, 3), keepdim=True) + 1e-8
    
    def __len__(self) -> int:
        return len(self.inputs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[idx]
        y = self.outputs[idx]
        
        if self.normalize:
            x = (x - self.input_mean.squeeze(0)) / self.input_std.squeeze(0)
            y = (y - self.output_mean.squeeze(0)) / self.output_std.squeeze(0)
        
        if self.transform:
            x, y = self.transform(x, y)
        
        return x, y
    
    def denormalize_output(self, y: torch.Tensor) -> torch.Tensor:
        """Denormalize output tensor."""
        if self.normalize:
            return y * self.output_std.squeeze(0) + self.output_mean.squeeze(0)
        return y
    
    def get_stats(self) -> Dict[str, torch.Tensor]:
        """Return normalization statistics."""
        return {
            "input_mean": self.input_mean,
            "input_std": self.input_std,
            "output_mean": self.output_mean,
            "output_std": self.output_std,
        }


class ThermalSensorDataset(SensorDataset):
    """
    Dataset for thermal sensor (RTD) simulations.
    
    Input channels:
        - x, y, z coordinates (3 channels)
        - Thermal conductivity field (1 channel)
        - Boundary temperature (1 channel)
        
    Output:
        - Temperature field (1 channel)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        resolution: int = 64,
        **kwargs
    ):
        self.resolution = resolution
        super().__init__(data_path, **kwargs)
    
    def _load_data(self):
        """Load thermal sensor data with coordinate grids."""
        super()._load_data()
        
        # Add coordinate channels if not present
        if self.inputs.shape[1] < 3:
            self._add_coordinate_grid()
    
    def _add_coordinate_grid(self):
        """Add x, y, z coordinate grids to inputs."""
        n_samples = len(self.inputs)
        h, w = self.inputs.shape[-2:]
        
        # Create coordinate grids
        x = torch.linspace(0, 1, w)
        y = torch.linspace(0, 1, h)
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        
        # Expand to batch
        xx = xx.unsqueeze(0).unsqueeze(0).expand(n_samples, 1, -1, -1)
        yy = yy.unsqueeze(0).unsqueeze(0).expand(n_samples, 1, -1, -1)
        
        # Concatenate
        self.inputs = torch.cat([xx, yy, self.inputs], dim=1)


class AcousticSensorDataset(SensorDataset):
    """
    Dataset for acoustic sensor (microphone array) simulations.
    
    Input channels:
        - x, y coordinates (2 channels)
        - Source position (2 channels)
        - Frequency (1 channel)
        
    Output:
        - Pressure field (real and imaginary, 2 channels)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        frequency_range: Tuple[float, float] = (20, 20000),
        **kwargs
    ):
        self.frequency_range = frequency_range
        super().__init__(data_path, **kwargs)


class FlowSensorDataset(SensorDataset):
    """
    Dataset for flow sensor (orifice plate) simulations.
    
    Input channels:
        - x, y coordinates (2 channels)
        - Reynolds number (1 channel)
        - Beta ratio (1 channel)
        
    Output:
        - Velocity field (u, v components, 2 channels)
        - Pressure field (1 channel)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        reynolds_range: Tuple[float, float] = (1000, 50000),
        **kwargs
    ):
        self.reynolds_range = reynolds_range
        super().__init__(data_path, **kwargs)


class DataAugmentation:
    """
    Data augmentation transforms for sensor data.
    
    Includes:
        - Random rotation (90, 180, 270 degrees)
        - Random flip (horizontal, vertical)
        - Random noise injection
    """
    
    def __init__(
        self,
        rotation: bool = True,
        flip: bool = True,
        noise_std: float = 0.0,
    ):
        self.rotation = rotation
        self.flip = flip
        self.noise_std = noise_std
    
    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Random rotation
        if self.rotation and torch.rand(1) > 0.5:
            k = torch.randint(1, 4, (1,)).item()
            x = torch.rot90(x, k, dims=[-2, -1])
            y = torch.rot90(y, k, dims=[-2, -1])
        
        # Random horizontal flip
        if self.flip and torch.rand(1) > 0.5:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        
        # Random vertical flip
        if self.flip and torch.rand(1) > 0.5:
            x = torch.flip(x, dims=[-2])
            y = torch.flip(y, dims=[-2])
        
        # Random noise
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        
        return x, y


def create_dataloaders(
    data_path: Union[str, Path],
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    num_workers: int = 4,
    augmentation: bool = True,
    seed: int = 42,
    **dataset_kwargs
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data_path: Path to dataset
        batch_size: Batch size
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        num_workers: Number of data loading workers
        augmentation: Whether to apply data augmentation
        seed: Random seed for reproducibility
        **dataset_kwargs: Additional arguments for dataset
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Set seed for reproducibility
    torch.manual_seed(seed)
    
    # Create dataset
    transform = DataAugmentation() if augmentation else None
    dataset = SensorDataset(data_path, transform=transform, **dataset_kwargs)
    
    # Split dataset
    n_samples = len(dataset)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [n_train, n_val, n_test]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    logger.info(f"Created dataloaders: train={n_train}, val={n_val}, test={n_test}")
    
    return train_loader, val_loader, test_loader


def generate_synthetic_data(
    n_samples: int = 1000,
    resolution: int = 64,
    in_channels: int = 4,
    out_channels: int = 1,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic sensor data for testing.
    
    Creates random smooth fields using Fourier coefficients.
    
    Args:
        n_samples: Number of samples to generate
        resolution: Grid resolution
        in_channels: Number of input channels
        out_channels: Number of output channels
        save_path: Optional path to save as HDF5
        
    Returns:
        Tuple of (inputs, outputs) tensors
    """
    # Generate random Fourier coefficients
    inputs = torch.zeros(n_samples, in_channels, resolution, resolution)
    outputs = torch.zeros(n_samples, out_channels, resolution, resolution)
    
    for i in range(n_samples):
        # Random input field
        for c in range(in_channels):
            k = torch.randn(resolution // 4, resolution // 4, dtype=torch.cfloat)
            field = torch.fft.irfft2(k, s=(resolution, resolution))
            inputs[i, c] = field
        
        # Output as nonlinear function of input
        combined = inputs[i].sum(dim=0)
        for c in range(out_channels):
            outputs[i, c] = torch.sin(combined) + 0.1 * torch.randn(resolution, resolution)
    
    # Save if path provided
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(save_path, 'w') as f:
            f.create_dataset('inputs', data=inputs.numpy())
            f.create_dataset('outputs', data=outputs.numpy())
        logger.info(f"Saved synthetic data to {save_path}")
    
    return inputs, outputs


if __name__ == "__main__":
    # Test data generation
    logging.basicConfig(level=logging.INFO)
    
    print("Generating synthetic data...")
    inputs, outputs = generate_synthetic_data(
        n_samples=100,
        resolution=64,
        save_path="test_data.h5"
    )
    print(f"Inputs shape: {inputs.shape}")
    print(f"Outputs shape: {outputs.shape}")
    
    # Test dataset
    print("\nTesting dataset...")
    dataset = SensorDataset("test_data.h5")
    x, y = dataset[0]
    print(f"Sample input shape: {x.shape}")
    print(f"Sample output shape: {y.shape}")
    
    # Clean up
    Path("test_data.h5").unlink()
