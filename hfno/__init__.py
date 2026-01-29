"""
H-FNO: Hybrid Fourier Neural Operators for Multi-Physics Sensor Response Prediction

A PyTorch implementation of Hybrid Fourier Neural Operators for fast sensor response
prediction in thermal, acoustic, and flow measurement systems.

Author: Ali Sayghe, Mohammed Mousa, Salem Batiyah, Abdulrahman Husawi
Institution: Yanbu Industrial College, Saudi Arabia
License: MIT

Example:
    >>> from hfno import HFNO, HFNOConfig
    >>> config = HFNOConfig(in_channels=4, out_channels=1, num_layers=4)
    >>> model = HFNO(config)
    >>> output = model(input_tensor)
"""

__version__ = "1.0.0"
__author__ = "Ali Sayghe, Mohammed Mousa, Salem Batiyah, Abdulrahman Husawi"
__email__ = "Sayghea@rcjy.edu.sa"

from .models import (
    HFNO,
    HFNOConfig,
    FNO,
    FNOConfig,
    SpectralConv2d,
    SpectralConv3d,
    HybridFourierLayer2d,
    HybridFourierLayer3d,
    create_model,
)
from .data import (
    SensorDataset,
    ThermalSensorDataset,
    AcousticSensorDataset,
    FlowSensorDataset,
    create_dataloaders,
)
from .train import (
    Trainer,
    TrainingConfig,
    PhysicsInformedLoss,
)
from .utils import (
    set_seed,
    get_device,
    load_checkpoint,
    save_checkpoint,
    count_parameters,
)

__all__ = [
    # Version
    "__version__",
    # Models
    "HFNO",
    "HFNOConfig",
    "FNO",
    "FNOConfig",
    "SpectralConv2d",
    "SpectralConv3d",
    "HybridFourierLayer2d",
    "HybridFourierLayer3d",
    "create_model",
    # Data
    "SensorDataset",
    "ThermalSensorDataset",
    "AcousticSensorDataset",
    "FlowSensorDataset",
    "create_dataloaders",
    # Training
    "Trainer",
    "TrainingConfig",
    "PhysicsInformedLoss",
    # Utilities
    "set_seed",
    "get_device",
    "load_checkpoint",
    "save_checkpoint",
    "count_parameters",
]
