"""
Hybrid Fourier Neural Operator (H-FNO) Models

This module implements the H-FNO architecture for multi-physics sensor response prediction.

Architecture:
    Input a(x) → Lifting → [H-FNO Layers] × L → Projection → Output u(x)

Each H-FNO layer combines:
    1. Global spectral convolution (FFT → R → iFFT)
    2. Local linear transformation (W)
    3. Local convolution (3×3 Conv)

Author: Ali Sayghe et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import math


@dataclass
class HFNOConfig:
    """Configuration for H-FNO model."""
    
    # Input/Output dimensions
    in_channels: int = 4          # Input channels (e.g., x, y, z, parameters)
    out_channels: int = 1         # Output channels (e.g., temperature, pressure)
    
    # Architecture
    hidden_channels: int = 64     # Hidden layer width
    num_layers: int = 4           # Number of H-FNO layers
    num_modes: int = 12           # Fourier modes to keep
    modes1: Optional[int] = None  # Modes in dimension 1 (defaults to num_modes)
    modes2: Optional[int] = None  # Modes in dimension 2 (defaults to num_modes)
    modes3: Optional[int] = None  # Modes in dimension 3 (for 3D)
    
    # Hybrid architecture options
    use_local_conv: bool = True   # Enable local convolution branch
    local_kernel_size: int = 3    # Local convolution kernel size
    
    # Regularization
    dropout: float = 0.0          # Dropout rate
    
    # Activation
    activation: str = "gelu"      # Activation function
    
    # Dimension
    dim: int = 2                  # Spatial dimension (2 or 3)
    
    def __post_init__(self):
        if self.modes1 is None:
            self.modes1 = self.num_modes
        if self.modes2 is None:
            self.modes2 = self.num_modes
        if self.dim == 3 and self.modes3 is None:
            self.modes3 = self.num_modes


@dataclass
class FNOConfig:
    """Configuration for standard FNO model (without hybrid architecture)."""
    
    in_channels: int = 4
    out_channels: int = 1
    hidden_channels: int = 64
    num_layers: int = 4
    num_modes: int = 12
    modes1: Optional[int] = None
    modes2: Optional[int] = None
    dropout: float = 0.0
    activation: str = "gelu"
    
    def __post_init__(self):
        if self.modes1 is None:
            self.modes1 = self.num_modes
        if self.modes2 is None:
            self.modes2 = self.num_modes


class SpectralConv2d(nn.Module):
    """2D Spectral Convolution Layer using FFT."""
    
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        
        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
    
    def compl_mul2d(self, input: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", input, weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x_ft = torch.fft.rfft2(x)
        
        out_ft = torch.zeros(
            batch_size, self.out_channels, x.size(-2), x.size(-1) // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )
        
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2
        )
        
        return torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))


class SpectralConv3d(nn.Module):
    """3D Spectral Convolution Layer using FFT."""
    
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        
        self.scale = 1 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights3 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
        self.weights4 = nn.Parameter(
            self.scale * torch.rand(in_channels, out_channels, modes1, modes2, modes3, dtype=torch.cfloat)
        )
    
    def compl_mul3d(self, input: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        
        out_ft = torch.zeros(
            batch_size, self.out_channels, x.size(-3), x.size(-2), x.size(-1) // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )
        
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1
        )
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2
        )
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3
        )
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = self.compl_mul3d(
            x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4
        )
        
        return torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))


class HybridFourierLayer2d(nn.Module):
    """
    Hybrid Fourier Layer (2D) combining spectral and local convolutions.
    
    Output = σ(Spectral(x) + Linear(x) + LocalConv(x))
    """
    
    def __init__(
        self,
        channels: int,
        modes1: int,
        modes2: int,
        kernel_size: int = 3,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_local_conv: bool = True
    ):
        super().__init__()
        self.use_local_conv = use_local_conv
        
        # Spectral convolution (global path)
        self.spectral_conv = SpectralConv2d(channels, channels, modes1, modes2)
        
        # Linear transformation (W)
        self.linear = nn.Conv2d(channels, channels, 1)
        
        # Local convolution (high-frequency path)
        if use_local_conv:
            padding = kernel_size // 2
            self.local_conv = nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels),
                nn.Conv2d(channels, channels, 1)
            )
        
        # Activation
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        else:
            self.activation = nn.GELU()
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.spectral_conv(x)
        x2 = self.linear(x)
        
        if self.use_local_conv:
            x3 = self.local_conv(x)
            x = x1 + x2 + x3
        else:
            x = x1 + x2
        
        return self.dropout(self.activation(x))


class HybridFourierLayer3d(nn.Module):
    """Hybrid Fourier Layer for 3D data."""
    
    def __init__(
        self,
        channels: int,
        modes1: int,
        modes2: int,
        modes3: int,
        kernel_size: int = 3,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_local_conv: bool = True
    ):
        super().__init__()
        self.use_local_conv = use_local_conv
        
        self.spectral_conv = SpectralConv3d(channels, channels, modes1, modes2, modes3)
        self.linear = nn.Conv3d(channels, channels, 1)
        
        if use_local_conv:
            padding = kernel_size // 2
            self.local_conv = nn.Sequential(
                nn.Conv3d(channels, channels, kernel_size, padding=padding, groups=channels),
                nn.Conv3d(channels, channels, 1)
            )
        
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            self.activation = nn.GELU()
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.spectral_conv(x)
        x2 = self.linear(x)
        
        if self.use_local_conv:
            x3 = self.local_conv(x)
            x = x1 + x2 + x3
        else:
            x = x1 + x2
        
        return self.dropout(self.activation(x))


class HFNO(nn.Module):
    """
    Hybrid Fourier Neural Operator for multi-physics sensor response prediction.
    
    Architecture:
        Input → Lifting → [H-FNO Layers] × L → Projection → Output
    
    Args:
        config: HFNOConfig object with model parameters
    
    Example:
        >>> config = HFNOConfig(in_channels=4, out_channels=1, num_layers=4)
        >>> model = HFNO(config)
        >>> x = torch.randn(8, 4, 64, 64)  # (batch, channels, height, width)
        >>> y = model(x)  # (batch, 1, 64, 64)
    """
    
    def __init__(self, config: HFNOConfig):
        super().__init__()
        self.config = config
        self.dim = config.dim
        
        # Lifting layer: input channels → hidden channels
        if config.dim == 2:
            self.lifting = nn.Conv2d(config.in_channels, config.hidden_channels, 1)
        else:
            self.lifting = nn.Conv3d(config.in_channels, config.hidden_channels, 1)
        
        # H-FNO layers
        self.layers = nn.ModuleList()
        for _ in range(config.num_layers):
            if config.dim == 2:
                layer = HybridFourierLayer2d(
                    channels=config.hidden_channels,
                    modes1=config.modes1,
                    modes2=config.modes2,
                    kernel_size=config.local_kernel_size,
                    activation=config.activation,
                    dropout=config.dropout,
                    use_local_conv=config.use_local_conv
                )
            else:
                layer = HybridFourierLayer3d(
                    channels=config.hidden_channels,
                    modes1=config.modes1,
                    modes2=config.modes2,
                    modes3=config.modes3,
                    kernel_size=config.local_kernel_size,
                    activation=config.activation,
                    dropout=config.dropout,
                    use_local_conv=config.use_local_conv
                )
            self.layers.append(layer)
        
        # Projection layer: hidden channels → output channels
        if config.dim == 2:
            self.projection = nn.Sequential(
                nn.Conv2d(config.hidden_channels, config.hidden_channels // 2, 1),
                nn.GELU(),
                nn.Conv2d(config.hidden_channels // 2, config.out_channels, 1)
            )
        else:
            self.projection = nn.Sequential(
                nn.Conv3d(config.hidden_channels, config.hidden_channels // 2, 1),
                nn.GELU(),
                nn.Conv3d(config.hidden_channels // 2, config.out_channels, 1)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, in_channels, *spatial_dims)
            
        Returns:
            Output tensor of shape (batch, out_channels, *spatial_dims)
        """
        # Lifting
        x = self.lifting(x)
        
        # H-FNO layers
        for layer in self.layers:
            x = layer(x)
        
        # Projection
        x = self.projection(x)
        
        return x
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_memory_usage(self) -> float:
        """Estimate GPU memory usage in MB."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / 1024 / 1024


class FNO(nn.Module):
    """
    Standard Fourier Neural Operator (without hybrid architecture).
    
    For comparison with H-FNO.
    """
    
    def __init__(self, config: FNOConfig):
        super().__init__()
        self.config = config
        
        self.lifting = nn.Conv2d(config.in_channels, config.hidden_channels, 1)
        
        self.layers = nn.ModuleList()
        for _ in range(config.num_layers):
            layer = HybridFourierLayer2d(
                channels=config.hidden_channels,
                modes1=config.modes1,
                modes2=config.modes2,
                activation=config.activation,
                dropout=config.dropout,
                use_local_conv=False  # Standard FNO without local conv
            )
            self.layers.append(layer)
        
        self.projection = nn.Sequential(
            nn.Conv2d(config.hidden_channels, config.hidden_channels // 2, 1),
            nn.GELU(),
            nn.Conv2d(config.hidden_channels // 2, config.out_channels, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lifting(x)
        for layer in self.layers:
            x = layer(x)
        return self.projection(x)
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(model_type: str = "hfno", **kwargs) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: "hfno" or "fno"
        **kwargs: Model configuration parameters
        
    Returns:
        Initialized model
    """
    if model_type.lower() == "hfno":
        config = HFNOConfig(**kwargs)
        return HFNO(config)
    elif model_type.lower() == "fno":
        config = FNOConfig(**kwargs)
        return FNO(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test the models
    print("Testing H-FNO model...")
    
    config = HFNOConfig(
        in_channels=4,
        out_channels=1,
        hidden_channels=64,
        num_layers=4,
        num_modes=12
    )
    model = HFNO(config)
    
    x = torch.randn(2, 4, 64, 64)
    y = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Memory: {model.get_memory_usage():.2f} MB")
