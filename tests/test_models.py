"""
Unit Tests for H-FNO Models

Run with: pytest tests/test_models.py -v
"""

import pytest
import torch
import sys
from pathlib import Path

# Add parent directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from hfno import HFNO, HFNOConfig, FNO, FNOConfig
from hfno.models import SpectralConv2d, SpectralConv3d, HybridFourierLayer2d


class TestSpectralConv2d:
    """Tests for 2D Spectral Convolution."""
    
    def test_output_shape(self):
        """Test that output shape matches input shape."""
        layer = SpectralConv2d(in_channels=32, out_channels=32, modes1=12, modes2=12)
        x = torch.randn(4, 32, 64, 64)
        y = layer(x)
        assert y.shape == x.shape
    
    def test_different_channels(self):
        """Test with different input/output channels."""
        layer = SpectralConv2d(in_channels=16, out_channels=32, modes1=8, modes2=8)
        x = torch.randn(4, 16, 64, 64)
        y = layer(x)
        assert y.shape == (4, 32, 64, 64)
    
    def test_gradient_flow(self):
        """Test that gradients flow through the layer."""
        layer = SpectralConv2d(in_channels=16, out_channels=16, modes1=8, modes2=8)
        x = torch.randn(2, 16, 32, 32, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()


class TestSpectralConv3d:
    """Tests for 3D Spectral Convolution."""
    
    def test_output_shape(self):
        """Test that output shape matches input shape."""
        layer = SpectralConv3d(in_channels=16, out_channels=16, modes1=8, modes2=8, modes3=8)
        x = torch.randn(2, 16, 32, 32, 32)
        y = layer(x)
        assert y.shape == x.shape
    
    def test_gradient_flow(self):
        """Test that gradients flow through the layer."""
        layer = SpectralConv3d(in_channels=8, out_channels=8, modes1=4, modes2=4, modes3=4)
        x = torch.randn(2, 8, 16, 16, 16, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None


class TestHybridFourierLayer2d:
    """Tests for Hybrid Fourier Layer."""
    
    def test_output_shape(self):
        """Test output shape."""
        layer = HybridFourierLayer2d(channels=32, modes1=12, modes2=12)
        x = torch.randn(4, 32, 64, 64)
        y = layer(x)
        assert y.shape == x.shape
    
    def test_without_local_conv(self):
        """Test without local convolution (standard FNO layer)."""
        layer = HybridFourierLayer2d(channels=32, modes1=12, modes2=12, use_local_conv=False)
        x = torch.randn(4, 32, 64, 64)
        y = layer(x)
        assert y.shape == x.shape
    
    def test_different_activations(self):
        """Test different activation functions."""
        for activation in ["gelu", "relu", "silu"]:
            layer = HybridFourierLayer2d(channels=16, modes1=8, modes2=8, activation=activation)
            x = torch.randn(2, 16, 32, 32)
            y = layer(x)
            assert y.shape == x.shape


class TestHFNO:
    """Tests for H-FNO Model."""
    
    def test_basic_forward(self):
        """Test basic forward pass."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=32,
            num_layers=2,
            num_modes=8
        )
        model = HFNO(config)
        x = torch.randn(2, 4, 64, 64)
        y = model(x)
        assert y.shape == (2, 1, 64, 64)
    
    def test_different_resolutions(self):
        """Test with different input resolutions."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=32,
            num_layers=2,
            num_modes=8
        )
        model = HFNO(config)
        
        for resolution in [32, 64, 128]:
            x = torch.randn(2, 4, resolution, resolution)
            y = model(x)
            assert y.shape == (2, 1, resolution, resolution)
    
    def test_gradient_flow(self):
        """Test gradient flow through the model."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=16,
            num_layers=2,
            num_modes=4
        )
        model = HFNO(config)
        x = torch.randn(2, 4, 32, 32, requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
    
    def test_count_parameters(self):
        """Test parameter counting."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=64,
            num_layers=4,
            num_modes=12
        )
        model = HFNO(config)
        params = model.count_parameters()
        assert params > 0
        assert isinstance(params, int)
    
    def test_3d_model(self):
        """Test 3D H-FNO."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=16,
            num_layers=2,
            num_modes=4,
            dim=3
        )
        model = HFNO(config)
        x = torch.randn(2, 4, 16, 16, 16)
        y = model(x)
        assert y.shape == (2, 1, 16, 16, 16)
    
    def test_multiple_output_channels(self):
        """Test with multiple output channels."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=3,
            hidden_channels=32,
            num_layers=2,
            num_modes=8
        )
        model = HFNO(config)
        x = torch.randn(2, 4, 64, 64)
        y = model(x)
        assert y.shape == (2, 3, 64, 64)


class TestFNO:
    """Tests for standard FNO (without hybrid architecture)."""
    
    def test_basic_forward(self):
        """Test basic forward pass."""
        config = FNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=32,
            num_layers=2,
            num_modes=8
        )
        model = FNO(config)
        x = torch.randn(2, 4, 64, 64)
        y = model(x)
        assert y.shape == (2, 1, 64, 64)


class TestModelComparison:
    """Compare H-FNO vs standard FNO."""
    
    def test_hfno_has_more_parameters(self):
        """H-FNO should have more parameters due to local conv."""
        hfno_config = HFNOConfig(
            in_channels=4, out_channels=1,
            hidden_channels=32, num_layers=4, num_modes=12,
            use_local_conv=True
        )
        fno_config = FNOConfig(
            in_channels=4, out_channels=1,
            hidden_channels=32, num_layers=4, num_modes=12
        )
        
        hfno = HFNO(hfno_config)
        fno = FNO(fno_config)
        
        hfno_params = hfno.count_parameters()
        fno_params = fno.count_parameters()
        
        assert hfno_params > fno_params


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestCUDA:
    """Tests that require CUDA."""
    
    def test_gpu_forward(self):
        """Test forward pass on GPU."""
        config = HFNOConfig(
            in_channels=4,
            out_channels=1,
            hidden_channels=32,
            num_layers=2,
            num_modes=8
        )
        model = HFNO(config).cuda()
        x = torch.randn(2, 4, 64, 64).cuda()
        y = model(x)
        assert y.device.type == "cuda"
        assert y.shape == (2, 1, 64, 64)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
