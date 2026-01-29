# H-FNO-MultiPhysics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**Hybrid Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction**

This repository contains the official implementation of H-FNO (Hybrid Fourier Neural Operator) for fast multi-physics sensor response prediction, as described in our paper:

> **Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction: Applications in Thermal, Acoustic, and Flow Measurement Systems**
> 
> Ali Sayghe, Mohammed Mousa, Salem Batiyah, and Abdulrahman Husawi
> 
> *Sensors* (MDPI), 2026

---

## 🚀 Key Features

- **Hybrid FNO Architecture**: Combines global spectral convolutions with local convolutional branches
- **Multi-Physics Support**: Thermal, acoustic, and flow sensor response prediction
- **Massive Speedups**: 4,000× to 31,000× faster than traditional FEM/CFD simulations
- **Resolution Invariance**: Train on coarse grids, predict on fine grids
- **Easy to Use**: Simple API for training and inference

---

## 📊 Performance Summary

| Sensor Type | R² Score | Mean Error | Speedup | Inference Time |
|-------------|----------|------------|---------|----------------|
| Thermal (RTD) | 0.987 | 1.2% | 8,300× vs FEM | 15.3 ms |
| Acoustic (Array) | 0.979 | 1.9% | 4,000× vs BEM | 11.2 ms |
| Flow (Orifice) | 0.973 | 2.4% | 31,000× vs CFD | 28.7 ms |

---

## 🏗️ Architecture

The H-FNO architecture combines three parallel paths in each layer:

```
Input a(x) → [Lifting] → [H-FNO Layer 1] → ... → [H-FNO Layer L] → [Projection] → Output u(x)

Each H-FNO Layer:
    ┌─────────────────┬─────────────────┬─────────────────┐
    │   FFT → R → iFFT │       W        │   Conv 3×3      │
    │   (Global)       │   (Linear)     │   (Local)       │
    └─────────────────┴─────────────────┴─────────────────┘
                              ↓
                         Addition + GELU
```

---

## 📁 Repository Structure

```
H-FNO-MultiPhysics/
├── hfno/                    # Main package
│   ├── __init__.py
│   ├── models.py            # H-FNO model architecture
│   ├── data.py              # Data loading utilities
│   ├── train.py             # Training functions
│   └── utils.py             # Utility functions
├── configs/                 # Configuration files
│   ├── thermal.yaml
│   ├── acoustic.yaml
│   └── flow.yaml
├── examples/                # Training examples
│   └── train_thermal.py
├── notebooks/               # Jupyter notebooks
│   └── 01_quick_start.ipynb
├── tests/                   # Unit tests
│   └── test_models.py
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

---

## 🔧 Installation

### Option 1: Install from Source

```bash
# Clone the repository
git clone https://github.com/FNO-Sensor/H-FNO-MultiPhysics.git
cd H-FNO-MultiPhysics

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

### Option 2: Install Dependencies Only

```bash
pip install torch numpy scipy h5py pyyaml matplotlib tqdm tensorboard
```

---

## 📖 Quick Start

### 1. Create a Model

```python
from hfno import HFNO, HFNOConfig

# Configure the model
config = HFNOConfig(
    in_channels=4,        # Input channels
    out_channels=1,       # Output channels
    hidden_channels=64,   # Hidden layer width
    num_layers=4,         # Number of H-FNO layers
    num_modes=12,         # Fourier modes
    use_local_conv=True   # Enable hybrid architecture
)

# Create model
model = HFNO(config)
print(f"Parameters: {model.count_parameters():,}")
```

### 2. Train a Model

```python
from hfno import Trainer, TrainingConfig
from hfno.data import create_dataloaders

# Create dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    "path/to/data.h5",
    batch_size=32
)

# Configure training
train_config = TrainingConfig(
    epochs=500,
    learning_rate=1e-3,
    scheduler="cosine"
)

# Train
trainer = Trainer(model, train_loader, val_loader, train_config)
history = trainer.train()
```

### 3. Make Predictions

```python
import torch

model.eval()
with torch.no_grad():
    prediction = model(input_tensor)
```

---

## 🔬 Reproducing Paper Results

```bash
# Thermal sensor case study
python examples/train_thermal.py --config configs/thermal.yaml

# Or with custom parameters
python examples/train_thermal.py --epochs 500 --batch_size 32 --lr 0.001
```

---

## 📈 Monitoring Training

```bash
tensorboard --logdir runs/
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📄 Citation

If you use this code, please cite our paper:

```bibtex
@article{sayghe2026fourier,
  title={Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction: 
         Applications in Thermal, Acoustic, and Flow Measurement Systems},
  author={Sayghe, Ali and Mousa, Mohammed and Batiyah, Salem and Husawi, Abdulrahman},
  journal={Sensors},
  volume={26},
  number={X},
  pages={XXX},
  year={2026},
  publisher={MDPI}
}
```

---

## 📧 Contact

- **Ali Sayghe** - [Sayghea@rcjy.edu.sa](mailto:Sayghea@rcjy.edu.sa)
- Yanbu Industrial College, Saudi Arabia

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Yanbu Industrial College for computational resources
- The neural operator community for foundational work on FNO
