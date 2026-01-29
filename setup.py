#!/usr/bin/env python
"""Setup script for H-FNO-MultiPhysics package."""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

# Read requirements
requirements = []
with open("requirements.txt", "r") as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("-"):
            # Remove version specifiers for optional dependencies
            if "optional" not in line.lower():
                requirements.append(line.split("#")[0].strip())

setup(
    name="hfno",
    version="1.0.0",
    author="Ali Sayghe, Mohammed Mousa, Salem Batiyah, Abdulrahman Husawi",
    author_email="Sayghea@rcjy.edu.sa",
    description="Hybrid Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/FNO-Sensor/H-FNO-MultiPhysics",
    project_urls={
        "Bug Tracker": "https://github.com/FNO-Sensor/H-FNO-MultiPhysics/issues",
        "Documentation": "https://github.com/FNO-Sensor/H-FNO-MultiPhysics#readme",
        "Source Code": "https://github.com/FNO-Sensor/H-FNO-MultiPhysics",
    },
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "h5py>=3.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.62.0",
        "matplotlib>=3.5.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "isort>=5.10.0",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "ipywidgets>=7.6.0",
        ],
        "tensorboard": [
            "tensorboard>=2.10.0",
        ],
    },
    keywords=[
        "fourier-neural-operator",
        "neural-operator",
        "physics-informed",
        "sensor-modeling",
        "surrogate-model",
        "deep-learning",
        "pytorch",
    ],
    include_package_data=True,
    zip_safe=False,
)
