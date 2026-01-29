# GitHub Upload Instructions

## Repository: H-FNO-MultiPhysics
**GitHub URL:** https://github.com/FNO-Sensor/H-FNO-MultiPhysics
**Username:** asayghe1

---

## Step 1: Create GitHub Organization and Repository

### Option A: Create via GitHub Website (Recommended for First Time)

1. Go to https://github.com and sign in as `asayghe1`

2. Create the organization `FNO-Sensor`:
   - Click your profile icon → "Your organizations"
   - Click "New organization"
   - Choose the Free plan
   - Organization name: `FNO-Sensor`
   - Contact email: your email
   - Click "Create organization"

3. Create the repository:
   - Go to https://github.com/organizations/FNO-Sensor/repositories/new
   - Repository name: `H-FNO-MultiPhysics`
   - Description: `Hybrid Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction`
   - Make it **Public**
   - Do NOT initialize with README (we have our own)
   - Click "Create repository"

### Option B: Create via GitHub CLI

```bash
# Install GitHub CLI if not installed
# On Ubuntu/Debian:
sudo apt install gh

# On Mac:
brew install gh

# Login to GitHub
gh auth login

# Create organization (if not exists)
# Note: Organizations must be created via web interface

# Create repository
gh repo create FNO-Sensor/H-FNO-MultiPhysics --public --description "Hybrid Fourier Neural Operators for Fast Multi-Physics Sensor Response Prediction"
```

---

## Step 2: Initialize Local Repository and Upload

Open your terminal and run these commands:

```bash
# Navigate to the repository folder
cd H-FNO-MultiPhysics

# Initialize git repository
git init

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: H-FNO for Multi-Physics Sensor Response Prediction

- H-FNO model architecture (models.py)
- Data loading utilities (data.py)  
- Training pipeline (train.py)
- Configuration files for thermal, acoustic, and flow sensors
- Example training scripts
- Quick start Jupyter notebook
- Unit tests
- Documentation and README"

# Add the remote repository
git remote add origin https://github.com/FNO-Sensor/H-FNO-MultiPhysics.git

# Push to GitHub
git branch -M main
git push -u origin main
```

---

## Step 3: Verify Upload

After pushing, verify your repository at:
https://github.com/FNO-Sensor/H-FNO-MultiPhysics

---

## Complete Upload Script

Copy and paste this entire block into your terminal:

```bash
#!/bin/bash

# Change to repository directory
cd H-FNO-MultiPhysics

# Initialize git
git init

# Configure git (replace with your info)
git config user.name "Ali Sayghe"
git config user.email "Sayghea@rcjy.edu.sa"

# Add all files
git add .

# Commit
git commit -m "Initial commit: H-FNO for Multi-Physics Sensor Response Prediction

Features:
- Hybrid Fourier Neural Operator (H-FNO) architecture
- Support for thermal, acoustic, and flow sensors
- 4,000x to 31,000x speedup over traditional methods
- R² scores > 0.97 for all case studies

Contents:
- hfno/ - Main package with models, data, training utilities
- configs/ - YAML configuration files
- examples/ - Training scripts
- notebooks/ - Jupyter notebooks
- tests/ - Unit tests"

# Add remote
git remote add origin https://github.com/FNO-Sensor/H-FNO-MultiPhysics.git

# Push
git branch -M main
git push -u origin main

echo "Upload complete! Visit: https://github.com/FNO-Sensor/H-FNO-MultiPhysics"
```

---

## Troubleshooting

### Authentication Error
If you get authentication errors, you need to set up a Personal Access Token:

1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Give it a name like "H-FNO Upload"
4. Select scopes: `repo` (full control)
5. Click "Generate token"
6. Copy the token
7. When pushing, use the token as your password

Or use SSH:
```bash
# Generate SSH key
ssh-keygen -t ed25519 -C "Sayghea@rcjy.edu.sa"

# Add to ssh-agent
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519

# Copy public key
cat ~/.ssh/id_ed25519.pub
# Add this to GitHub: Settings → SSH and GPG keys → New SSH key

# Use SSH remote instead
git remote set-url origin git@github.com:FNO-Sensor/H-FNO-MultiPhysics.git
```

### Repository Already Exists
If the repository already exists with content:
```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```

### Large Files Warning
If you have large files (>100MB), use Git LFS:
```bash
git lfs install
git lfs track "*.h5"
git lfs track "*.pt"
git add .gitattributes
```

---

## Adding Topics/Tags

After upload, add topics to your repository for discoverability:

1. Go to your repository page
2. Click the ⚙️ gear icon next to "About"
3. Add topics: `fourier-neural-operator`, `neural-operator`, `deep-learning`, `physics-informed`, `sensor-modeling`, `pytorch`, `surrogate-model`

---

## Future Updates

To update the repository after making changes:

```bash
cd H-FNO-MultiPhysics
git add .
git commit -m "Description of changes"
git push
```

---

## Repository Badges

Add these badges to your paper or presentations:

```markdown
[![GitHub](https://img.shields.io/badge/GitHub-H--FNO--MultiPhysics-blue?logo=github)](https://github.com/FNO-Sensor/H-FNO-MultiPhysics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
```
