# Conda Environment Setup for ECG-ReGen

This guide will help you set up a conda environment for the ECG-ReGen project.

## Quick Setup

### 1. Create Conda Environment

```bash
# Create environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate ecg_regen
```

### 2. Verify Installation

```bash
# Check Python version
python --version  # Should be 3.10.x

# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Check other packages
python -c "import transformers, faiss, wfdb; print('All packages imported successfully!')"
```

### 3. Install GPU-accelerated FAISS (Optional, Recommended)

If you have a CUDA-enabled GPU:

```bash
# Uninstall CPU version
pip uninstall faiss-cpu -y

# Install GPU version
conda install -c conda-forge faiss-gpu
```

## Alternative: Manual Setup

If you prefer to create the environment manually:

```bash
# Create new environment
conda create -n ecg_regen python=3.10 -y

# Activate environment
conda activate ecg_regen

# Install PyTorch with CUDA support
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install other conda packages
conda install numpy pandas scipy scikit-learn matplotlib seaborn tqdm pyyaml tensorboard -c conda-forge -y

# Install pip packages
pip install transformers>=4.30.0 faiss-cpu>=1.7.4 wfdb>=4.1.0 rouge-score>=0.1.2 bert-score>=0.3.13 python-dotenv>=1.0.0
```

## CUDA Version Compatibility

### For CUDA 11.8 (default in environment.yml)
```yaml
- pytorch-cuda=11.8
- cudatoolkit=11.8
```

### For CUDA 12.1
```yaml
- pytorch-cuda=12.1
```

Check your CUDA version:
```bash
nvidia-smi
```

## Environment Management

### List all conda environments
```bash
conda env list
```

### Activate environment
```bash
conda activate ecg_regen
```

### Deactivate environment
```bash
conda deactivate
```

### Update environment
```bash
# After modifying environment.yml
conda env update -f environment.yml --prune
```

### Remove environment
```bash
conda deactivate
conda env remove -n ecg_regen
```

## Export Environment

### Export to YAML (recommended for sharing)
```bash
conda env export > environment_exact.yml
```

### Export to requirements.txt (pip-only packages)
```bash
pip list --format=freeze > requirements_exact.txt
```

## Troubleshooting

### Issue: CUDA out of memory
**Solution:** Reduce batch size in [config.py](config.py):
```python
BATCH_SIZE = 16  # or 8
```

### Issue: FAISS import error
**Solution:** Reinstall FAISS:
```bash
pip uninstall faiss-cpu faiss-gpu -y
conda install -c conda-forge faiss-gpu  # or faiss-cpu
```

### Issue: PyTorch not detecting GPU
**Solution:** Check CUDA version compatibility:
```bash
# Check CUDA version
nvidia-smi

# Reinstall PyTorch with matching CUDA version
# For CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# For CUDA 12.1
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

### Issue: wfdb import error
**Solution:**
```bash
pip install --upgrade wfdb
```

### Issue: Transformers version conflict
**Solution:**
```bash
pip install --upgrade transformers
```

## Verification Script

Save this as `verify_setup.py` and run it:

```python
import sys

print("=" * 80)
print("ECG-ReGen Environment Verification")
print("=" * 80)

# Check Python version
print(f"\n✓ Python: {sys.version}")

# Check PyTorch
try:
    import torch
    print(f"✓ PyTorch: {torch.__version__}")
    print(f"  - CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  - CUDA version: {torch.version.cuda}")
        print(f"  - GPU count: {torch.cuda.device_count()}")
        print(f"  - GPU name: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"✗ PyTorch: {e}")

# Check Transformers
try:
    import transformers
    print(f"✓ Transformers: {transformers.__version__}")
except ImportError as e:
    print(f"✗ Transformers: {e}")

# Check FAISS
try:
    import faiss
    print(f"✓ FAISS: {faiss.__version__}")
except ImportError as e:
    print(f"✗ FAISS: {e}")

# Check other packages
packages = {
    'numpy': 'numpy',
    'pandas': 'pandas',
    'scipy': 'scipy',
    'sklearn': 'scikit-learn',
    'matplotlib': 'matplotlib',
    'wfdb': 'wfdb',
    'rouge_score': 'rouge-score',
    'bert_score': 'bert-score'
}

for module, name in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f"✓ {name}: {version}")
    except ImportError as e:
        print(f"✗ {name}: Not installed")

print("\n" + "=" * 80)
print("Setup verification complete!")
print("=" * 80)
```

Run it:
```bash
python verify_setup.py
```

## Next Steps

After setting up the environment:

1. **Download PTB-XL dataset** (see [QUICKSTART.md](QUICKSTART.md))
2. **Run example script:** `python example.py`
3. **Train model:** `python train.py --data_dir ./data/ptb-xl --device cuda`
4. **Generate reports:** `python inference.py --mode report ...`

## Quick Reference

```bash
# Create and activate
conda env create -f environment.yml
conda activate ecg_regen

# Verify setup
python verify_setup.py

# Run example
python example.py

# Deactivate when done
conda deactivate
```
