# Environment Setup Guide

## Quick Start

### 1. Create Conda Environment

```bash
# Create environment (CPU-only by default)
conda env create -f environment.yml

# Activate environment
conda activate ecg_regen
```

### 2. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## GPU Support

If you have an NVIDIA GPU, follow these steps for GPU acceleration:

### Check Your CUDA Version

```bash
nvidia-smi
```

Look for "CUDA Version" in the output (e.g., 11.8, 12.1)

### Update environment.yml

Edit [environment.yml](environment.yml) and make these changes:

1. **Remove the CPU-only line:**
   ```yaml
   # - cpuonly  # Comment out or delete this line
   ```

2. **Add CUDA support** (choose based on your CUDA version):
   
   For CUDA 11.8:
   ```yaml
   - pytorch-cuda=11.8
   ```
   
   For CUDA 12.1:
   ```yaml
   - pytorch-cuda=12.1
   ```

3. **Update FAISS for GPU** in the pip section:
   ```yaml
   - pip:
     # Change faiss-cpu to faiss-gpu
     - faiss-gpu>=1.7.4
   ```

### Recreate Environment

```bash
# Remove old environment
conda env remove -n ecg_regen

# Create new environment with GPU support
conda env create -f environment.yml

# Activate
conda activate ecg_regen
```

### Verify GPU

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')"
```

## Alternative: pip Installation

If you prefer pip over conda:

```bash
# Create virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Troubleshooting

### CUDA Version Mismatch

If you get CUDA errors, ensure:
- Your NVIDIA driver supports the CUDA version
- pytorch-cuda version matches your system CUDA
- Use `nvidia-smi` to check driver CUDA version

### Out of Memory

If training fails with OOM:
1. Reduce batch size in [config.py](config.py)
2. Use gradient accumulation
3. Enable mixed precision training

### Package Conflicts

If conda fails to resolve dependencies:

```bash
# Try with mamba (faster solver)
conda install mamba -c conda-forge
mamba env create -f environment.yml
```

## Quick Test

After installation, run:

```bash
python -c "from models.ecg_regen import ECGReGen; print('✓ Installation successful!')"
```

## Next Steps

Once your environment is set up:

1. Download PTB-XL dataset (see [QUICKSTART.md](QUICKSTART.md))
2. Run example: `python example.py`
3. Train model: `python train.py --data_dir ./data/ptb-xl`
