# Quick Start Guide for ECG-ReGen

This guide will help you get started with the ECG-ReGen implementation for ECG report generation.

## Prerequisites

1. **Python 3.8+** with CUDA support
2. **GPU** with at least 12GB memory (recommended)

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU support with FAISS:
```bash
pip uninstall faiss-cpu
pip install faiss-gpu
```

### 2. Download PTB-XL Dataset

```bash
# Create data directory
mkdir -p data

# Download PTB-XL
cd data
wget https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip

# Extract
unzip ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
mv ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl

cd ..
```

### 3. Run Example Script

```bash
python example.py
```

This will:
- Load PTB-XL dataset
- Create and pre-train the model
- Build FAISS index
- Generate sample reports using k=1 retrieval

## Training from Scratch

### Full Pre-training (100 epochs as in paper)

```bash
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --num_epochs 100 \
    --batch_size 32 \
    --device cuda
```

This will take several hours depending on your GPU.

### Monitor Training

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir ./checkpoints/logs
```

Open browser to `http://localhost:6006`

## Inference

### Build FAISS Index (after training)

```bash
python inference.py \
    --mode build_index \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --device cuda
```

### Generate Reports

```bash
python inference.py \
    --mode report \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output report_results.json \
    --num_samples 100 \
    --device cuda
```

Results saved to `report_results.json`

### Question Answering

```bash
# Make sure you have set OPENAI_API_KEY
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_results.json \
    --llm_model gpt-4o-mini \
    --num_samples 50 \
    --device cuda
```

## Configuration

All paper hyperparameters are in `config.py`:

```python
# Pre-training (from paper Section III)
MEM_MASK_RATIO = 0.75      # 75% masking for MEM
MLM_MASK_RATIO = 0.15      # 15% masking for MLM
BATCH_SIZE = 32            # Batch size
LEARNING_RATE = 5e-5       # Learning rate
EMBEDDING_DIM = 768        # d = 768

# Retrieval
K_REPORT_GENERATION = 1    # k = 1 for reports
```

## Troubleshooting

### Out of Memory

If you get CUDA OOM errors:

1. Reduce batch size in `config.py`:
   ```python
   BATCH_SIZE = 16  # or 8
   ```

2. Use gradient accumulation in `train.py`

3. Use mixed precision training

### Dataset Not Found

Make sure PTB-XL is at:
```
./data/ptb-xl/
├── ptbxl_database.csv
├── scp_statements.csv
├── records100/
└── records500/
```

## Expected Results

According to the paper, you should achieve:

- **Report Generation**: High retrieval accuracy with k=1
- **Question Answering**: Accurate answers using k=3 retrieval + LLM
- **Pre-training**: Converged losses for MLM, MEM, and ETM

## Next Steps

1. **Evaluate**: Use evaluation metrics in `utils/metrics.py`
2. **Fine-tune**: Adjust hyperparameters for your use case
3. **Extend**: Add custom LLMs or retrieval strategies

## Support

For issues:
1. Check this guide
2. Review paper: https://arxiv.org/pdf/2409.08788
3. Open GitHub issue

## Paper Citation

```bibtex
@article{ecg-regen-2024,
  title={ECG-ReGen: Retrieval-Augmented Generation for ECG Report Generation},
  journal={arXiv preprint arXiv:2409.08788},
  year={2024}
}
```
