# ECG-ReGen: Retrieval-Augmented Generation for ECG Report Generation

This is a complete implementation of the ECG-ReGen paper for ECG report generation using retrieval-based approach.

## Paper Reference

Based on: https://arxiv.org/pdf/2409.08788

## Overview

ECG-ReGen is a retrieval-augmented generation system that combines:

1. **Self-supervised pre-training** using Masked Language Modeling (MLM), Masked ECG Modeling (MEM), and ECG-Text Matching (ETM)
2. **FAISS-based retrieval** for efficient similarity search (k=1)
3. **Report generation** using k-nearest neighbor retrieval

## Architecture

- **ECG Encoder**: 1D Convolutional layers + Transformer (768-dim embeddings)
- **Text Encoder**: Pre-trained BERT model
- **Multi-modal Fusion**: Cross-attention transformer layers
- **Retrieval**: FAISS index with L2-normalized embeddings

## Installation

```bash
pip install -r requirements.txt
```

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (for GPU support)
- FAISS
- Transformers

## Dataset

Download PTB-XL dataset:

```bash
wget https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
unzip ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip -d data/ptb-xl
```

## Configuration

All hyperparameters are set according to the paper in `config.py`:

- **MEM masking ratio**: 75%
- **MLM masking ratio**: 15%
- **Batch size**: 32
- **Learning rate**: 5e-5
- **Embedding dimension**: 768
- **k for report generation**: 1

## Training

### Pre-training the model

```bash
python train.py --data_dir .\data\ptbxl  --checkpoint_dir ./checkpoints  --num_epochs 20 --batch_size 32 --device cpu
```

### Resume from checkpoint

```bash
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --resume ./checkpoints/checkpoint_epoch_50.pt \
    --device cuda
```

## Inference

### 1. Build FAISS Index

First, build the FAISS index from training data:

```bash
python inference.py \
    --mode build_index \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --device cuda
```

### 2. Generate Reports

Generate reports for test ECGs using k=1 nearest neighbor:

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

### 3. Question Answering

Answer questions about ECGs using k=3 retrieval + LLM:

```bash
# Using GPT-4o-mini (default)
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_results.json \
    --llm_model gpt-4o-mini \
    --num_samples 100 \
    --device cuda

# Using Gemini-Flash-1.5
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_results_gemini.json \
    --llm_model gemini-1.5-flash \
    --device cuda

# Using Llama3-70B
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_results_llama.json \
    --llm_model llama-3-70b \
    --device cuda
```

## API Keys

Set environment variables for LLM APIs:

## Project Structure

```
Rag_Ecg/
├── config.py                 # Configuration (all paper hyperparameters)
├── train.py                  # Training script
├── inference.py              # Inference script (report generation)
├── evaluate.py               # Evaluation with metrics
├── example.py                # Demo workflow
├── requirements.txt          # Dependencies
├── README.md                # This file
│
├── models/                   # Model implementations
│   ├── __init__.py
│   ├── ecg_encoder.py       # ECG encoder (1D Conv + Transformer)
│   ├── text_encoder.py      # Text encoder (BERT-based)
│   ├── fusion.py            # Multi-modal fusion module
│   └── ecg_regen.py         # Complete model with MLM, MEM, ETM
│
├── retrieval/               # Retrieval system
│   ├── __init__.py
│   └── faiss_retriever.py   # FAISS indexing and retrieval
│
├── data/                    # Data loading
│   ├── __init__.py
│   └── dataset.py           # PTB-XL dataset loader
│
└── utils/                   # Utilities
    ├── __init__.py
    ├── metrics.py           # Evaluation metrics (ROUGE, BERTScore)
    └── utils.py             # Helper functions
```

## Key Features

### 1. Self-Supervised Pre-training

- **MEM (Masked ECG Modeling)**: 75% masking of ECG patches
- **MLM (Masked Language Modeling)**: 15% masking of text tokens
- **ETM (ECG-Text Matching)**: Binary classification for alignment

### 2. Efficient Retrieval

- FAISS index with L2-normalized embeddings
- k=1 for report generation
- k=3 for question answering

### 3. Zero-shot QA

- Retrieval-augmented generation
- Support for multiple LLMs
- Configurable temperature and max tokens

## Reproducing Paper Results

All hyperparameters are set exactly as specified in the paper:

1. Pre-train with 75% MEM masking, 15% MLM masking
2. Use batch size 32, learning rate 5e-5
3. Generate 768-dimensional embeddings
4. Apply global max pooling
5. L2 normalize embeddings for FAISS
6. Use k=1 for report generation

## Evaluation Metrics

The implementation includes:

- ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)
- BERTScore
- Classification metrics (accuracy, precision, recall, F1)
- Retrieval metrics (Precision@K, Recall@K, MRR)

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{ecg-regen-2024,
  title={ECG-ReGen: Retrieval-Augmented Generation for ECG Report Generation},
  journal={arXiv preprint arXiv:2409.08788},
  year={2024}
}
```

## License

MIT License

## Contact

For issues or questions, please open an issue on GitHub.
