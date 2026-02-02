# ECG-ReGen Implementation Documentation

## Paper Implementation Checklist

This implementation follows the ECG-ReGen paper (https://arxiv.org/pdf/2409.08788) specifications exactly.

### ✅ Model Architecture

- [x] **ECG Encoder**
  - [x] 1D Convolutional layers for local feature extraction
  - [x] Transformer architecture
  - [x] Global max pooling (as specified in paper)
  - [x] 768-dimensional embeddings (d = 768)

- [x] **Text Encoder**
  - [x] Pre-trained BERT model (bert-base-uncased)
  - [x] 768-dimensional embeddings

- [x] **Multi-modal Fusion**
  - [x] Cross-attention transformer layers
  - [x] 6 fusion layers
  - [x] 12 attention heads

- [x] **Decoders**
  - [x] ECG decoder for MEM task
  - [x] Text decoder for MLM task
  - [x] Binary classifier for ETM task

### ✅ Pre-training Tasks

- [x] **Masked ECG Modeling (MEM)**
  - [x] 75% masking ratio
  - [x] Patch-level masking
  - [x] MSE reconstruction loss

- [x] **Masked Language Modeling (MLM)**
  - [x] 15% masking ratio
  - [x] Token-level masking
  - [x] Cross-entropy loss
  - [x] 80% [MASK], 10% random, 10% original

- [x] **ECG-Text Matching (ETM)**
  - [x] Binary classification
  - [x] Positive (matched) and negative (mismatched) pairs
  - [x] Binary cross-entropy loss

### ✅ Training Configuration

- [x] **Dataset**: PTB-XL
- [x] **Batch size**: 32
- [x] **Learning rate**: 5 × 10⁻⁵
- [x] **Optimizer**: AdamW
- [x] **Scheduler**: Learning rate warmup
- [x] **Loss**: L = L_MLM + L_MEM + L_ETM

### ✅ FAISS Retrieval

- [x] **Index type**: IndexFlatL2
- [x] **L2 normalization**: Enabled
- [x] **k for report generation**: 1
- [x] **k for QA**: 3
- [x] **Embedding dimension**: 768

### ✅ Zero-shot Question Answering

- [x] **LLM Models**:
  - [x] GPT-4o-mini
  - [x] Gemini-Flash-1.5
  - [x] Llama3-70B

- [x] **LLM Configuration**:
  - [x] Temperature: 1.0
  - [x] Max tokens: 256
  - [x] Retrieval augmentation with k=3

- [x] **Prompt Format**:
  - [x] System prompt
  - [x] Retrieved context (r_i1 ⊕ l_i1 ⊕ ... ⊕ r_ik ⊕ l_ik)
  - [x] User question

### ✅ Additional Features

- [x] **Data Loading**
  - [x] PTB-XL dataset support
  - [x] 12-lead ECG signals
  - [x] Report and diagnosis extraction
  - [x] Stratified train/val/test split

- [x] **Utilities**
  - [x] Evaluation metrics (ROUGE, BERTScore)
  - [x] Checkpointing
  - [x] TensorBoard logging
  - [x] Reproducibility (seed setting)

## File Structure

```
Rag_Ecg/
│
├── config.py                    # All paper hyperparameters
├── train.py                     # Pre-training script
├── inference.py                 # Report generation & QA
├── evaluate.py                  # Evaluation script
├── example.py                   # Complete demo
├── requirements.txt             # Dependencies
├── README.md                    # Main documentation
├── QUICKSTART.md               # Quick start guide
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules
│
├── models/                      # Model implementations
│   ├── __init__.py
│   ├── ecg_encoder.py          # 1D Conv + Transformer
│   ├── text_encoder.py         # BERT-based encoder
│   ├── fusion.py               # Multi-modal fusion
│   └── ecg_regen.py            # Complete model
│
├── retrieval/                   # Retrieval systems
│   ├── __init__.py
│   ├── faiss_retriever.py      # FAISS indexing
│   └── qa_system.py            # Zero-shot QA
│
├── data/                        # Data loading
│   ├── __init__.py
│   └── dataset.py              # PTB-XL loader
│
└── utils/                       # Utilities
    ├── __init__.py
    ├── metrics.py              # Evaluation metrics
    └── utils.py                # Helper functions
```

## Usage Examples

### 1. Training

```bash
# Full pre-training (100 epochs as in paper)
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --num_epochs 100 \
    --batch_size 32 \
    --device cuda
```

### 2. Building FAISS Index

```bash
python inference.py \
    --mode build_index \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --device cuda
```

### 3. Report Generation

```bash
python inference.py \
    --mode report \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output report_results.json \
    --num_samples 100
```

### 4. Question Answering

```bash
# GPT-4o-mini
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --llm_model gpt-4o-mini \
    --output qa_results.json

# Gemini-Flash-1.5
python inference.py \
    --mode qa \
    --llm_model gemini-1.5-flash \
    --output qa_gemini.json

# Llama3-70B
python inference.py \
    --mode qa \
    --llm_model llama-3-70b \
    --output qa_llama.json
```

### 5. Evaluation

```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pt \
    --index_path ./faiss_index \
    --data_dir ./data/ptb-xl \
    --output evaluation_results.json \
    --batch_size 32
```

### 6. Complete Demo

```bash
python example.py
```

## Key Paper Specifications

### Pre-training Hyperparameters

| Parameter | Value | Location |
|-----------|-------|----------|
| MEM masking ratio | 75% | config.py |
| MLM masking ratio | 15% | config.py |
| Batch size | 32 | config.py |
| Learning rate | 5 × 10⁻⁵ | config.py |
| Embedding dimension | 768 | config.py |
| Pooling strategy | Global max | config.py |

### Retrieval Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| k (report generation) | 1 | config.py |
| k (QA) | 3 | config.py |
| Normalization | L2 | config.py |
| Index type | IndexFlatL2 | config.py |

### LLM Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Temperature | 1.0 | config.py |
| Max tokens | 256 | config.py |
| Models | GPT-4o-mini, Gemini-Flash-1.5, Llama3-70B | config.py |

## API Requirements

### Required APIs (for QA only)

1. **OpenAI** (GPT-4o-mini)
   - Get key: https://platform.openai.com/api-keys
   - Set: `export OPENAI_API_KEY="your-key"`

2. **Google AI** (Gemini)
   - Get key: https://ai.google.dev/
   - Set: `export GEMINI_API_KEY="your-key"`

3. **Together AI** (Llama3)
   - Get key: https://together.ai/
   - Set: `export TOGETHER_API_KEY="your-key"`

## Expected Performance

Based on the paper, the model should achieve:

- **Retrieval Accuracy**: High precision with k=1 for report generation
- **Report Quality**: Good ROUGE and BERTScore metrics
- **QA Performance**: Accurate answers using k=3 retrieval + LLM
- **Convergence**: All three losses (MLM, MEM, ETM) should converge

## Reproducibility

All random seeds are set for reproducibility:

```python
from utils.utils import set_seed
set_seed(42)
```

This sets seeds for:
- Python random
- NumPy
- PyTorch CPU
- PyTorch CUDA
- CuDNN deterministic mode

## Memory Requirements

### Training
- **Minimum**: 12GB GPU memory
- **Recommended**: 16GB+ GPU memory
- **Batch size 32**: ~10GB GPU memory
- **Batch size 16**: ~6GB GPU memory

### Inference
- **Report generation**: ~4GB GPU memory
- **QA**: ~4GB GPU memory + LLM API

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

## Support

For issues or questions:
1. Check README.md and QUICKSTART.md
2. Review paper: https://arxiv.org/pdf/2409.08788
3. Open GitHub issue

---

**Implementation Status**: ✅ Complete

All components from the paper have been implemented according to specifications.
