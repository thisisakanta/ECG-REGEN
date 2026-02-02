"""
Command Reference for ECG-ReGen

This file contains all the commands you'll need to use ECG-ReGen.
Copy and paste these commands after updating the paths.
"""

# ============================================================================
# SETUP
# ============================================================================

# 1. Install dependencies
pip install -r requirements.txt

# 2. Install GPU version of FAISS (optional, for faster retrieval)
pip uninstall faiss-cpu
pip install faiss-gpu

# 3. Set up environment variables
cp .env.example .env
# Edit .env and add your API keys

# 4. Download PTB-XL dataset
mkdir -p data
cd data
wget https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
unzip ptb-xl-*.zip
mv ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 ptb-xl
cd ..

# ============================================================================
# TRAINING
# ============================================================================

# Basic training (100 epochs as in paper)
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --num_epochs 100 \
    --batch_size 32 \
    --device cuda

# Training with custom settings
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --num_epochs 100 \
    --batch_size 16 \
    --device cuda

# Resume training from checkpoint
python train.py \
    --data_dir ./data/ptb-xl \
    --checkpoint_dir ./checkpoints \
    --resume ./checkpoints/checkpoint_epoch_50.pt \
    --num_epochs 100 \
    --device cuda

# ============================================================================
# INFERENCE
# ============================================================================

# Step 1: Build FAISS index (required before inference)
python inference.py \
    --mode build_index \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --device cuda

# Step 2: Generate reports (k=1 as in paper)
python inference.py \
    --mode report \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output report_results.json \
    --num_samples 100 \
    --device cuda

# Step 3: Question answering with GPT-4o-mini (k=3 as in paper)
export OPENAI_API_KEY="your-openai-key"
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_gpt4_results.json \
    --llm_model gpt-4o-mini \
    --num_samples 50 \
    --device cuda

# Question answering with Gemini-Flash-1.5
export GEMINI_API_KEY="your-gemini-key"
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_gemini_results.json \
    --llm_model gemini-1.5-flash \
    --num_samples 50 \
    --device cuda

# Question answering with Llama3-70B
export TOGETHER_API_KEY="your-together-key"
python inference.py \
    --mode qa \
    --checkpoint ./checkpoints/best_model.pt \
    --data_dir ./data/ptb-xl \
    --index_path ./faiss_index \
    --output qa_llama_results.json \
    --llm_model llama-3-70b \
    --num_samples 50 \
    --device cuda

# ============================================================================
# EVALUATION
# ============================================================================

# Evaluate on test set
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pt \
    --index_path ./faiss_index \
    --data_dir ./data/ptb-xl \
    --output evaluation_results.json \
    --batch_size 32 \
    --device cuda

# Evaluate on subset
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pt \
    --index_path ./faiss_index \
    --data_dir ./data/ptb-xl \
    --output evaluation_results.json \
    --num_samples 100 \
    --device cuda

# ============================================================================
# EXAMPLE & DEMO
# ============================================================================

# Run complete example (training + indexing + inference)
python example.py

# ============================================================================
# MONITORING
# ============================================================================

# Monitor training with TensorBoard
tensorboard --logdir ./checkpoints/logs

# ============================================================================
# UTILITY COMMANDS
# ============================================================================

# Check Python version
python --version  # Should be 3.8+

# Check PyTorch and CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Check GPU memory
nvidia-smi

# Count model parameters (in Python)
python -c "
from models.ecg_regen import ECGReGen
from config import Config
from utils.utils import count_parameters

ecg_config = {
    'input_channels': Config.ECG_CHANNELS,
    'sequence_length': Config.ECG_SEQUENCE_LENGTH,
    'embedding_dim': Config.EMBEDDING_DIM,
    'num_layers': Config.ECG_ENCODER_NUM_LAYERS,
    'num_heads': Config.ECG_ENCODER_NUM_HEADS,
    'dropout': Config.ECG_ENCODER_DROPOUT,
    'conv_kernel_size': Config.ECG_CONV_KERNEL_SIZE,
    'patch_size': Config.ECG_PATCH_SIZE,
    'pooling_strategy': Config.POOLING_STRATEGY
}

text_config = {
    'model_name': Config.TEXT_ENCODER_MODEL,
    'embedding_dim': Config.EMBEDDING_DIM,
    'max_length': Config.TEXT_MAX_LENGTH,
    'freeze_bert': False
}

fusion_config = {
    'embedding_dim': Config.EMBEDDING_DIM,
    'num_layers': Config.FUSION_NUM_LAYERS,
    'num_heads': Config.FUSION_NUM_HEADS,
    'dim_feedforward': Config.FUSION_HIDDEN_DIM * 4,
    'dropout': 0.1
}

model = ECGReGen(ecg_config, text_config, fusion_config)
params = count_parameters(model)
print(f'Total parameters: {params[\"total_parameters\"]:,}')
print(f'Trainable parameters: {params[\"trainable_parameters\"]:,}')
"

# ============================================================================
# PAPER SPECIFICATIONS VERIFICATION
# ============================================================================

# Verify all configurations match the paper
python -c "
from config import Config

print('Paper Specifications Check:')
print('=' * 60)
print(f'MEM masking ratio: {Config.MEM_MASK_RATIO} (should be 0.75)')
print(f'MLM masking ratio: {Config.MLM_MASK_RATIO} (should be 0.15)')
print(f'Batch size: {Config.BATCH_SIZE} (should be 32)')
print(f'Learning rate: {Config.LEARNING_RATE} (should be 5e-05)')
print(f'Embedding dimension: {Config.EMBEDDING_DIM} (should be 768)')
print(f'k for report generation: {Config.K_REPORT_GENERATION} (should be 1)')
print(f'k for QA: {Config.K_QUESTION_ANSWERING} (should be 3)')
print(f'LLM temperature: {Config.LLM_TEMPERATURE} (should be 1.0)')
print(f'LLM max tokens: {Config.LLM_MAX_TOKENS} (should be 256)')
print(f'Pooling strategy: {Config.POOLING_STRATEGY} (should be global_max)')
print('=' * 60)
"

# ============================================================================
# TROUBLESHOOTING
# ============================================================================

# If you get OOM errors, reduce batch size
python train.py --batch_size 16  # or 8

# If FAISS is slow, use GPU version
pip install faiss-gpu

# If transformers models download fails, use mirror
export HF_ENDPOINT=https://hf-mirror.com

# ============================================================================
# PRODUCTION DEPLOYMENT
# ============================================================================

# Export model for production
python -c "
import torch
from models.ecg_regen import ECGReGen
from config import Config

# Load model
checkpoint = torch.load('./checkpoints/best_model.pt')
# ... (create model and load state dict)

# Save for inference only
torch.save({
    'ecg_encoder': model.ecg_encoder.state_dict(),
    'config': Config.get_config_dict()
}, 'production_model.pt')
"

# ============================================================================
# ADDITIONAL RESOURCES
# ============================================================================

# Paper: https://arxiv.org/pdf/2409.08788
# PTB-XL: https://physionet.org/content/ptb-xl/1.0.3/
# Documentation: See README.md, QUICKSTART.md, IMPLEMENTATION.md
