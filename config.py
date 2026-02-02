"""
Configuration file for ECG-ReGen implementation
Based on the paper: https://arxiv.org/pdf/2409.08788
"""

class Config:
    """Configuration for ECG-ReGen model as specified in the paper"""
    
    # Dataset configuration
    DATASET = "PTB-XL"  # PTB-XL dataset as mentioned in paper
    
    # ECG input configuration
    ECG_SEQUENCE_LENGTH = 1000  # L time steps (PTB-XL: 1000 @ 100Hz)
    ECG_CHANNELS = 12  # C channels (12-lead ECG)
    
    # Model architecture
    EMBEDDING_DIM = 768  # d = 768 as specified in paper
    
    # ECG Encoder configuration
    ECG_ENCODER_HIDDEN_DIM = 768
    ECG_ENCODER_NUM_LAYERS = 12
    ECG_ENCODER_NUM_HEADS = 12
    ECG_ENCODER_DROPOUT = 0.1
    ECG_CONV_KERNEL_SIZE = 15
    ECG_CONV_STRIDE = 1
    ECG_PATCH_SIZE = 200  # For creating patches from ECG signals
    
    # Text Encoder configuration (BERT-based)
    TEXT_ENCODER_MODEL = "bert-base-uncased"  # Pre-trained BERT
    TEXT_MAX_LENGTH = 512
    TEXT_HIDDEN_DIM = 768
    
    # Multi-modal fusion
    FUSION_HIDDEN_DIM = 768
    FUSION_NUM_LAYERS = 6
    FUSION_NUM_HEADS = 12
    
    # Pre-training hyperparameters (from paper Section III)
    MEM_MASK_RATIO = 0.75  # 75% masking for MEM task
    MLM_MASK_RATIO = 0.15  # 15% masking for MLM task
    BATCH_SIZE = 32  # As specified in paper
    LEARNING_RATE = 5e-5  # 5 × 10^-5 as specified
    NUM_EPOCHS = 100
    WARMUP_EPOCHS = 10
    WEIGHT_DECAY = 0.01
    
    # Loss weights
    LOSS_WEIGHT_MLM = 1.0
    LOSS_WEIGHT_MEM = 1.0
    LOSS_WEIGHT_ETM = 1.0
    
    # FAISS indexing and retrieval
    FAISS_INDEX_TYPE = "IndexFlatL2"  # L2 normalized as mentioned
    K_REPORT_GENERATION = 1  # k = 1 for report generation
    L2_NORMALIZE_EMBEDDINGS = True  # L2 normalization during indexing
    
    # Pooling strategy
    POOLING_STRATEGY = "global_max"  # Global max pooling as specified
    
    # Training settings
    DEVICE = "cuda"  # Use GPU if available
    NUM_WORKERS = 4
    SAVE_CHECKPOINT_EVERY = 5
    
    # Paths
    DATA_DIR = "E:\\L4-T2\\Rag_Ecg\\data\\ptbxl"
    CHECKPOINT_DIR = "./checkpoints"
    FAISS_INDEX_PATH = "./faiss_index"
    EMBEDDINGS_PATH = "./embeddings"
    
    # Data split
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    
    # Report retrieval only (no LLM refinement)
    
    @classmethod
    def get_config_dict(cls):
        """Return configuration as dictionary"""
        return {k: v for k, v in cls.__dict__.items() 
                if not k.startswith('_') and not callable(v)}
