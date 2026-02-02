"""
Complete example script demonstrating the full ECG-ReGen pipeline
This script shows how to:
1. Train the model
2. Build FAISS index
3. Generate reports
4. Answer questions

Follow the paper specifications exactly
"""

import torch
import os
from pathlib import Path

from config import Config
from models.ecg_regen import ECGReGen
from models.text_encoder import TextTokenizer
from data.dataset import get_dataloaders
from retrieval.faiss_retriever import FAISSRetriever, ReportGenerator
from retrieval.qa_system import create_qa_system
from utils.utils import set_seed, count_parameters, create_directories
from train import Trainer


def main():
    # Set seed for reproducibility
    set_seed(42)
    
    # Configuration (from paper)
    print("=" * 80)
    print("ECG-ReGen: Retrieval-Augmented Generation for ECG Report Generation")
    print("Paper: https://arxiv.org/pdf/2409.08788")
    print("=" * 80)
    
    print("\nConfiguration (as specified in paper):")
    print(f"  - MEM masking ratio: {Config.MEM_MASK_RATIO} (75%)")
    print(f"  - MLM masking ratio: {Config.MLM_MASK_RATIO} (15%)")
    print(f"  - Batch size: {Config.BATCH_SIZE}")
    print(f"  - Learning rate: {Config.LEARNING_RATE}")
    print(f"  - Embedding dimension: {Config.EMBEDDING_DIM}")
    print(f"  - k for report generation: {Config.K_REPORT_GENERATION}")
    print(f"  - k for QA: {Config.K_QUESTION_ANSWERING}")
    print(f"  - LLM temperature: {Config.LLM_TEMPERATURE}")
    print(f"  - LLM max tokens: {Config.LLM_MAX_TOKENS}")
    
    # Create directories
    create_directories(Config)
    
    # ========== STEP 1: Load Data ==========
    print("\n" + "=" * 80)
    print("STEP 1: Loading PTB-XL Dataset")
    print("=" * 80)
    
    data_dir = "./data/ptb-xl"  # Update this path
    
    if not os.path.exists(data_dir):
        print(f"\nERROR: Dataset not found at {data_dir}")
        print("Please download PTB-XL dataset from:")
        print("https://physionet.org/content/ptb-xl/1.0.3/")
        return
    
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        sampling_rate=100,
        sequence_length=Config.ECG_SEQUENCE_LENGTH
    )
    
    print(f"✓ Train samples: {len(train_loader.dataset)}")
    print(f"✓ Val samples: {len(val_loader.dataset)}")
    print(f"✓ Test samples: {len(test_loader.dataset)}")
    
    # ========== STEP 2: Create Model ==========
    print("\n" + "=" * 80)
    print("STEP 2: Creating ECG-ReGen Model")
    print("=" * 80)
    
    # ECG Encoder config
    ecg_config = {
        'input_channels': Config.ECG_CHANNELS,
        'sequence_length': Config.ECG_SEQUENCE_LENGTH,
        'embedding_dim': Config.EMBEDDING_DIM,
        'num_layers': Config.ECG_ENCODER_NUM_LAYERS,
        'num_heads': Config.ECG_ENCODER_NUM_HEADS,
        'dropout': Config.ECG_ENCODER_DROPOUT,
        'conv_kernel_size': Config.ECG_CONV_KERNEL_SIZE,
        'patch_size': Config.ECG_PATCH_SIZE,
        'pooling_strategy': Config.POOLING_STRATEGY  # global_max as specified
    }
    
    # Text Encoder config
    text_config = {
        'model_name': Config.TEXT_ENCODER_MODEL,
        'embedding_dim': Config.EMBEDDING_DIM,
        'max_length': Config.TEXT_MAX_LENGTH,
        'freeze_bert': False
    }
    
    # Fusion config
    fusion_config = {
        'embedding_dim': Config.EMBEDDING_DIM,
        'num_layers': Config.FUSION_NUM_LAYERS,
        'num_heads': Config.FUSION_NUM_HEADS,
        'dim_feedforward': Config.FUSION_HIDDEN_DIM * 4,
        'dropout': 0.1
    }
    
    model = ECGReGen(
        ecg_config=ecg_config,
        text_config=text_config,
        fusion_config=fusion_config,
        mem_mask_ratio=Config.MEM_MASK_RATIO,
        mlm_mask_ratio=Config.MLM_MASK_RATIO
    )
    
    # Count parameters
    param_count = count_parameters(model)
    print(f"✓ Model created")
    print(f"  - Total parameters: {param_count['total_parameters']:,}")
    print(f"  - Trainable parameters: {param_count['trainable_parameters']:,}")
    
    # ========== STEP 3: Pre-training ==========
    print("\n" + "=" * 80)
    print("STEP 3: Self-Supervised Pre-training")
    print("Tasks: MLM + MEM + ETM")
    print("=" * 80)
    
    tokenizer = TextTokenizer(Config.TEXT_ENCODER_MODEL)
    
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=Config,
        device=Config.DEVICE
    )
    
    # Train for specified epochs (100 in paper)
    # For demo, use fewer epochs
    demo_epochs = 5  # Change to 100 for full training
    print(f"\nStarting pre-training for {demo_epochs} epochs...")
    print("(Set to 100 epochs for full paper reproduction)")
    
    trainer.train(num_epochs=demo_epochs)
    
    # ========== STEP 4: Build FAISS Index ==========
    print("\n" + "=" * 80)
    print("STEP 4: Building FAISS Index")
    print("=" * 80)
    
    retriever = FAISSRetriever(
        embedding_dim=Config.EMBEDDING_DIM,
        index_type=Config.FAISS_INDEX_TYPE,
        normalize=Config.L2_NORMALIZE_EMBEDDINGS  # L2 normalization as specified
    )
    
    # Build index from training data
    retriever.build_index(
        model=model,
        dataloader=train_loader,
        device=Config.DEVICE,
        save_path=Config.FAISS_INDEX_PATH
    )
    
    print(f"✓ FAISS index built with {retriever.get_total_samples()} samples")
    
    # ========== STEP 5: Report Generation ==========
    print("\n" + "=" * 80)
    print("STEP 5: Report Generation (k=1)")
    print("=" * 80)
    
    # Get test samples
    test_batch = next(iter(test_loader))
    test_ecgs = test_batch['ecg'][:5]  # First 5 samples
    
    # Generate reports
    report_gen = ReportGenerator(retriever, k=Config.K_REPORT_GENERATION)
    results = report_gen.generate_report(model, test_ecgs, device=Config.DEVICE)
    
    print(f"\n✓ Generated {len(results)} reports")
    print("\nSample Report:")
    print(f"  Generated: {results[0]['report'][:200]}...")
    print(f"  Diagnosis: {results[0]['diagnosis']}")
    print(f"  Distance: {results[0]['distance']:.4f}")
    
    # ========== STEP 6: Zero-shot Question Answering ==========
    print("\n" + "=" * 80)
    print("STEP 6: Zero-shot Question Answering (k=3)")
    print("=" * 80)
    
    # Check if API keys are available
    api_key_available = os.getenv("OPENAI_API_KEY") is not None
    
    if not api_key_available:
        print("\n⚠ Warning: No API key found for LLM")
        print("Set OPENAI_API_KEY environment variable to run QA")
        print("Example: export OPENAI_API_KEY='your-key-here'")
    else:
        # Create QA system
        qa_system = create_qa_system(
            retriever=retriever,
            model_name="gpt-4o-mini",  # As specified in paper
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS,
            k=Config.K_QUESTION_ANSWERING
        )
        
        # Example questions
        questions = [
            "What is the primary diagnosis for this ECG?",
            "Are there any abnormalities in the rhythm?",
            "What are the main findings in this ECG?"
        ]
        
        # Answer questions
        test_ecg = test_ecgs[0:1]  # Single sample
        
        for question in questions[:1]:  # Demo with one question
            print(f"\nQuestion: {question}")
            result = qa_system.answer_question(
                model=model,
                ecg=test_ecg,
                question=question,
                device=Config.DEVICE
            )
            print(f"Answer: {result['answer']}")
            print(f"Retrieved {len(result['retrieved_reports'])} similar cases")
    
    # ========== Summary ==========
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\n✓ Pre-training completed with MLM, MEM, and ETM tasks")
    print("✓ FAISS index built with L2-normalized embeddings")
    print("✓ Report generation ready (k=1)")
    print("✓ Zero-shot QA ready (k=3)")
    
    print("\nAll components implemented according to paper specifications:")
    print("  • 75% masking for MEM")
    print("  • 15% masking for MLM")
    print("  • Batch size: 32")
    print("  • Learning rate: 5e-5")
    print("  • Embedding dimension: 768")
    print("  • Global max pooling")
    print("  • L2 normalized embeddings")
    print("  • LLM: GPT-4o-mini/Gemini/Llama3")
    print("  • Temperature: 1.0")
    print("  • Max tokens: 256")
    
    print("\n" + "=" * 80)
    print("ECG-ReGen implementation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
