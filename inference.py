"""
Inference script for ECG-ReGen
Handles report generation using retrieval-based approach
"""

import torch
import argparse
import os
import json
from typing import List, Dict

from config import Config
from models.ecg_regen import ECGReGen
from retrieval.faiss_retriever import FAISSRetriever, ReportGenerator
from data.dataset import PTBXLDataset


def load_model(checkpoint_path: str, device: str = "cuda") -> ECGReGen:
    """Load trained model from checkpoint"""
    
    # Create model config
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
    
    # Create model
    model = ECGReGen(
        ecg_config=ecg_config,
        text_config=text_config,
        fusion_config=fusion_config,
        mem_mask_ratio=Config.MEM_MASK_RATIO,
        mlm_mask_ratio=Config.MLM_MASK_RATIO
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    return model


def build_faiss_index(
    model: ECGReGen,
    data_dir: str,
    index_save_path: str,
    device: str = "cuda",
    batch_size: int = 32
):
    """Build FAISS index from training data"""
    
    from data.dataset import get_dataloaders
    
    # Get train dataloader for building index
    train_loader, _, _ = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=4,
        sampling_rate=100,
        sequence_length=Config.ECG_SEQUENCE_LENGTH
    )
    
    # Create FAISS retriever
    retriever = FAISSRetriever(
        embedding_dim=Config.EMBEDDING_DIM,
        index_type=Config.FAISS_INDEX_TYPE,
        normalize=Config.L2_NORMALIZE_EMBEDDINGS
    )
    
    # Build index
    retriever.build_index(
        model=model,
        dataloader=train_loader,
        device=device,
        save_path=index_save_path
    )
    
    return retriever


def generate_reports(
    model: ECGReGen,
    retriever: FAISSRetriever,
    test_ecgs: torch.Tensor,
    device: str = "cuda"
) -> List[Dict]:
    """
    Generate reports for test ECGs using k=1 retrieval
    
    Args:
        model: Trained ECG-ReGen model
        retriever: FAISS retriever
        test_ecgs: Test ECG signals [batch_size, channels, seq_len]
        device: Device to use
    
    Returns:
        List of generated reports with diagnoses
    """
    # Create report generator (k=1 as specified in paper)
    report_gen = ReportGenerator(retriever, k=Config.K_REPORT_GENERATION)
    
    # Generate reports
    results = report_gen.generate_report(model, test_ecgs, device=device)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="ECG-ReGen Inference")
    parser.add_argument("--mode", type=str, required=True, choices=["report", "qa", "build_index"],
                       help="Inference mode: report generation, QA, or build index")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to PTB-XL dataset")
    parser.add_argument("--index_path", type=str, required=True, help="Path to FAISS index")
    parser.add_argument("--output", type=str, default="results.json", help="Output file")
    parser.add_argument("--llm_model", type=str, default="gpt-4o-mini", 
                       choices=["gpt-4o-mini", "gemini-1.5-flash", "llama-3-70b"],
                       help="LLM model for QA")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of test samples")
    
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, device=args.device)
    
    if args.mode == "build_index":
        # Build FAISS index
        print("Building FAISS index...")
        retriever = build_faiss_index(
            model=model,
            data_dir=args.data_dir,
            index_save_path=args.index_path,
            device=args.device
        )
        print(f"Index saved to {args.index_path}")
        return
    
    # Load FAISS index
    print("Loading FAISS index...")
    retriever = FAISSRetriever(
        embedding_dim=Config.EMBEDDING_DIM,
        index_type=Config.FAISS_INDEX_TYPE,
        normalize=Config.L2_NORMALIZE_EMBEDDINGS
    )
    retriever.load(args.index_path)
    
    # Load test data
    print("Loading test data...")
    test_dataset = PTBXLDataset( "Report Generation")
    parser.add_argument("--mode", type=str, required=True, choices=["report", "build_index"],
                       help="Inference mode: report generation or build index")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to PTB-XL dataset")
    parser.add_argument("--index_path", type=str, required=True, help="Path to FAISS index")
    parser.add_argument("--output", type=str, default="results.json", help="Output file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of test samples")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for processing")
    
    args = parser.parse_args()
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, device=args.device)
    
    if args.mode == "build_index":
        # Build FAISS index
        print("Building FAISS index...")
        retriever = build_faiss_index(
            model=model,
            data_dir=args.data_dir,
            index_save_path=args.index_path,
            device=args.device
        )
        print(f"✓ Index saved to {args.index_path}")
        return
    
    # Load FAISS index
    print("Loading FAISS index...")
    retriever = FAISSRetriever(
        embedding_dim=Config.EMBEDDING_DIM,
        index_type=Config.FAISS_INDEX_TYPE,
        normalize=Config.L2_NORMALIZE_EMBEDDINGS
    )
    retriever.load(args.index_path)
    
    # Load test data
    print("Loading test data...")
    test_dataset = PTBXLDataset(
        data_dir=args.data_dir,
        split="test",
        sampling_rate=100,
        sequence_length=Config.ECG_SEQUENCE_LENGTH
    )
    
    # Get test samples
    test_ecgs = []
    test_ids = []
    num_samples = min(args.num_samples, len(test_dataset))
    
    for i in range(num_samples):
        sample = test_dataset[i]
        test_ecgs.append(sample['ecg'])
        test_ids.append(sample['id'])
    
    test_ecgs = torch.stack(test_ecgs, dim=0)
    
    # Generate reports
    print(f"Generating reports for {num_samples} samples...")
    results = generate_reports(
        model=model,
        retriever=retriever,
        test_ecgs=test_ecgs,
        device=args.device
    )
    
    # Add IDs to results
    for i, result in enumerate(results):
        result['ecg_id'] = test_ids[i]
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved to {args.output}")
    
    # Print sample results
    print("\n" + "=" * 80)
    print("Sample Results:")
    print("=" * 80)
    for i in range(min(3, len(results))):
        print(f"\nECG ID: {results[i]['ecg_id']}")
        print(f"Generated Report: {results[i]['report'][:200]}...")
        print(f"Diagnosis: {results[i]['diagnosis']}")
        print(f"Retrieval Distance: {results[i]['distance']:.4f