"""
Evaluation script for ECG-ReGen
Evaluates report generation and diagnosis classification
"""

import torch
import argparse
import json
from tqdm import tqdm
from typing import List, Dict

from config import Config
from models.ecg_regen import ECGReGen
from retrieval.faiss_retriever import FAISSRetriever, ReportGenerator
from data.dataset import PTBXLDataset
from utils.metrics import ReportMetrics, DiagnosisMetrics, RetrievalMetrics
from utils.utils import set_seed


def load_model_and_retriever(checkpoint_path: str, index_path: str, device: str):
    """Load model and FAISS retriever"""
    
    # Model config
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
    
    print(f"✓ Model loaded from {checkpoint_path}")
    
    # Load FAISS retriever
    retriever = FAISSRetriever(
        embedding_dim=Config.EMBEDDING_DIM,
        index_type=Config.FAISS_INDEX_TYPE,
        normalize=Config.L2_NORMALIZE_EMBEDDINGS
    )
    retriever.load(index_path)
    
    print(f"✓ FAISS index loaded from {index_path}")
    
    return model, retriever


def evaluate_report_generation(
    model,
    retriever,
    test_dataset,
    device: str,
    batch_size: int = 32
) -> Dict[str, float]:
    """
    Evaluate report generation
    
    Returns metrics: ROUGE, BERTScore, etc.
    """
    print("\n" + "=" * 80)
    print("Evaluating Report Generation")
    print("=" * 80)
    
    report_gen = ReportGenerator(retriever, k=Config.K_REPORT_GENERATION)
    metrics_calculator = ReportMetrics()
    
    all_predictions = []
    all_references = []
    all_pred_diagnoses = []
    all_ref_diagnoses = []
    
    # Process in batches
    for i in tqdm(range(0, len(test_dataset), batch_size), desc="Generating reports"):
        batch_end = min(i + batch_size, len(test_dataset))
        
        # Get batch
        batch_ecgs = []
        batch_reports = []
        batch_diagnoses = []
        
        for j in range(i, batch_end):
            sample = test_dataset[j]
            batch_ecgs.append(sample['ecg'])
            batch_reports.append(sample['report'])
            batch_diagnoses.append(sample['diagnosis'])
        
        batch_ecgs = torch.stack(batch_ecgs, dim=0)
        
        # Generate reports
        results = report_gen.generate_report(model, batch_ecgs, device=device)
        
        # Collect predictions and references
        for result, ref_report, ref_diagnosis in zip(results, batch_reports, batch_diagnoses):
            all_predictions.append(result['report'])
            all_references.append(ref_report)
            all_pred_diagnoses.append(result['diagnosis'])
            all_ref_diagnoses.append(ref_diagnosis)
    
    # Compute metrics
    print("\nComputing ROUGE scores...")
    rouge_scores = metrics_calculator.compute_rouge(all_predictions, all_references)
    
    print("Computing BERTScore...")
    bert_scores = metrics_calculator.compute_bert_score(
        all_predictions,
        all_references,
        device=device
    )
    
    # Combine metrics
    metrics = {**rouge_scores, **bert_scores}
    
    # Print results
    print("\n" + "-" * 80)
    print("Report Generation Metrics:")
    print("-" * 80)
    for metric, value in metrics.items():
        print(f"{metric:20s}: {value:.4f}")
    
    return metrics


def evaluate_diagnosis_classification(
    model,
    retriever,
    test_dataset,
    device: str,
    batch_size: int = 32
) -> Dict[str, float]:
    """
    Evaluate diagnosis classification
    
    Returns classification metrics: accuracy, precision, recall, F1
    """
    print("\n" + "=" * 80)
    print("Evaluating Diagnosis Classification")
    print("=" * 80)
    
    report_gen = ReportGenerator(retriever, k=Config.K_REPORT_GENERATION)
    metrics_calculator = DiagnosisMetrics()
    
    all_predictions = []
    all_references = []
    
    # Process in batches
    for i in tqdm(range(0, len(test_dataset), batch_size), desc="Predicting diagnoses"):
        batch_end = min(i + batch_size, len(test_dataset))
        
        # Get batch
        batch_ecgs = []
        batch_diagnoses = []
        
        for j in range(i, batch_end):
            sample = test_dataset[j]
            batch_ecgs.append(sample['ecg'])
            batch_diagnoses.append(sample['diagnosis'])
        
        batch_ecgs = torch.stack(batch_ecgs, dim=0)
        
        # Generate reports
        results = report_gen.generate_report(model, batch_ecgs, device=device)
        
        # Collect predictions
        for result, ref_diagnosis in zip(results, batch_diagnoses):
            all_predictions.append(result['diagnosis'])
            all_references.append(ref_diagnosis)
    
    # Compute metrics
    metrics = metrics_calculator.compute_classification_metrics(
        all_predictions,
        all_references
    )
    
    # Print results
    print("\n" + "-" * 80)
    print("Diagnosis Classification Metrics:")
    print("-" * 80)
    for metric, value in metrics.items():
        print(f"{metric:20s}: {value:.4f}")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate ECG-ReGen")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--index_path", type=str, required=True, help="FAISS index path")
    parser.add_argument("--data_dir", type=str, required=True, help="PTB-XL data directory")
    parser.add_argument("--output", type=str, default="evaluation_results.json", help="Output file")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--num_samples", type=int, default=None, help="Number of test samples (None = all)")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(42)
    
    print("=" * 80)
    print("ECG-ReGen Evaluation")
    print("=" * 80)
    
    # Load model and retriever
    model, retriever = load_model_and_retriever(
        args.checkpoint,
        args.index_path,
        args.device
    )
    
    # Load test dataset
    print(f"\nLoading test dataset from {args.data_dir}...")
    test_dataset = PTBXLDataset(
        data_dir=args.data_dir,
        split="test",
        sampling_rate=100,
        sequence_length=Config.ECG_SEQUENCE_LENGTH
    )
    
    # Limit samples if specified
    if args.num_samples is not None and args.num_samples < len(test_dataset):
        print(f"Using {args.num_samples} samples (out of {len(test_dataset)})")
        # Create subset
        indices = list(range(args.num_samples))
        test_dataset.metadata = test_dataset.metadata.iloc[indices]
    else:
        print(f"Using all {len(test_dataset)} test samples")
    
    # Evaluate report generation
    report_metrics = evaluate_report_generation(
        model,
        retriever,
        test_dataset,
        args.device,
        args.batch_size
    )
    
    # Evaluate diagnosis classification
    diagnosis_metrics = evaluate_diagnosis_classification(
        model,
        retriever,
        test_dataset,
        args.device,
        args.batch_size
    )
    
    # Combine all metrics
    all_metrics = {
        'report_generation': report_metrics,
        'diagnosis_classification': diagnosis_metrics,
        'configuration': {
            'checkpoint': args.checkpoint,
            'index_path': args.index_path,
            'num_samples': len(test_dataset),
            'k_report_generation': Config.K_REPORT_GENERATION,
            'embedding_dim': Config.EMBEDDING_DIM
        }
    }
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print("\n" + "=" * 80)
    print(f"✓ Evaluation complete! Results saved to {args.output}")
    print("=" * 80)
    
    # Print summary
    print("\nSummary:")
    print(f"  ROUGE-1: {report_metrics['rouge1']:.4f}")
    print(f"  ROUGE-2: {report_metrics['rouge2']:.4f}")
    print(f"  ROUGE-L: {report_metrics['rougeL']:.4f}")
    print(f"  BERTScore F1: {report_metrics['bert_f1']:.4f}")
    print(f"  Diagnosis Accuracy: {diagnosis_metrics['accuracy']:.4f}")
    print(f"  Diagnosis F1 (macro): {diagnosis_metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
