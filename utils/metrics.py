"""
Evaluation metrics for ECG report generation
"""

import numpy as np
from typing import List, Dict
from rouge_score import rouge_scorer
from bert_score import score as bert_score
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch


class ReportMetrics:
    """Metrics for evaluating generated reports"""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """
        Compute ROUGE scores
        
        Args:
            predictions: List of generated reports
            references: List of ground truth reports
        
        Returns:
            Dictionary of ROUGE scores
        """
        rouge_scores = {
            'rouge1': [],
            'rouge2': [],
            'rougeL': []
        }
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
            rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        # Average scores
        return {
            'rouge1': np.mean(rouge_scores['rouge1']),
            'rouge2': np.mean(rouge_scores['rouge2']),
            'rougeL': np.mean(rouge_scores['rougeL'])
        }
    
    def compute_bert_score(
        self,
        predictions: List[str],
        references: List[str],
        device: str = "cuda"
    ) -> Dict[str, float]:
        """
        Compute BERTScore
        
        Args:
            predictions: List of generated reports
            references: List of ground truth reports
            device: Device to use
        
        Returns:
            Dictionary of BERTScore metrics
        """
        P, R, F1 = bert_score(
            predictions,
            references,
            lang="en",
            device=device,
            verbose=False
        )
        
        return {
            'bert_precision': P.mean().item(),
            'bert_recall': R.mean().item(),
            'bert_f1': F1.mean().item()
        }
    
    def evaluate_reports(
        self,
        predictions: List[str],
        references: List[str],
        device: str = "cuda"
    ) -> Dict[str, float]:
        """
        Compute all metrics for report generation
        
        Args:
            predictions: List of generated reports
            references: List of ground truth reports
            device: Device to use
        
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # ROUGE scores
        rouge_scores = self.compute_rouge(predictions, references)
        metrics.update(rouge_scores)
        
        # BERTScore
        bert_scores = self.compute_bert_score(predictions, references, device)
        metrics.update(bert_scores)
        
        return metrics


class DiagnosisMetrics:
    """Metrics for diagnosis classification"""
    
    def compute_classification_metrics(
        self,
        predictions: List[str],
        references: List[str],
        label_mapping: Dict[str, int] = None
    ) -> Dict[str, float]:
        """
        Compute classification metrics for diagnosis
        
        Args:
            predictions: List of predicted diagnoses
            references: List of ground truth diagnoses
            label_mapping: Optional mapping from diagnosis strings to integers
        
        Returns:
            Dictionary of classification metrics
        """
        if label_mapping is None:
            # Create label mapping from unique labels
            unique_labels = list(set(predictions + references))
            label_mapping = {label: i for i, label in enumerate(unique_labels)}
        
        # Convert to numeric labels
        pred_labels = [label_mapping.get(p, -1) for p in predictions]
        ref_labels = [label_mapping.get(r, -1) for r in references]
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(ref_labels, pred_labels),
            'precision_macro': precision_score(ref_labels, pred_labels, average='macro', zero_division=0),
            'recall_macro': recall_score(ref_labels, pred_labels, average='macro', zero_division=0),
            'f1_macro': f1_score(ref_labels, pred_labels, average='macro', zero_division=0),
            'precision_micro': precision_score(ref_labels, pred_labels, average='micro', zero_division=0),
            'recall_micro': recall_score(ref_labels, pred_labels, average='micro', zero_division=0),
            'f1_micro': f1_score(ref_labels, pred_labels, average='micro', zero_division=0)
        }
        
        return metrics


class RetrievalMetrics:
    """Metrics for evaluating retrieval quality"""
    
    def compute_retrieval_metrics(
        self,
        retrieved_indices: np.ndarray,
        ground_truth_indices: np.ndarray,
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, float]:
        """
        Compute retrieval metrics (Precision@K, Recall@K)
        
        Args:
            retrieved_indices: Retrieved indices [num_queries, num_retrieved]
            ground_truth_indices: Ground truth relevant indices for each query
            k_values: K values to evaluate
        
        Returns:
            Dictionary of retrieval metrics
        """
        metrics = {}
        
        for k in k_values:
            precisions = []
            recalls = []
            
            for i, gt_indices in enumerate(ground_truth_indices):
                retrieved_k = retrieved_indices[i][:k]
                
                # Calculate precision and recall
                relevant = len(set(retrieved_k) & set(gt_indices))
                precision = relevant / k if k > 0 else 0
                recall = relevant / len(gt_indices) if len(gt_indices) > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
            
            metrics[f'precision@{k}'] = np.mean(precisions)
            metrics[f'recall@{k}'] = np.mean(recalls)
        
        return metrics
    
    def compute_mrr(self, retrieved_indices: np.ndarray, ground_truth_indices: np.ndarray) -> float:
        """
        Compute Mean Reciprocal Rank (MRR)
        
        Args:
            retrieved_indices: Retrieved indices [num_queries, num_retrieved]
            ground_truth_indices: Ground truth relevant indices
        
        Returns:
            MRR score
        """
        reciprocal_ranks = []
        
        for i, gt_indices in enumerate(ground_truth_indices):
            retrieved = retrieved_indices[i]
            
            # Find first relevant item
            for rank, idx in enumerate(retrieved, 1):
                if idx in gt_indices:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)
        
        return np.mean(reciprocal_ranks)
