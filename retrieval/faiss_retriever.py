"""
FAISS-based Retrieval System for ECG-ReGen
Implements embedding indexing and k-nearest neighbor retrieval
"""

import torch
import numpy as np
import faiss
from typing import List, Tuple, Optional
import pickle
import os
from tqdm import tqdm


class FAISSRetriever:
    """
    FAISS-based retrieval system for ECG embeddings
    Uses L2-normalized embeddings as specified in the paper
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        index_type: str = "IndexFlatL2",
        normalize: bool = True
    ):
        """
        Args:
            embedding_dim: Dimension of embeddings (d = 768)
            index_type: Type of FAISS index
            normalize: Whether to L2 normalize embeddings
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.normalize = normalize
        
        # Initialize FAISS index
        if index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(embedding_dim)
        elif index_type == "IndexIVFFlat":
            # For larger datasets, use IVF index
            quantizer = faiss.IndexFlatL2(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, 100)
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Storage for metadata
        self.reports = []
        self.diagnoses = []
        self.ecg_ids = []
        self.is_trained = False
    
    def add_embeddings(
        self,
        embeddings: np.ndarray,
        reports: List[str],
        diagnoses: List[str],
        ecg_ids: Optional[List[str]] = None
    ):
        """
        Add embeddings to the index with associated metadata
        
        Args:
            embeddings: ECG embeddings [num_samples, embedding_dim]
            reports: List of report texts
            diagnoses: List of diagnosis labels
            ecg_ids: Optional list of ECG IDs
        """
        # L2 normalize if specified
        if self.normalize:
            faiss.normalize_L2(embeddings)
        
        # Train index if needed (for IVF indices)
        if not self.is_trained and hasattr(self.index, 'train'):
            print("Training FAISS index...")
            self.index.train(embeddings)
            self.is_trained = True
        
        # Add to index
        self.index.add(embeddings)
        
        # Store metadata
        self.reports.extend(reports)
        self.diagnoses.extend(diagnoses)
        if ecg_ids is None:
            ecg_ids = [f"ecg_{len(self.ecg_ids) + i}" for i in range(len(reports))]
        self.ecg_ids.extend(ecg_ids)
    
    def build_index(
        self,
        model,
        dataloader,
        device: str = "cuda",
        save_path: Optional[str] = None
    ):
        """
        Build FAISS index from dataset using the model
        
        Args:
            model: ECG-ReGen model
            dataloader: DataLoader containing ECG samples
            device: Device to run model on
            save_path: Optional path to save the index
        """
        model.eval()
        model.to(device)
        
        all_embeddings = []
        all_reports = []
        all_diagnoses = []
        all_ids = []
        
        print("Generating embeddings for FAISS indexing...")
        with torch.no_grad():
            for batch in tqdm(dataloader):
                ecg = batch['ecg'].to(device)
                reports = batch['report']
                diagnoses = batch['diagnosis']
                ids = batch.get('id', None)
                
                # Get embeddings
                embeddings = model.get_ecg_embeddings(ecg)
                
                # Move to CPU and convert to numpy
                embeddings = embeddings.cpu().numpy()
                
                all_embeddings.append(embeddings)
                all_reports.extend(reports)
                all_diagnoses.extend(diagnoses)
                if ids is not None:
                    all_ids.extend(ids)
        
        # Concatenate all embeddings
        all_embeddings = np.vstack(all_embeddings).astype('float32')
        
        # Add to index
        if not all_ids:
            all_ids = None
        self.add_embeddings(all_embeddings, all_reports, all_diagnoses, all_ids)
        
        print(f"Index built with {self.index.ntotal} samples")
        
        # Save if path provided
        if save_path:
            self.save(save_path)
    
    def search(
        self,
        query_embeddings: np.ndarray,
        k: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Search for k nearest neighbors
        
        Args:
            query_embeddings: Query embeddings [num_queries, embedding_dim]
            k: Number of neighbors to retrieve
        
        Returns:
            Tuple of (distances, indices, retrieved_reports, retrieved_diagnoses)
        """
        # L2 normalize if specified
        if self.normalize:
            faiss.normalize_L2(query_embeddings)
        
        # Search
        distances, indices = self.index.search(query_embeddings, k)
        
        # Retrieve metadata
        retrieved_reports = []
        retrieved_diagnoses = []
        
        for idx_list in indices:
            batch_reports = []
            batch_diagnoses = []
            for idx in idx_list:
                if idx >= 0 and idx < len(self.reports):
                    batch_reports.append(self.reports[idx])
                    batch_diagnoses.append(self.diagnoses[idx])
                else:
                    batch_reports.append("")
                    batch_diagnoses.append("")
            retrieved_reports.append(batch_reports)
            retrieved_diagnoses.append(batch_diagnoses)
        
        return distances, indices, retrieved_reports, retrieved_diagnoses
    
    def retrieve_reports(
        self,
        model,
        ecg: torch.Tensor,
        k: int = 1,
        device: str = "cuda"
    ) -> Tuple[List[str], List[str], np.ndarray]:
        """
        Retrieve reports for given ECG samples
        
        Args:
            model: ECG-ReGen model
            ecg: ECG signals [batch_size, channels, seq_len]
            k: Number of neighbors to retrieve (k=1 for report generation)
            device: Device to run model on
        
        Returns:
            Tuple of (retrieved_reports, retrieved_diagnoses, distances)
        """
        model.eval()
        model.to(device)
        
        with torch.no_grad():
            # Get query embeddings
            query_embeddings = model.get_ecg_embeddings(ecg.to(device))
            query_embeddings = query_embeddings.cpu().numpy().astype('float32')
        
        # Search
        distances, indices, reports, diagnoses = self.search(query_embeddings, k)
        
        return reports, diagnoses, distances
    
    def save(self, save_dir: str):
        """
        Save FAISS index and metadata
        
        Args:
            save_dir: Directory to save index and metadata
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save FAISS index
        index_path = os.path.join(save_dir, "faiss_index.bin")
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata = {
            'reports': self.reports,
            'diagnoses': self.diagnoses,
            'ecg_ids': self.ecg_ids,
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'normalize': self.normalize,
            'is_trained': self.is_trained
        }
        metadata_path = os.path.join(save_dir, "metadata.pkl")
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Index saved to {save_dir}")
    
    def load(self, save_dir: str):
        """
        Load FAISS index and metadata
        
        Args:
            save_dir: Directory containing saved index and metadata
        """
        # Load FAISS index
        index_path = os.path.join(save_dir, "faiss_index.bin")
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = os.path.join(save_dir, "metadata.pkl")
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.reports = metadata['reports']
        self.diagnoses = metadata['diagnoses']
        self.ecg_ids = metadata['ecg_ids']
        self.embedding_dim = metadata['embedding_dim']
        self.index_type = metadata['index_type']
        self.normalize = metadata['normalize']
        self.is_trained = metadata['is_trained']
        
        print(f"Index loaded from {save_dir} with {self.index.ntotal} samples")
    
    def get_total_samples(self) -> int:
        """Get total number of samples in index"""
        return self.index.ntotal


class ReportGenerator:
    """
    Report generator using retrieval-based approach
    As described in the paper
    """
    
    def __init__(self, retriever: FAISSRetriever, k: int = 1):
        """
        Args:
            retriever: FAISS retriever
            k: Number of neighbors to retrieve (k=1 for report generation)
        """
        self.retriever = retriever
        self.k = k
    
    def generate_report(
        self,
        model,
        ecg: torch.Tensor,
        device: str = "cuda"
    ) -> List[dict]:
        """
        Generate report for ECG sample using k-nearest neighbor retrieval
        
        Args:
            model: ECG-ReGen model
            ecg: ECG signals [batch_size, channels, seq_len]
            device: Device to run model on
        
        Returns:
            List of dictionaries containing generated reports
        """
        # Retrieve nearest neighbor reports
        reports, diagnoses, distances = self.retriever.retrieve_reports(
            model, ecg, k=self.k, device=device
        )
        
        results = []
        for i, (report_list, diagnosis_list, dist) in enumerate(zip(reports, diagnoses, distances)):
            # Take top-1 report (as specified in paper)
            top1_report = report_list[0] if report_list else ""
            top1_diagnosis = diagnosis_list[0] if diagnosis_list else ""
            
            result = {
                'report': top1_report,
                'diagnosis': top1_diagnosis,
                'distance': float(dist[0]),
                'retrieved_reports': report_list,
                'retrieved_diagnoses': diagnosis_list
            }
            
            results.append(result)
        
        return results
