"""
Multi-modal Fusion Module for ECG-ReGen
Fuses ECG and text representations using cross-modal attention
"""

import torch
import torch.nn as nn
from typing import Optional


class MultiModalFusion(nn.Module):
    """
    Multi-modal fusion module for combining ECG and text representations
    Uses transformer-based cross-attention mechanism
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        dim_feedforward: int = 3072,
        dropout: float = 0.1
    ):
        """
        Args:
            embedding_dim: Embedding dimension (d = 768)
            num_layers: Number of fusion layers
            num_heads: Number of attention heads
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        
        # Cross-modal attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        
        self.fusion_layers = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
    def forward(
        self,
        ecg_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        ecg_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None
    ) -> tuple:
        """
        Fuse ECG and text embeddings
        
        Args:
            ecg_embeddings: ECG embeddings of shape [batch_size, ecg_seq_len, embedding_dim]
            text_embeddings: Text embeddings of shape [batch_size, text_seq_len, embedding_dim]
            ecg_mask: Optional mask for ECG
            text_mask: Optional mask for text
        
        Returns:
            Tuple of (fused_ecg, fused_text) both of shape [batch_size, seq_len, embedding_dim]
        """
        batch_size = ecg_embeddings.size(0)
        
        # Concatenate ECG and text embeddings
        # Shape: [batch_size, ecg_seq_len + text_seq_len, embedding_dim]
        combined = torch.cat([ecg_embeddings, text_embeddings], dim=1)
        
        # Create combined mask if provided
        if ecg_mask is not None or text_mask is not None:
            if ecg_mask is None:
                ecg_mask = torch.zeros(
                    batch_size,
                    ecg_embeddings.size(1),
                    dtype=torch.bool,
                    device=ecg_embeddings.device
                )
            if text_mask is None:
                text_mask = torch.zeros(
                    batch_size,
                    text_embeddings.size(1),
                    dtype=torch.bool,
                    device=text_embeddings.device
                )
            combined_mask = torch.cat([ecg_mask, text_mask], dim=1)
        else:
            combined_mask = None
        
        # Apply fusion layers
        fused = self.fusion_layers(combined, src_key_padding_mask=combined_mask)
        
        # Apply layer normalization
        fused = self.layer_norm(fused)
        
        # Split back to ECG and text
        ecg_seq_len = ecg_embeddings.size(1)
        fused_ecg = fused[:, :ecg_seq_len, :]
        fused_text = fused[:, ecg_seq_len:, :]
        
        return fused_ecg, fused_text
    
    def get_joint_representation(
        self,
        ecg_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        pooling: str = "mean"
    ) -> torch.Tensor:
        """
        Get joint representation for ECG-text matching
        
        Args:
            ecg_embeddings: ECG embeddings [batch_size, ecg_seq_len, embedding_dim]
            text_embeddings: Text embeddings [batch_size, text_seq_len, embedding_dim]
            pooling: Pooling strategy ('mean', 'max', 'first')
        
        Returns:
            Joint representation of shape [batch_size, embedding_dim]
        """
        # Fuse embeddings
        fused_ecg, fused_text = self.forward(ecg_embeddings, text_embeddings)
        
        # Concatenate fused representations
        combined = torch.cat([fused_ecg, fused_text], dim=1)
        
        # Apply pooling
        if pooling == "mean":
            joint_repr = combined.mean(dim=1)
        elif pooling == "max":
            joint_repr = combined.max(dim=1)[0]
        elif pooling == "first":
            joint_repr = combined[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
        
        return joint_repr


class ECGTextMatchingHead(nn.Module):
    """
    Binary classification head for ECG-Text Matching (ETM) task
    Determines if ECG-text pairs are aligned (positive) or misaligned (negative)
    """
    
    def __init__(self, embedding_dim: int = 768, hidden_dim: int = 512):
        """
        Args:
            embedding_dim: Input embedding dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)  # Binary classification
        )
    
    def forward(self, joint_representation: torch.Tensor) -> torch.Tensor:
        """
        Args:
            joint_representation: Joint ECG-text representation [batch_size, embedding_dim]
        
        Returns:
            Logits for binary classification [batch_size, 1]
        """
        return self.classifier(joint_representation)
