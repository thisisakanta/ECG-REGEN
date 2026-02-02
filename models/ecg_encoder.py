"""
ECG Encoder implementation for ECG-ReGen
Uses 1D convolutional layers + Transformer as described in the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class ECGConv1DBlock(nn.Module):
    """1D Convolutional block for extracting local features from ECG signals"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 15,
        stride: int = 1,
        padding: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if padding is None:
            padding = kernel_size // 2
        
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [batch_size, in_channels, seq_len]
        Returns:
            Tensor of shape [batch_size, out_channels, seq_len]
        """
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class ECGEncoder(nn.Module):
    """
    ECG Encoder using 1D Conv + Transformer architecture
    As described in the ECG-ReGen paper
    """
    
    def __init__(
        self,
        input_channels: int = 12,  # 12-lead ECG
        sequence_length: int = 1000,
        embedding_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
        conv_kernel_size: int = 15,
        patch_size: int = 200,
        pooling_strategy: str = "global_max"
    ):
        """
        Args:
            input_channels: Number of ECG channels (12 for standard 12-lead)
            sequence_length: Length of ECG sequence (L time steps)
            embedding_dim: Embedding dimension (d = 768)
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            conv_kernel_size: Kernel size for 1D convolutions
            patch_size: Size of patches for transformer
            pooling_strategy: 'global_max' or 'global_avg' or 'cls'
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.patch_size = patch_size
        self.pooling_strategy = pooling_strategy
        
        # 1D Convolutional layers to extract local features
        self.conv_layers = nn.ModuleList([
            ECGConv1DBlock(input_channels, 64, conv_kernel_size, dropout=dropout),
            ECGConv1DBlock(64, 128, conv_kernel_size, dropout=dropout),
            ECGConv1DBlock(128, 256, conv_kernel_size, dropout=dropout),
        ])
        
        # Projection to embedding dimension
        self.conv_to_embedding = nn.Linear(256, embedding_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(embedding_dim, sequence_length, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=False,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_all_tokens: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: ECG signal of shape [batch_size, channels, seq_len]
            mask: Optional mask for transformer
            return_all_tokens: If True, return all token embeddings; if False, return pooled embedding
        
        Returns:
            If return_all_tokens=False: Tensor of shape [batch_size, embedding_dim]
            If return_all_tokens=True: Tensor of shape [batch_size, seq_len, embedding_dim]
        """
        batch_size = x.size(0)
        
        # Apply 1D convolutional layers
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        
        # x shape: [batch_size, 256, seq_len]
        # Transpose for linear layer: [batch_size, seq_len, 256]
        x = x.transpose(1, 2)
        
        # Project to embedding dimension
        x = self.conv_to_embedding(x)
        # x shape: [batch_size, seq_len, embedding_dim]
        
        # Transpose to [seq_len, batch_size, embedding_dim] for transformer
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Apply transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        # x shape: [seq_len, batch_size, embedding_dim]
        
        # Apply layer normalization
        x = self.layer_norm(x)
        
        # Transpose back to [batch_size, seq_len, embedding_dim]
        x = x.transpose(0, 1)
        
        if return_all_tokens:
            return x
        
        # Apply pooling strategy as specified in paper (global max pooling)
        if self.pooling_strategy == "global_max":
            # Global max pooling over sequence dimension
            pooled_output = torch.max(x, dim=1)[0]
        elif self.pooling_strategy == "global_avg":
            # Global average pooling
            pooled_output = torch.mean(x, dim=1)
        elif self.pooling_strategy == "cls":
            # Use first token as in BERT
            pooled_output = x[:, 0, :]
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
        
        # pooled_output shape: [batch_size, embedding_dim]
        return pooled_output
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get L2-normalized embeddings for FAISS indexing
        As specified in the paper
        
        Args:
            x: ECG signal of shape [batch_size, channels, seq_len]
        
        Returns:
            L2-normalized embeddings of shape [batch_size, embedding_dim]
        """
        embeddings = self.forward(x, return_all_tokens=False)
        # L2 normalization
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings
