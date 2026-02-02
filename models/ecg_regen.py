"""
Complete Multi-Modal Model for ECG-ReGen
Combines ECG encoder, text encoder, fusion module, and decoders
Implements the three pre-training tasks: MLM, MEM, ETM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
import random

from models.ecg_encoder import ECGEncoder
from models.text_encoder import TextEncoder, TextTokenizer
from models.fusion import MultiModalFusion, ECGTextMatchingHead


class ECGDecoder(nn.Module):
    """Decoder for Masked ECG Modeling (MEM) task"""
    
    def __init__(self, embedding_dim: int = 768, output_dim: int = 256):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Encoded ECG representation [batch_size, seq_len, embedding_dim]
        Returns:
            Reconstructed ECG features [batch_size, seq_len, output_dim]
        """
        return self.decoder(x)


class TextDecoder(nn.Module):
    """Decoder for Masked Language Modeling (MLM) task"""
    
    def __init__(self, embedding_dim: int = 768, vocab_size: int = 30522):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, vocab_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Encoded text representation [batch_size, seq_len, embedding_dim]
        Returns:
            Logits for vocabulary [batch_size, seq_len, vocab_size]
        """
        return self.decoder(x)


class ECGReGen(nn.Module):
    """
    Complete ECG-ReGen model for multi-modal pre-training
    Implements MLM, MEM, and ETM tasks as described in the paper
    """
    
    def __init__(
        self,
        ecg_config: dict,
        text_config: dict,
        fusion_config: dict,
        mem_mask_ratio: float = 0.75,
        mlm_mask_ratio: float = 0.15
    ):
        """
        Args:
            ecg_config: Configuration for ECG encoder
            text_config: Configuration for text encoder
            fusion_config: Configuration for fusion module
            mem_mask_ratio: Masking ratio for MEM (75% as specified)
            mlm_mask_ratio: Masking ratio for MLM (15% as specified)
        """
        super().__init__()
        
        self.mem_mask_ratio = mem_mask_ratio
        self.mlm_mask_ratio = mlm_mask_ratio
        
        # Encoders
        self.ecg_encoder = ECGEncoder(**ecg_config)
        self.text_encoder = TextEncoder(**text_config)
        
        # Fusion module
        self.fusion = MultiModalFusion(**fusion_config)
        
        # Decoders for pre-training tasks
        self.ecg_decoder = ECGDecoder(
            embedding_dim=ecg_config['embedding_dim'],
            output_dim=256  # Output dimension for ECG reconstruction
        )
        self.text_decoder = TextDecoder(
            embedding_dim=text_config['embedding_dim'],
            vocab_size=30522  # BERT vocab size
        )
        
        # ECG-Text matching head
        self.matching_head = ECGTextMatchingHead(
            embedding_dim=fusion_config['embedding_dim']
        )
        
        # Tokenizer for text processing
        self.tokenizer = TextTokenizer(text_config.get('model_name', 'bert-base-uncased'))
    
    def mask_ecg(self, ecg: torch.Tensor) -> tuple:
        """
        Apply masking to ECG signals for MEM task
        Masks 75% of patches as specified in the paper
        
        Args:
            ecg: ECG tensor [batch_size, channels, seq_len]
        
        Returns:
            Tuple of (masked_ecg, mask, original_features)
        """
        batch_size, channels, seq_len = ecg.shape
        
        # Create patch-level mask
        # For simplicity, we'll mask at the time-step level
        num_patches = seq_len
        num_masked = int(num_patches * self.mem_mask_ratio)
        
        # Create random mask for each sample in batch
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=ecg.device)
        
        for i in range(batch_size):
            # Randomly select indices to mask
            indices = torch.randperm(num_patches, device=ecg.device)[:num_masked]
            mask[i, indices] = True
        
        # Store original for reconstruction target
        original_ecg = ecg.clone()
        
        # Apply masking by setting masked regions to zero
        masked_ecg = ecg.clone()
        for i in range(batch_size):
            masked_ecg[i, :, mask[i]] = 0
        
        return masked_ecg, mask, original_ecg
    
    def mask_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple:
        """
        Apply masking to text for MLM task
        Masks 15% of tokens as specified in the paper
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            Tuple of (masked_input_ids, mlm_labels)
        """
        batch_size, seq_len = input_ids.shape
        
        # Create labels (clone input_ids)
        mlm_labels = input_ids.clone()
        
        # Create probability matrix for masking
        probability_matrix = torch.full(input_ids.shape, self.mlm_mask_ratio, device=input_ids.device)
        
        # Don't mask special tokens ([CLS], [SEP], [PAD])
        special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        special_tokens_mask[input_ids == self.tokenizer.tokenizer.cls_token_id] = True
        special_tokens_mask[input_ids == self.tokenizer.tokenizer.sep_token_id] = True
        special_tokens_mask[input_ids == self.tokenizer.tokenizer.pad_token_id] = True
        special_tokens_mask[attention_mask == 0] = True
        
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        
        # Create mask
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        # Set labels to -100 for unmasked tokens (ignore in loss)
        mlm_labels[~masked_indices] = -100
        
        # Replace masked tokens with [MASK] token (80% of the time)
        # Replace with random token 10% of the time
        # Keep original 10% of the time
        masked_input_ids = input_ids.clone()
        
        for i in range(batch_size):
            indices = masked_indices[i].nonzero(as_tuple=True)[0]
            for idx in indices:
                prob = random.random()
                if prob < 0.8:
                    # Replace with [MASK]
                    masked_input_ids[i, idx] = self.tokenizer.mask_token_id
                elif prob < 0.9:
                    # Replace with random token
                    masked_input_ids[i, idx] = random.randint(0, self.tokenizer.tokenizer.vocab_size - 1)
                # else: keep original (10%)
        
        return masked_input_ids, mlm_labels
    
    def forward(
        self,
        ecg: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_matched: torch.Tensor,
        return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for pre-training
        
        Args:
            ecg: ECG signals [batch_size, channels, seq_len]
            input_ids: Text token IDs [batch_size, seq_len]
            attention_mask: Text attention mask [batch_size, seq_len]
            is_matched: Binary labels for ETM task [batch_size]
            return_embeddings: If True, return embeddings without computing losses
        
        Returns:
            Dictionary containing losses and predictions
        """
        batch_size = ecg.size(0)
        
        # Task 1: Masked ECG Modeling (MEM)
        masked_ecg, ecg_mask, original_ecg = self.mask_ecg(ecg)
        
        # Task 2: Masked Language Modeling (MLM)
        masked_input_ids, mlm_labels = self.mask_text(input_ids, attention_mask)
        
        # Encode ECG (with masking for MEM)
        ecg_embeddings = self.ecg_encoder(masked_ecg, return_all_tokens=True)
        # Shape: [batch_size, seq_len, embedding_dim]
        
        # Encode text (with masking for MLM)
        text_embeddings = self.text_encoder(
            masked_input_ids,
            attention_mask,
            return_all_tokens=True
        )
        # Shape: [batch_size, seq_len, embedding_dim]
        
        if return_embeddings:
            # Return embeddings for inference
            ecg_pooled = self.ecg_encoder(ecg, return_all_tokens=False)
            return {'ecg_embeddings': ecg_pooled}
        
        # Multi-modal fusion
        fused_ecg, fused_text = self.fusion(ecg_embeddings, text_embeddings)
        
        # Decode for reconstruction tasks
        ecg_reconstructed = self.ecg_decoder(fused_ecg)
        text_logits = self.text_decoder(fused_text)
        
        # ECG-Text matching
        joint_repr = self.fusion.get_joint_representation(
            ecg_embeddings,
            text_embeddings,
            pooling="mean"
        )
        matching_logits = self.matching_head(joint_repr)
        
        # Compute losses
        losses = {}
        
        # MEM Loss: Reconstruction loss for masked ECG patches
        # We'll use MSE loss on the convolutional features
        # Extract features from original ECG
        with torch.no_grad():
            original_features = self.ecg_encoder.conv_layers[2](
                self.ecg_encoder.conv_layers[1](
                    self.ecg_encoder.conv_layers[0](original_ecg)
                )
            ).transpose(1, 2)
        
        # Compute loss only on masked positions
        mem_loss = F.mse_loss(
            ecg_reconstructed[ecg_mask.unsqueeze(-1).expand_as(ecg_reconstructed)],
            original_features[ecg_mask.unsqueeze(-1).expand_as(original_features)],
            reduction='mean'
        )
        losses['mem_loss'] = mem_loss
        
        # MLM Loss: Cross-entropy loss for masked tokens
        mlm_loss = F.cross_entropy(
            text_logits.view(-1, text_logits.size(-1)),
            mlm_labels.view(-1),
            ignore_index=-100
        )
        losses['mlm_loss'] = mlm_loss
        
        # ETM Loss: Binary cross-entropy for matching task
        etm_loss = F.binary_cross_entropy_with_logits(
            matching_logits.squeeze(-1),
            is_matched.float()
        )
        losses['etm_loss'] = etm_loss
        
        # Total loss
        total_loss = losses['mem_loss'] + losses['mlm_loss'] + losses['etm_loss']
        losses['total_loss'] = total_loss
        
        return losses
    
    def get_ecg_embeddings(self, ecg: torch.Tensor) -> torch.Tensor:
        """
        Get L2-normalized ECG embeddings for FAISS indexing
        
        Args:
            ecg: ECG signals [batch_size, channels, seq_len]
        
        Returns:
            L2-normalized embeddings [batch_size, embedding_dim]
        """
        return self.ecg_encoder.get_embeddings(ecg)
