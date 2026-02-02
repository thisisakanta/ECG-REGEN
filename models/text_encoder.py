"""
Text Encoder implementation for ECG-ReGen
Uses pre-trained BERT model as described in the paper
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from typing import Optional, Tuple


class TextEncoder(nn.Module):
    """
    Text Encoder based on pre-trained BERT
    As described in the ECG-ReGen paper
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        embedding_dim: int = 768,
        max_length: int = 512,
        freeze_bert: bool = False
    ):
        """
        Args:
            model_name: Name of pre-trained BERT model
            embedding_dim: Output embedding dimension (d = 768)
            max_length: Maximum sequence length
            freeze_bert: Whether to freeze BERT parameters
        """
        super().__init__()
        
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        
        # Load pre-trained BERT model
        self.bert = BertModel.from_pretrained(model_name)
        
        # Freeze BERT parameters if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Projection layer to ensure output dimension matches embedding_dim
        bert_hidden_size = self.bert.config.hidden_size
        if bert_hidden_size != embedding_dim:
            self.projection = nn.Linear(bert_hidden_size, embedding_dim)
        else:
            self.projection = nn.Identity()
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embedding_dim)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        return_all_tokens: bool = False
    ) -> torch.Tensor:
        """
        Args:
            input_ids: Token IDs of shape [batch_size, seq_len]
            attention_mask: Attention mask of shape [batch_size, seq_len]
            token_type_ids: Token type IDs of shape [batch_size, seq_len]
            return_all_tokens: If True, return all token embeddings; if False, return pooled
        
        Returns:
            If return_all_tokens=False: Tensor of shape [batch_size, embedding_dim]
            If return_all_tokens=True: Tensor of shape [batch_size, seq_len, embedding_dim]
        """
        # Forward pass through BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True
        )
        
        if return_all_tokens:
            # Return all token embeddings
            # Shape: [batch_size, seq_len, bert_hidden_size]
            sequence_output = outputs.last_hidden_state
            # Project to embedding dimension
            sequence_output = self.projection(sequence_output)
            sequence_output = self.layer_norm(sequence_output)
            return sequence_output
        else:
            # Return pooled output (CLS token representation)
            # Shape: [batch_size, bert_hidden_size]
            pooled_output = outputs.pooler_output
            # Project to embedding dimension
            pooled_output = self.projection(pooled_output)
            pooled_output = self.layer_norm(pooled_output)
            # Shape: [batch_size, embedding_dim]
            return pooled_output
    
    def get_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get text embeddings for multi-modal fusion
        
        Args:
            input_ids: Token IDs of shape [batch_size, seq_len]
            attention_mask: Attention mask of shape [batch_size, seq_len]
            token_type_ids: Token type IDs of shape [batch_size, seq_len]
        
        Returns:
            Text embeddings of shape [batch_size, embedding_dim]
        """
        return self.forward(
            input_ids,
            attention_mask,
            token_type_ids,
            return_all_tokens=False
        )


class TextTokenizer:
    """
    Wrapper for BERT tokenizer
    """
    
    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 512):
        """
        Args:
            model_name: Name of pre-trained BERT model
            max_length: Maximum sequence length
        """
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        self.mask_token = self.tokenizer.mask_token
        self.mask_token_id = self.tokenizer.mask_token_id
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> dict:
        """
        Tokenize text
        
        Args:
            text: Input text string
            add_special_tokens: Whether to add special tokens ([CLS], [SEP])
            padding: Padding strategy
            truncation: Whether to truncate
            return_tensors: Format of return tensors ('pt' for PyTorch)
        
        Returns:
            Dictionary containing input_ids, attention_mask, token_type_ids
        """
        encoded = self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            max_length=self.max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
        return encoded
    
    def batch_encode(
        self,
        texts: list,
        add_special_tokens: bool = True,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt"
    ) -> dict:
        """
        Tokenize batch of texts
        
        Args:
            texts: List of text strings
            add_special_tokens: Whether to add special tokens
            padding: Padding strategy
            truncation: Whether to truncate
            return_tensors: Format of return tensors
        
        Returns:
            Dictionary containing batched input_ids, attention_mask, token_type_ids
        """
        encoded = self.tokenizer(
            texts,
            add_special_tokens=add_special_tokens,
            max_length=self.max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors
        )
        return encoded
    
    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text
        
        Args:
            token_ids: Tensor of token IDs
            skip_special_tokens: Whether to skip special tokens
        
        Returns:
            Decoded text string
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def batch_decode(
        self,
        token_ids: torch.Tensor,
        skip_special_tokens: bool = True
    ) -> list:
        """
        Decode batch of token IDs to texts
        
        Args:
            token_ids: Tensor of token IDs [batch_size, seq_len]
            skip_special_tokens: Whether to skip special tokens
        
        Returns:
            List of decoded text strings
        """
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=skip_special_tokens)
