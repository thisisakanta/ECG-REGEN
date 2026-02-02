"""
Training script for ECG-ReGen model
Implements the pre-training procedure as described in the paper
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import argparse
from tqdm import tqdm
import numpy as np

from config import Config
from models.ecg_regen import ECGReGen
from models.text_encoder import TextTokenizer
from data.dataset import get_dataloaders


class Trainer:
    """Trainer for ECG-ReGen model"""
    
    def __init__(
        self,
        model: ECGReGen,
        tokenizer: TextTokenizer,
        train_loader,
        val_loader,
        config: Config,
        device: str = "cuda"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Move model to device
        self.model.to(device)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler with warmup
        self.scheduler = self._create_scheduler()
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir=os.path.join(config.CHECKPOINT_DIR, 'logs'))
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _create_scheduler(self):
        """Create learning rate scheduler with warmup"""
        def lr_lambda(step):
            warmup_steps = self.config.WARMUP_EPOCHS * len(self.train_loader)
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            return 1.0
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_epoch(self) -> dict:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_mem_loss = 0
        total_mlm_loss = 0
        total_etm_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            ecg = batch['ecg'].to(self.device)
            reports = batch['report']
            is_matched = batch['is_matched'].to(self.device)
            
            # Tokenize reports
            tokenized = self.tokenizer.batch_encode(reports)
            input_ids = tokenized['input_ids'].to(self.device)
            attention_mask = tokenized['attention_mask'].to(self.device)
            
            # Forward pass
            losses = self.model(
                ecg=ecg,
                input_ids=input_ids,
                attention_mask=attention_mask,
                is_matched=is_matched
            )
            
            loss = losses['total_loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            total_mem_loss += losses['mem_loss'].item()
            total_mlm_loss += losses['mlm_loss'].item()
            total_etm_loss += losses['etm_loss'].item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'mem': f"{losses['mem_loss'].item():.4f}",
                'mlm': f"{losses['mlm_loss'].item():.4f}",
                'etm': f"{losses['etm_loss'].item():.4f}"
            })
            
            # Log to tensorboard
            self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
            self.writer.add_scalar('Train/MEM_Loss', losses['mem_loss'].item(), self.global_step)
            self.writer.add_scalar('Train/MLM_Loss', losses['mlm_loss'].item(), self.global_step)
            self.writer.add_scalar('Train/ETM_Loss', losses['etm_loss'].item(), self.global_step)
            self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            self.global_step += 1
        
        # Calculate average losses
        num_batches = len(self.train_loader)
        metrics = {
            'loss': total_loss / num_batches,
            'mem_loss': total_mem_loss / num_batches,
            'mlm_loss': total_mlm_loss / num_batches,
            'etm_loss': total_etm_loss / num_batches
        }
        
        return metrics
    
    @torch.no_grad()
    def validate(self) -> dict:
        """Validate model"""
        self.model.eval()
        
        total_loss = 0
        total_mem_loss = 0
        total_mlm_loss = 0
        total_etm_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            # Move batch to device
            ecg = batch['ecg'].to(self.device)
            reports = batch['report']
            is_matched = batch['is_matched'].to(self.device)
            
            # Tokenize reports
            tokenized = self.tokenizer.batch_encode(reports)
            input_ids = tokenized['input_ids'].to(self.device)
            attention_mask = tokenized['attention_mask'].to(self.device)
            
            # Forward pass
            losses = self.model(
                ecg=ecg,
                input_ids=input_ids,
                attention_mask=attention_mask,
                is_matched=is_matched
            )
            
            # Update metrics
            total_loss += losses['total_loss'].item()
            total_mem_loss += losses['mem_loss'].item()
            total_mlm_loss += losses['mlm_loss'].item()
            total_etm_loss += losses['etm_loss'].item()
        
        # Calculate average losses
        num_batches = len(self.val_loader)
        metrics = {
            'loss': total_loss / num_batches,
            'mem_loss': total_mem_loss / num_batches,
            'mlm_loss': total_mlm_loss / num_batches,
            'etm_loss': total_etm_loss / num_batches
        }
        
        return metrics
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
        
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config.get_config_dict()
        }
        
        filepath = os.path.join(self.config.CHECKPOINT_DIR, filename)
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Checkpoint loaded from {filepath}")
    
    def train(self, num_epochs: int):
        """Full training loop"""
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Log epoch metrics
            print(f"\nEpoch {epoch}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            
            self.writer.add_scalar('Epoch/Train_Loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('Epoch/Val_Loss', val_metrics['loss'], epoch)
            
            # Save checkpoint
            if (epoch + 1) % self.config.SAVE_CHECKPOINT_EVERY == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch}.pt")
            
            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint("best_model.pt")
                print(f"  New best model saved! Val Loss: {val_metrics['loss']:.4f}")
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        print("Training completed!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description="Train ECG-ReGen model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to PTB-XL dataset")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Checkpoint directory")
    parser.add_argument("--num_epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Update config
    Config.DATA_DIR = args.data_dir
    Config.CHECKPOINT_DIR = args.checkpoint_dir
    Config.BATCH_SIZE = args.batch_size
    Config.DEVICE = args.device
    
    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=Config.DATA_DIR,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        sampling_rate=500,
        sequence_length=Config.ECG_SEQUENCE_LENGTH
    )
    
    # Create model
    print("Creating model...")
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
    
    model = ECGReGen(
        ecg_config=ecg_config,
        text_config=text_config,
        fusion_config=fusion_config,
        mem_mask_ratio=Config.MEM_MASK_RATIO,
        mlm_mask_ratio=Config.MLM_MASK_RATIO
    )
    
    tokenizer = TextTokenizer(Config.TEXT_ENCODER_MODEL)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=Config,
        device=Config.DEVICE
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train(num_epochs=args.num_epochs)


if __name__ == "__main__":
    main()
