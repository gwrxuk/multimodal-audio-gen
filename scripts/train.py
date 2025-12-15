#!/usr/bin/env python3
"""
Training Script for Multimodal Audio Generation Models.

Supports training of:
- Text-to-Audio generation models
- Audio style transfer models
- Multimodal encoders for audio-text alignment
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from multimodal_audio.models import TextToAudio, AudioStyleTransfer
from multimodal_audio.multimodal import MultimodalEncoder


def parse_args():
    parser = argparse.ArgumentParser(description="Train Multimodal Audio Models")
    
    # Model selection
    parser.add_argument(
        "--model", type=str, default="text_to_audio",
        choices=["text_to_audio", "style_transfer", "multimodal_encoder"],
        help="Model to train"
    )
    
    # Data
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training data")
    parser.add_argument("--val_dir", type=str, help="Path to validation data")
    
    # Training
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Warmup steps")
    parser.add_argument("--gradient_clip", type=float, default=1.0, help="Gradient clipping")
    
    # Audio
    parser.add_argument("--sample_rate", type=int, default=22050, help="Audio sample rate")
    parser.add_argument("--audio_length", type=float, default=10.0, help="Audio length in seconds")
    
    # Checkpointing
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Output directory")
    parser.add_argument("--save_every", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    
    # Hardware
    parser.add_argument("--device", type=str, default="cuda", help="Device to train on")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision training")
    
    # Logging
    parser.add_argument("--log_every", type=int, default=100, help="Log every N steps")
    parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases logging")
    parser.add_argument("--project_name", type=str, default="multimodal-audio", help="W&B project name")
    
    return parser.parse_args()


class DummyDataset(torch.utils.data.Dataset):
    """Dummy dataset for demonstration purposes."""
    
    def __init__(self, num_samples: int = 1000, audio_length: int = 22050 * 10):
        self.num_samples = num_samples
        self.audio_length = audio_length
        self.texts = [
            "A gentle piano melody",
            "Birds chirping in a forest",
            "Ocean waves crashing",
            "Jazz saxophone solo",
            "Electronic beat with bass",
        ]
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        audio = torch.randn(1, self.audio_length)
        text = self.texts[idx % len(self.texts)]
        return {"audio": audio, "text": text}


def create_model(args):
    """Create model based on configuration."""
    if args.model == "text_to_audio":
        from multimodal_audio.models.text_to_audio import TextToAudioConfig
        config = TextToAudioConfig(
            sample_rate=args.sample_rate,
            audio_length=args.audio_length
        )
        model = TextToAudio(config)
    elif args.model == "style_transfer":
        from multimodal_audio.models.style_transfer import StyleTransferConfig
        config = StyleTransferConfig(sample_rate=args.sample_rate)
        model = AudioStyleTransfer(config)
    elif args.model == "multimodal_encoder":
        from multimodal_audio.multimodal.encoder import MultimodalConfig
        config = MultimodalConfig()
        model = MultimodalEncoder(config)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    return model


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
    args,
    scaler=None
):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        audio = batch["audio"].to(device)
        text = batch["text"]
        
        optimizer.zero_grad()
        
        if args.fp16 and scaler is not None:
            with torch.cuda.amp.autocast():
                if args.model == "text_to_audio":
                    outputs = model(audio, text=text)
                elif args.model == "multimodal_encoder":
                    outputs = model(audio=audio, text=text, return_loss=True)
                else:
                    outputs = model(audio, audio)  # Style transfer with same input
                
                loss = outputs.get("loss", outputs.get("total_loss", torch.tensor(0.0)))
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if args.model == "text_to_audio":
                outputs = model(audio, text=text)
            elif args.model == "multimodal_encoder":
                outputs = model(audio=audio, text=text, return_loss=True)
            else:
                outputs = model(audio, audio)
            
            loss = outputs.get("loss", outputs.get("total_loss", torch.tensor(0.0)))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % args.log_every == 0:
            avg_loss = total_loss / (batch_idx + 1)
            pbar.set_postfix({"loss": f"{avg_loss:.4f}"})
    
    return total_loss / num_batches


@torch.no_grad()
def validate(model: nn.Module, dataloader: DataLoader, device: str, args):
    """Run validation."""
    model.eval()
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="Validation"):
        audio = batch["audio"].to(device)
        text = batch["text"]
        
        if args.model == "text_to_audio":
            outputs = model(audio, text=text)
        elif args.model == "multimodal_encoder":
            outputs = model(audio=audio, text=text, return_loss=True)
        else:
            outputs = model(audio, audio)
        
        loss = outputs.get("loss", outputs.get("total_loss", torch.tensor(0.0)))
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    args = parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    print(f"\n{'='*60}")
    print(f"Training Multimodal Audio Model")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"{'='*60}\n")
    
    # Create model
    model = create_model(args)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Create datasets (using dummy data for demonstration)
    audio_length = int(args.sample_rate * args.audio_length)
    train_dataset = DummyDataset(num_samples=1000, audio_length=audio_length)
    val_dataset = DummyDataset(num_samples=100, audio_length=audio_length)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    # Optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if args.fp16 else None
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    best_val_loss = float("inf")
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, device, epoch, args, scaler
        )
        
        # Validate
        val_loss = validate(model, val_loader, device, args)
        
        # Update scheduler
        scheduler.step()
        
        # Logging
        print(f"\nEpoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = os.path.join(
                args.output_dir,
                f"checkpoint_epoch_{epoch+1}.pt"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"New best model saved: {best_path}")
    
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()

