"""Training script for Urdu text summarization with adapters."""

import os
import torch
import argparse
from tqdm import tqdm
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup

from config import Config
from model import UrduSummarizationModel
from dataset import UrduNewsDataset, create_data_loader

def train_epoch(model, data_loader, optimizer, scheduler, device, epoch, writer):
    """Train the model for one epoch."""
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch + 1}")
    
    for step, batch in enumerate(progress_bar):
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward pass
        outputs = model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        # Backward pass and optimize
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Update progress
        progress_bar.set_postfix({"loss": loss.item()})
        
        # Log to tensorboard
        if writer:
            writer.add_scalar('train/loss', loss.item(), epoch * len(data_loader) + step)
    
    return total_loss / len(data_loader)

def evaluate(model, data_loader, device):
    """Evaluate the model on the validation set."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            outputs = model.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )
            
            total_loss += outputs.loss.item()
    
    return total_loss / len(data_loader)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train Urdu text summarization model')
    parser.add_argument('--data_dir', type=str, default=os.path.join('dataset', 'processed'),
                       help='Directory containing processed data')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory for model checkpoints')
    parser.add_argument('--batch_size', type=int, default=Config.BATCH_SIZE,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=Config.NUM_EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=Config.LEARNING_RATE,
                       help='Learning rate')
    parser.add_argument('--max_source_length', type=int, default=Config.MAX_SOURCE_LENGTH,
                       help='Maximum source sequence length')
    parser.add_argument('--max_target_length', type=int, default=Config.MAX_TARGET_LENGTH,
                       help='Maximum target sequence length')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize model and tokenizer
    print("Initializing model...")
    model = UrduSummarizationModel()
    device = next(model.model.parameters()).device
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = UrduNewsDataset(
        os.path.join(args.data_dir, 'train.csv'),
        tokenizer=model.tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length
    )
    
    val_dataset = UrduNewsDataset(
        os.path.join(args.data_dir, 'val.csv'),
        tokenizer=model.tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length
    )
    
    # Create data loaders
    train_loader = create_data_loader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = create_data_loader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Set up optimizer and scheduler
    optimizer = AdamW(model.model.parameters(), lr=args.learning_rate)
    total_steps = len(train_loader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Set up tensorboard
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'runs'))
    
    # Training loop
    print("Starting training...")
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        # Train for one epoch
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch, writer
        )
        
        # Evaluate on validation set
        val_loss = evaluate(model, val_loader, device)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Log to tensorboard
        writer.add_scalar('val/loss', val_loss, epoch)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(os.path.join(args.output_dir, 'best_model'))
            print(f"New best model saved with val loss: {val_loss:.4f}")
        
        # Save checkpoint
        checkpoint_dir = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}')
        model.save(checkpoint_dir)
    
    # Close tensorboard writer
    writer.close()
    print("Training complete!")

if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    main()
