"""
Training script for PyTorch image classification.
Includes training loop, validation, checkpointing, and real-time visualization.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

import config
from dataset import get_dataloaders
from model import create_model, save_model
from utils import (
    plot_training_curves, 
    plot_live_training,
    save_training_history
)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train the model for one epoch.
    
    Args:
        model: The neural network model
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc='Training', leave=False)
    
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """
    Validate the model.
    
    Args:
        model: The neural network model
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to validate on
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc='Validation', leave=False)
        
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def train(resume_from=None):
    """
    Main training function.
    
    Args:
        resume_from: Path to checkpoint to resume training from (optional)
    """
    print("="*60)
    print("PYTORCH IMAGE CLASSIFICATION - TRAINING")
    print("="*60)
    
    # Set random seeds for reproducibility
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.SEED)
    
    # Get data loaders
    print("\nLoading dataset...")
    train_loader, val_loader, _ = get_dataloaders()
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    if config.OPTIMIZER.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=0.9,
            weight_decay=config.WEIGHT_DECAY
        )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.SCHEDULER_STEP_SIZE,
        gamma=config.SCHEDULER_GAMMA
    )
    
    # Initialize training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'learning_rates': []
    }
    
    start_epoch = 0
    best_val_acc = 0.0
    
    # Resume from checkpoint if specified
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('accuracy', 0.0)
        print(f"Resumed from epoch {start_epoch} with best accuracy {best_val_acc:.2f}%")
    
    print(f"\nTraining Configuration:")
    print(f"  Device: {config.DEVICE}")
    print(f"  Epochs: {config.EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Optimizer: {config.OPTIMIZER}")
    print(f"  Weight decay: {config.WEIGHT_DECAY}")
    
    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60)
    
    start_time = time.time()
    
    for epoch in range(start_epoch, config.EPOCHS):
        epoch_start = time.time()
        
        print(f"\nEpoch [{epoch+1}/{config.EPOCHS}]")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, config.DEVICE
        )
        
        # Step scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Update history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['learning_rates'].append(current_lr)
        
        # Print epoch summary
        epoch_time = time.time() - epoch_start
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"  LR: {current_lr:.6f} | Time: {epoch_time:.2f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_model(model, optimizer, epoch, val_acc, config.BEST_MODEL_PATH)
            print(f"  *** New best model saved! ***")
        
        # Save last model
        save_model(model, optimizer, epoch, val_acc, config.LAST_MODEL_PATH)
        
        # Update live training plots
        plot_live_training(
            history['train_loss'],
            history['val_loss'],
            history['train_acc'],
            history['val_acc'],
            epoch + 1
        )
    
    total_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Total training time: {total_time/60:.2f} minutes")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")
    
    # Save final training curves
    final_curves_path = os.path.join(config.PLOTS_DIR, 'training_curves_final.png')
    plot_training_curves(
        history['train_loss'],
        history['val_loss'],
        history['train_acc'],
        history['val_acc'],
        save_path=final_curves_path,
        show=False
    )
    
    # Save training history
    history_path = os.path.join(config.RESULTS_DIR, 'training_history.json')
    save_training_history(history, history_path)
    
    return history, best_val_acc


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train image classifier')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size')
    
    args = parser.parse_args()
    
    # Override config if arguments provided
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.lr:
        config.LEARNING_RATE = args.lr
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    
    # Start training
    history, best_acc = train(resume_from=args.resume)
    
    print(f"\nTraining finished with best accuracy: {best_acc:.2f}%")
