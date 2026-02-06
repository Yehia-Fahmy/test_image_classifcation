"""
Visualization utilities for the image classification pipeline.
Provides functions for plotting training curves, confusion matrices,
sample predictions, and Grad-CAM visualizations.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch

import config


def set_plot_style():
    """Set consistent plot styling."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['legend.fontsize'] = 12


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, 
                         save_path=None, show=True):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        train_accs: List of training accuracies per epoch
        val_accs: List of validation accuracies per epoch
        save_path: Path to save the figure (optional)
        show: Whether to display the plot
    """
    set_plot_style()
    
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_live_training(train_losses, val_losses, train_accs, val_accs, epoch):
    """
    Update training plots in real-time during training.
    Called after each epoch to update the visualization.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        train_accs: List of training accuracies per epoch
        val_accs: List of validation accuracies per epoch
        epoch: Current epoch number
    """
    # Save intermediate plot
    save_path = os.path.join(config.PLOTS_DIR, f'training_progress_epoch_{epoch}.png')
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, 
                        save_path=save_path, show=False)
    
    # Also save as 'latest'
    latest_path = os.path.join(config.PLOTS_DIR, 'training_progress_latest.png')
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, 
                        save_path=latest_path, show=False)


def plot_confusion_matrix(y_true, y_pred, class_names=config.CLASS_NAMES, 
                          save_path=None, show=True):
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the figure (optional)
        show: Whether to display the plot
    """
    set_plot_style()
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize for percentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title('Confusion Matrix (Counts)')
    
    # Percentages
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].set_title('Confusion Matrix (Percentages)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
    
    return cm


def visualize_predictions(images, true_labels, pred_labels, pred_probs=None,
                          class_names=config.CLASS_NAMES, num_images=16,
                          save_path=None, show=True):
    """
    Display a grid of images with their true and predicted labels.
    
    Args:
        images: Tensor of images (N, C, H, W) - should be denormalized
        true_labels: True label indices
        pred_labels: Predicted label indices
        pred_probs: Prediction probabilities (optional)
        class_names: List of class names
        num_images: Number of images to display
        save_path: Path to save the figure (optional)
        show: Whether to display the plot
    """
    set_plot_style()
    
    num_images = min(num_images, len(images))
    rows = int(np.ceil(np.sqrt(num_images)))
    cols = int(np.ceil(num_images / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = axes.flatten() if num_images > 1 else [axes]
    
    for idx in range(num_images):
        ax = axes[idx]
        
        # Convert tensor to numpy for display
        img = images[idx]
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        
        # Handle channel ordering (C, H, W) -> (H, W, C)
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        
        # Clip values to valid range
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        ax.axis('off')
        
        true_label = class_names[true_labels[idx]]
        pred_label = class_names[pred_labels[idx]]
        
        # Color code: green for correct, red for incorrect
        color = 'green' if true_labels[idx] == pred_labels[idx] else 'red'
        
        if pred_probs is not None:
            conf = pred_probs[idx] * 100
            title = f'True: {true_label}\nPred: {pred_label} ({conf:.1f}%)'
        else:
            title = f'True: {true_label}\nPred: {pred_label}'
        
        ax.set_title(title, color=color, fontsize=10)
    
    # Hide empty subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Sample Predictions', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Predictions visualization saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_gradcam(images, cams, true_labels, pred_labels,
                      class_names=config.CLASS_NAMES, num_images=8,
                      save_path=None, show=True):
    """
    Display Grad-CAM visualizations overlayed on images.
    
    Args:
        images: Tensor of images (N, C, H, W) - should be denormalized
        cams: Grad-CAM heatmaps (N, H, W)
        true_labels: True label indices
        pred_labels: Predicted label indices
        class_names: List of class names
        num_images: Number of images to display
        save_path: Path to save the figure (optional)
        show: Whether to display the plot
    """
    set_plot_style()
    
    num_images = min(num_images, len(images))
    
    fig, axes = plt.subplots(num_images, 3, figsize=(12, 4 * num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_images):
        # Original image
        img = images[idx]
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        img = np.clip(img, 0, 1)
        
        # Grad-CAM heatmap
        cam = cams[idx]
        if isinstance(cam, torch.Tensor):
            cam = cam.cpu().numpy()
        
        # Create overlay
        heatmap = plt.cm.jet(cam)[:, :, :3]
        overlay = 0.5 * img + 0.5 * heatmap
        overlay = np.clip(overlay, 0, 1)
        
        # Plot original image
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title('Original Image')
        axes[idx, 0].axis('off')
        
        # Plot Grad-CAM heatmap
        axes[idx, 1].imshow(cam, cmap='jet')
        axes[idx, 1].set_title('Grad-CAM Heatmap')
        axes[idx, 1].axis('off')
        
        # Plot overlay
        axes[idx, 2].imshow(overlay)
        true_label = class_names[true_labels[idx]]
        pred_label = class_names[pred_labels[idx]]
        color = 'green' if true_labels[idx] == pred_labels[idx] else 'red'
        axes[idx, 2].set_title(f'True: {true_label} | Pred: {pred_label}', color=color)
        axes[idx, 2].axis('off')
    
    plt.suptitle('Grad-CAM Attention Visualization', fontsize=16, y=1.01)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Grad-CAM visualization saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_class_accuracy(y_true, y_pred, class_names=config.CLASS_NAMES,
                        save_path=None, show=True):
    """
    Plot per-class accuracy as a bar chart.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the figure (optional)
        show: Whether to display the plot
    """
    set_plot_style()
    
    # Calculate per-class accuracy
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(class_names)))
    bars = ax.bar(class_names, per_class_acc, color=colors)
    
    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-Class Accuracy')
    ax.set_ylim(0, 105)
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches='tight')
        print(f"Per-class accuracy saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def print_classification_report(y_true, y_pred, class_names=config.CLASS_NAMES,
                                 save_path=None):
    """
    Print and optionally save the classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the report (optional)
    """
    report = classification_report(y_true, y_pred, target_names=class_names)
    
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)
    print("="*60)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write("CLASSIFICATION REPORT\n")
            f.write("="*60 + "\n")
            f.write(report)
            f.write("\n" + "="*60)
        print(f"Classification report saved to {save_path}")
    
    return report


def denormalize_image(image, mean=config.CIFAR10_MEAN, std=config.CIFAR10_STD):
    """
    Denormalize an image tensor for visualization.
    
    Args:
        image: Normalized image tensor (C, H, W) or (N, C, H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Denormalized image tensor
    """
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if image.dim() == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    
    return image * std.to(image.device) + mean.to(image.device)


def save_training_history(history, save_path):
    """
    Save training history to a file.
    
    Args:
        history: Dictionary containing training metrics
        save_path: Path to save the history
    """
    import json
    
    # Convert numpy arrays to lists for JSON serialization
    history_serializable = {}
    for key, value in history.items():
        if isinstance(value, np.ndarray):
            history_serializable[key] = value.tolist()
        elif isinstance(value, list):
            history_serializable[key] = value
        else:
            history_serializable[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(history_serializable, f, indent=2)
    
    print(f"Training history saved to {save_path}")


def load_training_history(load_path):
    """
    Load training history from a file.
    
    Args:
        load_path: Path to load the history from
        
    Returns:
        Dictionary containing training metrics
    """
    import json
    
    with open(load_path, 'r') as f:
        history = json.load(f)
    
    return history


if __name__ == "__main__":
    # Test visualization functions with dummy data
    print("Testing visualization utilities...")
    
    # Generate dummy data
    epochs = 10
    train_losses = [2.5 - 0.2*i + np.random.random()*0.1 for i in range(epochs)]
    val_losses = [2.6 - 0.18*i + np.random.random()*0.1 for i in range(epochs)]
    train_accs = [20 + 7*i + np.random.random()*2 for i in range(epochs)]
    val_accs = [18 + 6.5*i + np.random.random()*2 for i in range(epochs)]
    
    # Test training curves
    print("\nTesting training curves...")
    save_path = os.path.join(config.PLOTS_DIR, 'test_training_curves.png')
    plot_training_curves(train_losses, val_losses, train_accs, val_accs,
                        save_path=save_path, show=False)
    
    # Test confusion matrix
    print("\nTesting confusion matrix...")
    y_true = np.random.randint(0, 10, 100)
    y_pred = np.random.randint(0, 10, 100)
    save_path = os.path.join(config.PLOTS_DIR, 'test_confusion_matrix.png')
    plot_confusion_matrix(y_true, y_pred, save_path=save_path, show=False)
    
    print("\nVisualization tests completed!")
