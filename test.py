"""
Testing and evaluation script for PyTorch image classification.
Generates comprehensive visualizations including confusion matrix,
sample predictions, Grad-CAM attention maps, and performance metrics.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

import config
from dataset import get_dataloaders, get_denormalize_transform
from model import load_model, GradCAM
from utils import (
    plot_confusion_matrix,
    visualize_predictions,
    visualize_gradcam,
    plot_class_accuracy,
    print_classification_report,
    denormalize_image
)


def evaluate_model(model, test_loader, device):
    """
    Evaluate the model on the test set.
    
    Args:
        model: The trained model
        test_loader: DataLoader for test data
        device: Device to evaluate on
        
    Returns:
        tuple: (all_predictions, all_labels, all_probs, all_images)
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_probs = []
    all_images = []
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc='Evaluating')
        
        for images, labels in progress_bar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            
            # Get predictions
            _, predicted = outputs.max(1)
            
            # Store results
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_images.extend(images.cpu())
            
            # Calculate accuracy
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            progress_bar.set_postfix({'acc': f'{100.*correct/total:.2f}%'})
    
    accuracy = 100. * correct / total
    
    return (
        np.array(all_predictions),
        np.array(all_labels),
        np.array(all_probs),
        all_images,
        accuracy
    )


def get_sample_indices(predictions, labels, num_correct=8, num_incorrect=8):
    """
    Get indices for sample correct and incorrect predictions.
    
    Args:
        predictions: Array of predictions
        labels: Array of true labels
        num_correct: Number of correct samples to get
        num_incorrect: Number of incorrect samples to get
        
    Returns:
        tuple: (correct_indices, incorrect_indices)
    """
    correct_mask = predictions == labels
    incorrect_mask = ~correct_mask
    
    correct_indices = np.where(correct_mask)[0]
    incorrect_indices = np.where(incorrect_mask)[0]
    
    # Randomly sample
    np.random.shuffle(correct_indices)
    np.random.shuffle(incorrect_indices)
    
    correct_indices = correct_indices[:num_correct]
    incorrect_indices = incorrect_indices[:num_incorrect]
    
    return correct_indices, incorrect_indices


def generate_gradcam_visualizations(model, images, labels, predictions, 
                                    indices, device, save_path=None):
    """
    Generate Grad-CAM visualizations for selected images.
    
    Args:
        model: The trained model
        images: List of image tensors
        labels: Array of true labels
        predictions: Array of predictions
        indices: Indices of images to visualize
        device: Device to use
        save_path: Path to save the visualization
    """
    gradcam = GradCAM(model)
    
    # Collect images and CAMs
    viz_images = []
    viz_cams = []
    viz_labels = []
    viz_preds = []
    
    for idx in indices:
        img = images[idx].unsqueeze(0).to(device)
        img.requires_grad = True
        
        # Generate CAM
        cam, _ = gradcam.generate_cam(img)
        
        # Denormalize image for visualization
        denorm_img = denormalize_image(images[idx])
        
        viz_images.append(denorm_img)
        viz_cams.append(cam)
        viz_labels.append(labels[idx])
        viz_preds.append(predictions[idx])
    
    # Visualize
    visualize_gradcam(
        viz_images, viz_cams, viz_labels, viz_preds,
        num_images=len(indices),
        save_path=save_path,
        show=False
    )


def test(checkpoint_path=None):
    """
    Main testing function.
    
    Args:
        checkpoint_path: Path to the model checkpoint
    """
    print("="*60)
    print("PYTORCH IMAGE CLASSIFICATION - TESTING")
    print("="*60)
    
    # Set random seed
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    
    # Determine checkpoint path
    if checkpoint_path is None:
        checkpoint_path = config.BEST_MODEL_PATH
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Please train the model first using train.py"
        )
    
    # Load data
    print("\nLoading test dataset...")
    _, _, test_loader = get_dataloaders()
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    model = load_model(checkpoint_path)
    
    # Evaluate
    print("\nEvaluating model...")
    predictions, labels, probs, images, accuracy = evaluate_model(
        model, test_loader, config.DEVICE
    )
    
    print(f"\n{'='*60}")
    print(f"TEST RESULTS")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Total test samples: {len(labels)}")
    print(f"Correct predictions: {(predictions == labels).sum()}")
    print(f"Incorrect predictions: {(predictions != labels).sum()}")
    
    # Create results directory
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # 1. Confusion Matrix
    print("\nGenerating confusion matrix...")
    cm_path = os.path.join(config.RESULTS_DIR, 'confusion_matrix.png')
    plot_confusion_matrix(
        labels, predictions,
        save_path=cm_path,
        show=False
    )
    
    # 2. Per-class Accuracy
    print("Generating per-class accuracy chart...")
    class_acc_path = os.path.join(config.RESULTS_DIR, 'per_class_accuracy.png')
    plot_class_accuracy(
        labels, predictions,
        save_path=class_acc_path,
        show=False
    )
    
    # 3. Classification Report
    print("Generating classification report...")
    report_path = os.path.join(config.RESULTS_DIR, 'classification_report.txt')
    print_classification_report(
        labels, predictions,
        save_path=report_path
    )
    
    # 4. Sample Predictions
    print("Generating sample predictions visualization...")
    
    # Get sample indices (mix of correct and incorrect)
    correct_idx, incorrect_idx = get_sample_indices(
        predictions, labels, 
        num_correct=8, 
        num_incorrect=8
    )
    sample_indices = np.concatenate([correct_idx, incorrect_idx])
    np.random.shuffle(sample_indices)
    sample_indices = sample_indices[:config.SAMPLE_IMAGES_TO_SHOW]
    
    # Get denormalized images for visualization
    sample_images = []
    sample_labels = []
    sample_preds = []
    sample_probs = []
    
    for idx in sample_indices:
        denorm_img = denormalize_image(images[idx])
        sample_images.append(denorm_img)
        sample_labels.append(labels[idx])
        sample_preds.append(predictions[idx])
        sample_probs.append(probs[idx].max())
    
    sample_images = torch.stack(sample_images)
    
    pred_viz_path = os.path.join(config.RESULTS_DIR, 'sample_predictions.png')
    visualize_predictions(
        sample_images, sample_labels, sample_preds, sample_probs,
        num_images=len(sample_indices),
        save_path=pred_viz_path,
        show=False
    )
    
    # 5. Grad-CAM Visualizations
    print("Generating Grad-CAM visualizations...")
    
    # Get some misclassified samples for Grad-CAM
    _, misclassified_idx = get_sample_indices(
        predictions, labels,
        num_correct=config.GRADCAM_SAMPLES // 2,
        num_incorrect=config.GRADCAM_SAMPLES // 2
    )
    
    # Also get some correctly classified samples
    correct_idx_gradcam, _ = get_sample_indices(
        predictions, labels,
        num_correct=config.GRADCAM_SAMPLES // 2,
        num_incorrect=0
    )
    
    gradcam_indices = np.concatenate([correct_idx_gradcam, misclassified_idx])
    gradcam_indices = gradcam_indices[:config.GRADCAM_SAMPLES]
    
    gradcam_path = os.path.join(config.RESULTS_DIR, 'gradcam_visualizations.png')
    generate_gradcam_visualizations(
        model, images, labels, predictions,
        gradcam_indices, config.DEVICE,
        save_path=gradcam_path
    )
    
    # Summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: {config.RESULTS_DIR}")
    print(f"\nGenerated visualizations:")
    print(f"  - {cm_path}")
    print(f"  - {class_acc_path}")
    print(f"  - {report_path}")
    print(f"  - {pred_viz_path}")
    print(f"  - {gradcam_path}")
    
    return accuracy


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test image classifier')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint')
    
    args = parser.parse_args()
    
    # Run testing
    accuracy = test(checkpoint_path=args.checkpoint)
    
    print(f"\nFinal test accuracy: {accuracy:.2f}%")
