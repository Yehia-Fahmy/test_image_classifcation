"""
Model module for image classification.
Implements ResNet18 with Grad-CAM support for visualization.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

import config


class ImageClassifier(nn.Module):
    """
    Image classifier based on ResNet18 architecture.
    Includes hooks for Grad-CAM visualization.
    """
    
    def __init__(self, num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED):
        """
        Initialize the classifier.
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use ImageNet pretrained weights
        """
        super(ImageClassifier, self).__init__()
        
        # Load ResNet18
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1
            self.model = models.resnet18(weights=weights)
            print("Loaded ResNet18 with ImageNet pretrained weights")
        else:
            self.model = models.resnet18(weights=None)
            print("Loaded ResNet18 without pretrained weights")
        
        # Modify the final fully connected layer for our number of classes
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        
        # For Grad-CAM: store activations and gradients
        self.gradients = None
        self.activations = None
        
        # Register hooks on the last convolutional layer (layer4)
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks for Grad-CAM."""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Register hooks on the last conv layer (layer4[-1])
        target_layer = self.model.layer4[-1]
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)
    
    def forward(self, x):
        """Forward pass through the network."""
        return self.model(x)
    
    def get_activations(self):
        """Get the activations from the last conv layer."""
        return self.activations
    
    def get_gradients(self):
        """Get the gradients from the last conv layer."""
        return self.gradients


def create_model(num_classes=config.NUM_CLASSES, pretrained=config.PRETRAINED):
    """
    Create and return a model instance.
    
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        
    Returns:
        ImageClassifier model moved to the configured device
    """
    model = ImageClassifier(num_classes=num_classes, pretrained=pretrained)
    model = model.to(config.DEVICE)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel: {config.MODEL_NAME}")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {config.DEVICE}")
    
    return model


def load_model(checkpoint_path, num_classes=config.NUM_CLASSES):
    """
    Load a model from a checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        num_classes: Number of output classes
        
    Returns:
        Loaded model moved to the configured device
    """
    model = ImageClassifier(num_classes=num_classes, pretrained=False)
    
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'unknown')
        accuracy = checkpoint.get('accuracy', 'unknown')
        print(f"Loaded model from epoch {epoch} with accuracy {accuracy}")
    else:
        model.load_state_dict(checkpoint)
        print(f"Loaded model state dict")
    
    model = model.to(config.DEVICE)
    model.eval()
    
    return model


def save_model(model, optimizer, epoch, accuracy, path):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        epoch: Current epoch number
        accuracy: Current accuracy
        path: Path to save the checkpoint
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy,
    }, path)
    print(f"Model saved to {path}")


class GradCAM:
    """
    Grad-CAM implementation for visualizing model attention.
    """
    
    def __init__(self, model):
        """
        Initialize Grad-CAM with a model.
        
        Args:
            model: ImageClassifier instance with registered hooks
        """
        self.model = model
        self.model.eval()
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap for an input image.
        
        Args:
            input_image: Input tensor of shape (1, C, H, W)
            target_class: Target class index. If None, uses predicted class.
            
        Returns:
            cam: Grad-CAM heatmap normalized to [0, 1]
            predicted_class: The predicted class index
        """
        # Ensure model is in eval mode
        self.model.eval()
        
        # Forward pass
        input_image.requires_grad_(True)
        output = self.model(input_image)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        predicted_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.model.get_gradients()  # (1, C, H, W)
        activations = self.model.get_activations()  # (1, C, H, W)
        
        # Global average pooling of gradients
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H, W)
        
        # Apply ReLU (we only care about positive influence)
        cam = torch.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        # Resize to input image size
        cam = nn.functional.interpolate(
            cam,
            size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
            mode='bilinear',
            align_corners=False
        )
        
        return cam.squeeze().cpu().numpy(), predicted_class


if __name__ == "__main__":
    # Test the model
    print("Testing model module...")
    
    # Create model
    model = create_model()
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).to(config.DEVICE)
    output = model(dummy_input)
    print(f"\nTest forward pass:")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    
    # Test Grad-CAM
    print(f"\nTesting Grad-CAM...")
    gradcam = GradCAM(model)
    single_input = dummy_input[0:1]
    cam, pred_class = gradcam.generate_cam(single_input)
    print(f"  CAM shape: {cam.shape}")
    print(f"  Predicted class: {pred_class}")
