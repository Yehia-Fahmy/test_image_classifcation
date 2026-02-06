"""
Dataset module for CIFAR-10 image classification.
Handles data loading, preprocessing, augmentation, and DataLoader creation.
"""

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import numpy as np

import config


def get_train_transforms():
    """
    Get training data transforms with augmentation.
    Resizes images to 128x128 and applies various augmentations.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ),
        transforms.ToTensor(),
        transforms.Normalize(config.CIFAR10_MEAN, config.CIFAR10_STD),
    ])


def get_val_transforms():
    """
    Get validation/test data transforms without augmentation.
    Only resizes and normalizes.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.CIFAR10_MEAN, config.CIFAR10_STD),
    ])


def get_denormalize_transform():
    """
    Get denormalization transform for visualization.
    Inverts the normalization to recover original pixel values.
    """
    mean = torch.tensor(config.CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(config.CIFAR10_STD).view(3, 1, 1)
    
    def denormalize(tensor):
        return tensor * std + mean
    
    return denormalize


def get_dataloaders():
    """
    Create and return train, validation, and test DataLoaders.
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Set random seed for reproducibility
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # Download and load CIFAR-10 training set
    full_train_dataset = datasets.CIFAR10(
        root=config.DATA_DIR,
        train=True,
        download=True,
        transform=None  # We'll apply transforms later
    )
    
    # Calculate split sizes
    total_train = len(full_train_dataset)
    val_size = int(total_train * config.VALIDATION_SPLIT)
    train_size = total_train - val_size
    
    # Split into train and validation sets
    train_indices, val_indices = random_split(
        range(total_train),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.SEED)
    )
    
    # Create separate datasets with appropriate transforms
    train_dataset = CIFAR10WithTransform(
        full_train_dataset,
        list(train_indices),
        get_train_transforms()
    )
    
    val_dataset = CIFAR10WithTransform(
        full_train_dataset,
        list(val_indices),
        get_val_transforms()
    )
    
    # Download and load CIFAR-10 test set
    test_dataset = datasets.CIFAR10(
        root=config.DATA_DIR,
        train=False,
        download=True,
        transform=get_val_transforms()
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == "cuda" else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == "cuda" else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE.type == "cuda" else False
    )
    
    print(f"Dataset loaded successfully!")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Image size: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    
    return train_loader, val_loader, test_loader


class CIFAR10WithTransform(torch.utils.data.Dataset):
    """
    Custom dataset wrapper that applies transforms to a subset of CIFAR-10.
    This allows different transforms for train and validation splits.
    """
    
    def __init__(self, dataset, indices, transform):
        """
        Args:
            dataset: Original CIFAR-10 dataset
            indices: List of indices to include
            transform: Transforms to apply
        """
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, label = self.dataset[real_idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_sample_images(num_samples=16):
    """
    Get sample images from the test set for visualization.
    
    Args:
        num_samples: Number of samples to return
        
    Returns:
        tuple: (images, labels) as numpy arrays
    """
    # Load without normalization for visualization
    viz_transforms = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    
    dataset = datasets.CIFAR10(
        root=config.DATA_DIR,
        train=False,
        download=True,
        transform=viz_transforms
    )
    
    # Get random samples
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    images = []
    labels = []
    
    for idx in indices:
        img, label = dataset[idx]
        images.append(img)
        labels.append(label)
    
    return torch.stack(images), torch.tensor(labels)


if __name__ == "__main__":
    # Test the data loading
    print("Testing dataset module...")
    train_loader, val_loader, test_loader = get_dataloaders()
    
    # Get a batch and print info
    images, labels = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  Images shape: {images.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Label values: {labels[:8].tolist()}")
    print(f"  Class names: {[config.CLASS_NAMES[l] for l in labels[:8].tolist()]}")
