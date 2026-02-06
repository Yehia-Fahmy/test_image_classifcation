"""
Configuration parameters for PyTorch Image Classification Pipeline.
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create directories if they don't exist
for dir_path in [DATA_DIR, CHECKPOINT_DIR, PLOTS_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Dataset parameters
IMAGE_SIZE = 128  # Resize images to 128x128
NUM_CLASSES = 10  # CIFAR-10 has 10 classes
BATCH_SIZE = 64
NUM_WORKERS = 4
VALIDATION_SPLIT = 0.1  # 10% of training data for validation

# CIFAR-10 class names
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# CIFAR-10 normalization values
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Model parameters
MODEL_NAME = "resnet18"
PRETRAINED = True  # Use ImageNet pretrained weights

# Training parameters
EPOCHS = 20
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
OPTIMIZER = "adam"  # Options: "adam", "sgd"
SCHEDULER_STEP_SIZE = 7
SCHEDULER_GAMMA = 0.1

# Checkpointing
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")

# Visualization parameters
FIGURE_DPI = 150
SAMPLE_IMAGES_TO_SHOW = 16  # Number of sample predictions to display
GRADCAM_SAMPLES = 8  # Number of Grad-CAM visualizations

# Device configuration
import torch

def get_device():
    """Get the best available device for training."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        print(f"Using CUDA GPU: {device_name}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU available)")
    return device

DEVICE = get_device()

# Adjust NUM_WORKERS for Mac (multiprocessing can cause issues with MPS)
if DEVICE.type == "mps":
    NUM_WORKERS = 0  # Use 0 workers on Mac to avoid multiprocessing issues with MPS
    print(f"Note: Using NUM_WORKERS=0 for MPS compatibility")

# Enable MPS fallback for unsupported operations
if DEVICE.type == "mps":
    import os
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Random seed for reproducibility
SEED = 42
