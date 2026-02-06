# PyTorch Image Classification Pipeline

A complete end-to-end image classification pipeline using PyTorch with CIFAR-10 dataset, ResNet18 architecture, and comprehensive performance visualizations.

## Features

- **Dataset**: CIFAR-10 with images resized to 128x128
- **Model**: ResNet18 (with optional ImageNet pretrained weights)
- **Training**: Complete training loop with validation, checkpointing, and learning rate scheduling
- **Visualizations**:
  - Real-time training/validation loss and accuracy curves
  - Confusion matrix (counts and percentages)
  - Per-class accuracy bar chart
  - Sample predictions with confidence scores
  - Grad-CAM attention heatmaps

## Project Structure

```
├── config.py           # Configuration parameters
├── dataset.py          # Dataset loading and preprocessing
├── model.py            # ResNet18 model with Grad-CAM support
├── train.py            # Training script
├── test.py             # Testing and evaluation script
├── utils.py            # Visualization utilities
├── requirements.txt    # Python dependencies
├── checkpoints/        # Saved model checkpoints
├── plots/              # Training progress plots
├── results/            # Evaluation results and visualizations
└── data/               # Downloaded dataset
```

## Installation

1. Clone or navigate to this directory

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train the model with default settings:
```bash
python train.py
```

Train with custom parameters:
```bash
python train.py --epochs 30 --lr 0.0001 --batch-size 32
```

Resume training from a checkpoint:
```bash
python train.py --resume checkpoints/last_model.pth
```

### Testing

Evaluate the best model:
```bash
python test.py
```

Evaluate a specific checkpoint:
```bash
python test.py --checkpoint checkpoints/last_model.pth
```

## Configuration

Edit `config.py` to customize:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMAGE_SIZE` | 128 | Input image size |
| `BATCH_SIZE` | 64 | Training batch size |
| `EPOCHS` | 20 | Number of training epochs |
| `LEARNING_RATE` | 0.001 | Initial learning rate |
| `PRETRAINED` | True | Use ImageNet pretrained weights |
| `OPTIMIZER` | "adam" | Optimizer (adam or sgd) |

## Visualizations

### Training Progress

During training, plots are saved to `plots/`:
- `training_progress_latest.png` - Updated after each epoch
- `training_progress_epoch_N.png` - Snapshot at epoch N
- `training_curves_final.png` - Final training curves

### Evaluation Results

After testing, results are saved to `results/`:
- `confusion_matrix.png` - Confusion matrix heatmap
- `per_class_accuracy.png` - Per-class accuracy bar chart
- `sample_predictions.png` - Sample images with predictions
- `gradcam_visualizations.png` - Grad-CAM attention maps
- `classification_report.txt` - Precision, recall, F1-score

## CIFAR-10 Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

## Model Architecture

The model uses ResNet18 with modifications:
- Input: 3-channel RGB images (128x128)
- Backbone: ResNet18 convolutional layers
- Output: 10-class softmax classifier
- Grad-CAM hooks on the last convolutional layer

## Performance Tips

1. **GPU Acceleration**: The pipeline automatically uses CUDA if available, or MPS on Apple Silicon
2. **Data Augmentation**: Training uses random flips, rotations, and color jitter
3. **Learning Rate Scheduling**: StepLR reduces LR every 7 epochs by 0.1x
4. **Model Checkpointing**: Best and last models are saved automatically

## Troubleshooting

**Out of Memory Error**:
- Reduce `BATCH_SIZE` in `config.py`
- Reduce `NUM_WORKERS` if on Windows

**Slow Training**:
- Ensure GPU is being used (check printed device info)
- Increase `NUM_WORKERS` for faster data loading

**Dataset Download Issues**:
- The dataset is automatically downloaded on first run
- Ensure internet connection is available
- Check write permissions for `data/` directory

## License

MIT License
