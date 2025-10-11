# CIFAR-100 ResNet34 Classifier

A custom implementation of ResNet34 architecture trained on the CIFAR-100 dataset, achieving **78.94% test accuracy** in 100 epochs.

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Best Test Accuracy** | 78.94% |
| **Final Test Accuracy** | 78.86% |
| **Training Time** | 3.71 hours |
| **Epochs** | 100 |
| **Dataset** | CIFAR-100 (100 classes) |

## 🏗️ Model Architecture

### ResNet34 Configuration

The model uses a custom ResNet34 architecture optimized for CIFAR-100:

```
Input (3x32x32)
    ↓
Conv1: 3x3, 64 filters, stride=1
    ↓
Layer1: 3 × BasicBlock (64 channels)
    ↓
Layer2: 4 × BasicBlock (128 channels, stride=2 on first block)
    ↓
Layer3: 6 × BasicBlock (256 channels, stride=2 on first block)
    ↓
Layer4: 3 × BasicBlock (512 channels, stride=2 on first block)
    ↓
AdaptiveAvgPool2d(1x1)
    ↓
Dropout(p=0.1)
    ↓
FC Layer (512 → 100 classes)
```

### BasicBlock Structure

Each BasicBlock consists of:
- Conv 3x3 → BatchNorm → ReLU
- Conv 3x3 → BatchNorm
- Residual connection (with 1x1 conv downsample when needed)
- ReLU activation

## 📐 Model Statistics

| Parameter | Value |
|-----------|-------|
| **Total Parameters** | 21,328,192 (21.33M) |
| **Receptive Field** | 225×225 pixels |
| **Effective Receptive Field** | Covers entire 32×32 input image |
| **Model Size** | ~81.4 MB (FP32) |

### Parameter Breakdown

- **Conv1**: 1,856 parameters
- **Layer1**: 221,952 parameters
- **Layer2**: 1,116,416 parameters
- **Layer3**: 6,822,400 parameters
- **Layer4**: 13,114,368 parameters
- **FC Layer**: 51,200 parameters

## 🎯 Training Configuration

### Hyperparameters

```python
BATCH_SIZE = 128
EPOCHS = 100
NUM_CLASSES = 100
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
DROPOUT = 0.1
```

### Optimizer & Scheduler

- **Optimizer**: SGD with Nesterov momentum
  - Initial LR: 0.001
  - Momentum: 0.9
  - Weight decay: 5e-4 (applied only to conv/fc weights, not biases/BN)
  
- **Learning Rate Scheduler**: OneCycleLR
  - Max LR: 0.02
  - Strategy: Cosine annealing
  - Warm-up: 30% of training (pct_start=0.3)
  - Base LR: 0.001 (max_lr / 10)
  - Final LR: 0.00001 (base_lr / 100)

### Loss Function

- **CrossEntropyLoss** with label smoothing (0.1)

## 🔄 Data Augmentation

### Training Augmentation Pipeline

```python
- RandomCrop(32, padding=4)
- RandomHorizontalFlip(p=0.5)
- RandAugment(num_ops=2, magnitude=9)
- ToTensor()
- Normalize(mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761])
- RandomErasing(p=0.25)
```

### Test Augmentation Pipeline

```python
- ToTensor()
- Normalize(mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761])
```

## 📈 Training Progress

The model showed consistent improvement throughout training:

| Epoch Range | Train Acc | Test Acc | Key Milestone |
|-------------|-----------|----------|---------------|
| 1-10 | 6.85% → 49.09% | 15.18% → 52.52% | Rapid initial learning |
| 20-40 | 62.27% → 74.81% | 61.37% → 68.64% | Steady improvement |
| 60-80 | 83.34% → 91.87% | 71.77% → 76.12% | Fine-tuning phase |
| 90-100 | 95.72% → 97.29% | **78.19% → 78.94%** | Final convergence |

### Best Checkpoints

- **Epoch 98**: 78.94% test accuracy (best model)
- **Epoch 97**: 78.85% test accuracy
- **Epoch 95**: 78.65% test accuracy

## 📁 Repository Structure

```
├── cifar_100_model.ipynb
├── custom_transforms.py   
├── cifar100_resnet34_final.pth         # Final trained model
└── README.md                           # This file
```

## 🤗 HuggingFace Model

The trained model is available on HuggingFace:

**Model Hub**: [pmgarg/CIFAR_100_Model](https://huggingface.co/spaces/pmgarg/CIFAR_100_Model)

### Quick Usage

```python
import torch
from torchvision import transforms

# Load the model
checkpoint = torch.load('cifar100_resnet34_final.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Prepare input
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408],
        std=[0.2675, 0.2565, 0.2761]
    )
])

# Inference
with torch.no_grad():
    output = model(input_tensor)
    prediction = output.argmax(dim=1)
```

## 🎓 CIFAR-100 Classes

The model classifies images into 100 fine-grained categories organized into 20 superclasses including:
- Aquatic mammals, Fish, Flowers, Food containers, Fruit and vegetables
- Household electrical devices, Household furniture, Insects, Large carnivores
- Large man-made outdoor things, Large natural outdoor scenes
- Large omnivores and herbivores, Medium-sized mammals, Non-insect invertebrates
- People, Reptiles, Small mammals, Trees, Vehicles 1, Vehicles 2

## 🔧 Requirements

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
tqdm>=4.65.0
```

## 🚀 Training from Scratch

```python
# Clone the repository
git clone [YOUR_REPO_URL]

# Install dependencies
pip install -r requirements.txt

# Run training
python train.py
# or use the Jupyter notebook
jupyter notebook cifar100_resnet34_training.ipynb
```

## 📊 Hardware Used

- **GPU**: [Specify your GPU, e.g., NVIDIA V100/A100/RTX 4090]
- **Training Time**: 3.71 hours for 100 epochs
- **Speed**: ~3.72 iterations/second

## 🎯 Key Features

- ✅ Custom ResNet34 implementation optimized for CIFAR-100
- ✅ Advanced data augmentation (RandAugment + RandomErasing)
- ✅ OneCycleLR scheduler for efficient training
- ✅ Label smoothing for better generalization
- ✅ Dropout regularization (0.1)
- ✅ Proper weight decay (excluding biases and BN parameters)
- ✅ Achieves 78.94% test accuracy


**Last Updated**: October 2025