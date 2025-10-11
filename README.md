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


## LOGS
Starting training...
Epoch 1/100:   0%|          | 0/391 [00:00<?, ?it/s]
Epoch 1/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=4.26, Acc=6.85, LR=0.00205]

Epoch: 1/100
Train Acc: 6.85% | Test Acc: 15.18% | Test Loss: 3.7598
Saving best model... (accuracy improved from 0.00% to 15.18%)
Epoch 2/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=3.82, Acc=14.6, LR=0.0022] 

Epoch: 2/100
Train Acc: 14.62% | Test Acc: 23.54% | Test Loss: 3.4489
Saving best model... (accuracy improved from 15.18% to 23.54%)
Epoch 3/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=3.49, Acc=21.5, LR=0.00244]

Epoch: 3/100
Train Acc: 21.52% | Test Acc: 28.28% | Test Loss: 3.2218
Saving best model... (accuracy improved from 23.54% to 28.28%)
Epoch 4/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=3.21, Acc=28, LR=0.00278]  

Epoch: 4/100
Train Acc: 27.97% | Test Acc: 36.40% | Test Loss: 2.8688
Saving best model... (accuracy improved from 28.28% to 36.40%)
Epoch 5/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=2.99, Acc=33.6, LR=0.00321]

Epoch: 5/100
Train Acc: 33.55% | Test Acc: 40.13% | Test Loss: 2.7697
Saving best model... (accuracy improved from 36.40% to 40.13%)
Epoch 6/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=2.83, Acc=37.6, LR=0.00372]

Epoch: 6/100
Train Acc: 37.59% | Test Acc: 43.91% | Test Loss: 2.6120
Saving best model... (accuracy improved from 40.13% to 43.91%)
Epoch 7/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=2.69, Acc=41.4, LR=0.00431]

Epoch: 7/100
Train Acc: 41.39% | Test Acc: 45.41% | Test Loss: 2.5540
Saving best model... (accuracy improved from 43.91% to 45.41%)
Epoch 8/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=2.58, Acc=44.4, LR=0.00498]

Epoch: 8/100
Train Acc: 44.45% | Test Acc: 47.77% | Test Loss: 2.4690
Saving best model... (accuracy improved from 45.41% to 47.77%)
Epoch 9/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.5, Acc=47, LR=0.00571]   

Epoch: 9/100
Train Acc: 47.02% | Test Acc: 50.23% | Test Loss: 2.4003
Saving best model... (accuracy improved from 47.77% to 50.23%)
Epoch 10/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.42, Acc=49.1, LR=0.0065] 

Epoch: 10/100
Train Acc: 49.09% | Test Acc: 52.52% | Test Loss: 2.2946
Saving best model... (accuracy improved from 50.23% to 52.52%)
Epoch 11/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.35, Acc=50.9, LR=0.00734]

Epoch: 11/100
Train Acc: 50.86% | Test Acc: 53.13% | Test Loss: 2.2594
Saving best model... (accuracy improved from 52.52% to 53.13%)
Epoch 12/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.31, Acc=52.4, LR=0.00822]

Epoch: 12/100
Train Acc: 52.41% | Test Acc: 54.65% | Test Loss: 2.2408
Saving best model... (accuracy improved from 53.13% to 54.65%)
Epoch 13/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.25, Acc=54.2, LR=0.00913]

Epoch: 13/100
Train Acc: 54.18% | Test Acc: 52.90% | Test Loss: 2.3041
Epoch 14/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=2.2, Acc=55.6, LR=0.0101]  

Epoch: 14/100
Train Acc: 55.57% | Test Acc: 54.22% | Test Loss: 2.2424
Epoch 15/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=2.16, Acc=56.6, LR=0.011] 

Epoch: 15/100
Train Acc: 56.61% | Test Acc: 58.98% | Test Loss: 2.0960
Saving best model... (accuracy improved from 54.65% to 58.98%)
Epoch 16/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=2.12, Acc=57.9, LR=0.0119]

Epoch: 16/100
Train Acc: 57.87% | Test Acc: 56.94% | Test Loss: 2.1742
Epoch 17/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=2.08, Acc=58.9, LR=0.0129]

Epoch: 17/100
Train Acc: 58.90% | Test Acc: 59.91% | Test Loss: 2.0621
Saving best model... (accuracy improved from 58.98% to 59.91%)
Epoch 18/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=2.05, Acc=59.8, LR=0.0138]

Epoch: 18/100
Train Acc: 59.78% | Test Acc: 59.31% | Test Loss: 2.0743
Epoch 19/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=2.01, Acc=61, LR=0.0147]  

Epoch: 19/100
Train Acc: 60.99% | Test Acc: 60.02% | Test Loss: 2.0459
Saving best model... (accuracy improved from 59.91% to 60.02%)
Epoch 20/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.97, Acc=62.3, LR=0.0155]

Epoch: 20/100
Train Acc: 62.27% | Test Acc: 61.37% | Test Loss: 2.0183
Saving best model... (accuracy improved from 60.02% to 61.37%)
Epoch 21/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.95, Acc=62.9, LR=0.0163]

Epoch: 21/100
Train Acc: 62.90% | Test Acc: 63.02% | Test Loss: 1.9535
Saving best model... (accuracy improved from 61.37% to 63.02%)
Epoch 22/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.92, Acc=63.9, LR=0.017] 

Epoch: 22/100
Train Acc: 63.87% | Test Acc: 62.37% | Test Loss: 1.9769
Epoch 23/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.9, Acc=64.4, LR=0.0177] 

Epoch: 23/100
Train Acc: 64.41% | Test Acc: 62.25% | Test Loss: 1.9775
Epoch 24/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.87, Acc=65.3, LR=0.0183]

Epoch: 24/100
Train Acc: 65.35% | Test Acc: 63.86% | Test Loss: 1.9383
Saving best model... (accuracy improved from 63.02% to 63.86%)
Epoch 25/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.85, Acc=66.2, LR=0.0188]

Epoch: 25/100
Train Acc: 66.20% | Test Acc: 62.37% | Test Loss: 2.0111
Epoch 26/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.82, Acc=66.8, LR=0.0192]

Epoch: 26/100
Train Acc: 66.84% | Test Acc: 62.57% | Test Loss: 1.9969
Epoch 27/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.8, Acc=67.6, LR=0.0196] 

Epoch: 27/100
Train Acc: 67.58% | Test Acc: 64.45% | Test Loss: 1.8939
Saving best model... (accuracy improved from 63.86% to 64.45%)
Epoch 28/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.78, Acc=68.4, LR=0.0198]

Epoch: 28/100
Train Acc: 68.38% | Test Acc: 63.99% | Test Loss: 1.9336
Epoch 29/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.75, Acc=69.1, LR=0.02]  

Epoch: 29/100
Train Acc: 69.14% | Test Acc: 65.91% | Test Loss: 1.8636
Saving best model... (accuracy improved from 64.45% to 65.91%)
Epoch 30/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.73, Acc=69.8, LR=0.02]

Epoch: 30/100
Train Acc: 69.83% | Test Acc: 64.33% | Test Loss: 1.9363
Epoch 31/100: 100%|██████████| 391/391 [01:44<00:00,  3.73it/s, Loss=1.71, Acc=70.5, LR=0.02]

Epoch: 31/100
Train Acc: 70.50% | Test Acc: 65.67% | Test Loss: 1.8816
Epoch 32/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.69, Acc=70.9, LR=0.02]

Epoch: 32/100
Train Acc: 70.89% | Test Acc: 65.93% | Test Loss: 1.8866
Saving best model... (accuracy improved from 65.91% to 65.93%)
Epoch 33/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.67, Acc=71.6, LR=0.0199]

Epoch: 33/100
Train Acc: 71.63% | Test Acc: 66.38% | Test Loss: 1.8344
Saving best model... (accuracy improved from 65.93% to 66.38%)
Epoch 34/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.66, Acc=72, LR=0.0198]  

Epoch: 34/100
Train Acc: 71.97% | Test Acc: 67.95% | Test Loss: 1.7913
Saving best model... (accuracy improved from 66.38% to 67.95%)
Epoch 35/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.64, Acc=72.5, LR=0.0197]

Epoch: 35/100
Train Acc: 72.51% | Test Acc: 66.91% | Test Loss: 1.8476
Epoch 36/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.62, Acc=73.1, LR=0.0196]

Epoch: 36/100
Train Acc: 73.08% | Test Acc: 66.20% | Test Loss: 1.8566
Epoch 37/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.61, Acc=73.4, LR=0.0195]

Epoch: 37/100
Train Acc: 73.43% | Test Acc: 67.85% | Test Loss: 1.7961
Epoch 38/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.6, Acc=74.1, LR=0.0194] 

Epoch: 38/100
Train Acc: 74.07% | Test Acc: 68.20% | Test Loss: 1.8121
Saving best model... (accuracy improved from 67.95% to 68.20%)
Epoch 39/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.58, Acc=74.6, LR=0.0192]

Epoch: 39/100
Train Acc: 74.56% | Test Acc: 67.43% | Test Loss: 1.8323
Epoch 40/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.56, Acc=74.8, LR=0.019] 

Epoch: 40/100
Train Acc: 74.81% | Test Acc: 68.64% | Test Loss: 1.7915
Saving best model... (accuracy improved from 68.20% to 68.64%)
Epoch 41/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.55, Acc=75.5, LR=0.0188]

Epoch: 41/100
Train Acc: 75.55% | Test Acc: 66.84% | Test Loss: 1.8590
Epoch 42/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.54, Acc=75.9, LR=0.0186]

Epoch: 42/100
Train Acc: 75.89% | Test Acc: 69.38% | Test Loss: 1.7755
Saving best model... (accuracy improved from 68.64% to 69.38%)
Epoch 43/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.52, Acc=76.3, LR=0.0183]

Epoch: 43/100
Train Acc: 76.34% | Test Acc: 69.59% | Test Loss: 1.7399
Saving best model... (accuracy improved from 69.38% to 69.59%)
Epoch 44/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.5, Acc=77, LR=0.0181]   

Epoch: 44/100
Train Acc: 77.01% | Test Acc: 67.11% | Test Loss: 1.8433
Epoch 45/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.5, Acc=76.9, LR=0.0178] 

Epoch: 45/100
Train Acc: 76.90% | Test Acc: 69.23% | Test Loss: 1.7570
Epoch 46/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.48, Acc=77.8, LR=0.0175]

Epoch: 46/100
Train Acc: 77.84% | Test Acc: 69.24% | Test Loss: 1.7838
Epoch 47/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.48, Acc=77.6, LR=0.0172]

Epoch: 47/100
Train Acc: 77.61% | Test Acc: 70.03% | Test Loss: 1.7554
Saving best model... (accuracy improved from 69.59% to 70.03%)
Epoch 48/100: 100%|██████████| 391/391 [01:44<00:00,  3.73it/s, Loss=1.46, Acc=78.4, LR=0.0169]

Epoch: 48/100
Train Acc: 78.39% | Test Acc: 68.97% | Test Loss: 1.7999
Epoch 49/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.45, Acc=79, LR=0.0166]  

Epoch: 49/100
Train Acc: 79.01% | Test Acc: 69.54% | Test Loss: 1.7580
Epoch 50/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.44, Acc=79.2, LR=0.0162]

Epoch: 50/100
Train Acc: 79.23% | Test Acc: 70.22% | Test Loss: 1.7516
Saving best model... (accuracy improved from 70.03% to 70.22%)
Epoch 51/100: 100%|██████████| 391/391 [01:46<00:00,  3.68it/s, Loss=1.42, Acc=79.9, LR=0.0159]

Epoch: 51/100
Train Acc: 79.86% | Test Acc: 70.22% | Test Loss: 1.7351
Epoch 52/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.41, Acc=80.3, LR=0.0155]

Epoch: 52/100
Train Acc: 80.25% | Test Acc: 68.32% | Test Loss: 1.8060
Epoch 53/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.4, Acc=80.3, LR=0.0151] 

Epoch: 53/100
Train Acc: 80.31% | Test Acc: 70.16% | Test Loss: 1.7594
Epoch 54/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.39, Acc=80.9, LR=0.0147]

Epoch: 54/100
Train Acc: 80.86% | Test Acc: 70.47% | Test Loss: 1.7284
Saving best model... (accuracy improved from 70.22% to 70.47%)
Epoch 55/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.38, Acc=81, LR=0.0143]  

Epoch: 55/100
Train Acc: 81.03% | Test Acc: 70.29% | Test Loss: 1.7493
Epoch 56/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.37, Acc=81.5, LR=0.0139]

Epoch: 56/100
Train Acc: 81.48% | Test Acc: 71.17% | Test Loss: 1.7172
Saving best model... (accuracy improved from 70.47% to 71.17%)
Epoch 57/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.36, Acc=82, LR=0.0135]  

Epoch: 57/100
Train Acc: 81.97% | Test Acc: 71.51% | Test Loss: 1.6912
Saving best model... (accuracy improved from 71.17% to 71.51%)
Epoch 58/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.34, Acc=82.3, LR=0.0131]

Epoch: 58/100
Train Acc: 82.27% | Test Acc: 68.55% | Test Loss: 1.8007
Epoch 59/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.33, Acc=82.9, LR=0.0127]

Epoch: 59/100
Train Acc: 82.87% | Test Acc: 71.56% | Test Loss: 1.7000
Saving best model... (accuracy improved from 71.51% to 71.56%)
Epoch 60/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.32, Acc=83.3, LR=0.0122]

Epoch: 60/100
Train Acc: 83.34% | Test Acc: 71.77% | Test Loss: 1.7228
Saving best model... (accuracy improved from 71.56% to 71.77%)
Epoch 61/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.31, Acc=83.6, LR=0.0118]

Epoch: 61/100
Train Acc: 83.62% | Test Acc: 71.48% | Test Loss: 1.7067
Epoch 62/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.3, Acc=83.7, LR=0.0113] 

Epoch: 62/100
Train Acc: 83.71% | Test Acc: 72.03% | Test Loss: 1.6906
Saving best model... (accuracy improved from 71.77% to 72.03%)
Epoch 63/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.29, Acc=84.1, LR=0.0109]

Epoch: 63/100
Train Acc: 84.10% | Test Acc: 72.22% | Test Loss: 1.6936
Saving best model... (accuracy improved from 72.03% to 72.22%)
Epoch 64/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.28, Acc=84.6, LR=0.0105]

Epoch: 64/100
Train Acc: 84.62% | Test Acc: 72.13% | Test Loss: 1.6970
Epoch 65/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.26, Acc=85.1, LR=0.01]  

Epoch: 65/100
Train Acc: 85.10% | Test Acc: 72.01% | Test Loss: 1.6808
Epoch 66/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.26, Acc=85.4, LR=0.00956]

Epoch: 66/100
Train Acc: 85.43% | Test Acc: 73.32% | Test Loss: 1.6526
Saving best model... (accuracy improved from 72.22% to 73.32%)
Epoch 67/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.24, Acc=85.9, LR=0.00911]

Epoch: 67/100
Train Acc: 85.88% | Test Acc: 72.77% | Test Loss: 1.6739
Epoch 68/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.22, Acc=86.6, LR=0.00867]

Epoch: 68/100
Train Acc: 86.61% | Test Acc: 73.55% | Test Loss: 1.6412
Saving best model... (accuracy improved from 73.32% to 73.55%)
Epoch 69/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.22, Acc=86.8, LR=0.00823]

Epoch: 69/100
Train Acc: 86.81% | Test Acc: 73.37% | Test Loss: 1.6583
Epoch 70/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.2, Acc=87.2, LR=0.00779] 

Epoch: 70/100
Train Acc: 87.20% | Test Acc: 73.51% | Test Loss: 1.6424
Epoch 71/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.2, Acc=87.4, LR=0.00735] 

Epoch: 71/100
Train Acc: 87.38% | Test Acc: 74.12% | Test Loss: 1.6331
Saving best model... (accuracy improved from 73.55% to 74.12%)
Epoch 72/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.18, Acc=88, LR=0.00692]  

Epoch: 72/100
Train Acc: 88.03% | Test Acc: 73.68% | Test Loss: 1.6488
Epoch 73/100: 100%|██████████| 391/391 [01:44<00:00,  3.73it/s, Loss=1.16, Acc=89, LR=0.0065]   

Epoch: 73/100
Train Acc: 88.98% | Test Acc: 74.16% | Test Loss: 1.6231
Saving best model... (accuracy improved from 74.12% to 74.16%)
Epoch 74/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.15, Acc=89.2, LR=0.00608]

Epoch: 74/100
Train Acc: 89.24% | Test Acc: 73.78% | Test Loss: 1.6449
Epoch 75/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.14, Acc=89.5, LR=0.00567]

Epoch: 75/100
Train Acc: 89.48% | Test Acc: 73.89% | Test Loss: 1.6299
Epoch 76/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=1.13, Acc=89.9, LR=0.00528]

Epoch: 76/100
Train Acc: 89.88% | Test Acc: 74.26% | Test Loss: 1.6315
Saving best model... (accuracy improved from 74.16% to 74.26%)
Epoch 77/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.12, Acc=90.3, LR=0.00489]

Epoch: 77/100
Train Acc: 90.29% | Test Acc: 74.73% | Test Loss: 1.6111
Saving best model... (accuracy improved from 74.26% to 74.73%)
Epoch 78/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=1.09, Acc=91.2, LR=0.00451]

Epoch: 78/100
Train Acc: 91.17% | Test Acc: 75.40% | Test Loss: 1.5936
Saving best model... (accuracy improved from 74.73% to 75.40%)
Epoch 79/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.08, Acc=91.5, LR=0.00414]

Epoch: 79/100
Train Acc: 91.48% | Test Acc: 75.15% | Test Loss: 1.6023
Epoch 80/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.07, Acc=91.9, LR=0.00378]

Epoch: 80/100
Train Acc: 91.87% | Test Acc: 76.12% | Test Loss: 1.5802
Saving best model... (accuracy improved from 75.40% to 76.12%)
Epoch 81/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.06, Acc=92.4, LR=0.00344]

Epoch: 81/100
Train Acc: 92.42% | Test Acc: 75.59% | Test Loss: 1.5775
Epoch 82/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.05, Acc=92.8, LR=0.00311]

Epoch: 82/100
Train Acc: 92.81% | Test Acc: 75.83% | Test Loss: 1.5698
Epoch 83/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.03, Acc=93.4, LR=0.00279]

Epoch: 83/100
Train Acc: 93.45% | Test Acc: 76.60% | Test Loss: 1.5668
Saving best model... (accuracy improved from 76.12% to 76.60%)
Epoch 84/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=1.02, Acc=93.5, LR=0.00249]

Epoch: 84/100
Train Acc: 93.54% | Test Acc: 76.77% | Test Loss: 1.5468
Saving best model... (accuracy improved from 76.60% to 76.77%)
Epoch 85/100: 100%|██████████| 391/391 [01:44<00:00,  3.73it/s, Loss=1, Acc=94.1, LR=0.0022]    

Epoch: 85/100
Train Acc: 94.08% | Test Acc: 76.50% | Test Loss: 1.5555
Epoch 86/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=0.992, Acc=94.5, LR=0.00193]

Epoch: 86/100
Train Acc: 94.51% | Test Acc: 76.99% | Test Loss: 1.5354
Saving best model... (accuracy improved from 76.77% to 76.99%)
Epoch 87/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.978, Acc=94.9, LR=0.00167]

Epoch: 87/100
Train Acc: 94.94% | Test Acc: 77.36% | Test Loss: 1.5321
Saving best model... (accuracy improved from 76.99% to 77.36%)
Epoch 88/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.967, Acc=95.3, LR=0.00143]

Epoch: 88/100
Train Acc: 95.30% | Test Acc: 77.57% | Test Loss: 1.5259
Saving best model... (accuracy improved from 77.36% to 77.57%)
Epoch 89/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.956, Acc=95.7, LR=0.00121]

Epoch: 89/100
Train Acc: 95.69% | Test Acc: 77.92% | Test Loss: 1.5142
Saving best model... (accuracy improved from 77.57% to 77.92%)
Epoch 90/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.955, Acc=95.7, LR=0.00101]

Epoch: 90/100
Train Acc: 95.72% | Test Acc: 78.19% | Test Loss: 1.5166
Saving best model... (accuracy improved from 77.92% to 78.19%)
Epoch 91/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.941, Acc=96.2, LR=0.000823]

Epoch: 91/100
Train Acc: 96.23% | Test Acc: 77.91% | Test Loss: 1.5102
Epoch 92/100: 100%|██████████| 391/391 [01:45<00:00,  3.72it/s, Loss=0.931, Acc=96.5, LR=0.000657]

Epoch: 92/100
Train Acc: 96.52% | Test Acc: 78.10% | Test Loss: 1.5045
Epoch 93/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.927, Acc=96.6, LR=0.000509]

Epoch: 93/100
Train Acc: 96.65% | Test Acc: 78.46% | Test Loss: 1.4983
Saving best model... (accuracy improved from 78.19% to 78.46%)
Epoch 94/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.922, Acc=96.7, LR=0.00038] 

Epoch: 94/100
Train Acc: 96.74% | Test Acc: 78.37% | Test Loss: 1.4917
Epoch 95/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.918, Acc=96.9, LR=0.00027] 

Epoch: 95/100
Train Acc: 96.90% | Test Acc: 78.65% | Test Loss: 1.4906
Saving best model... (accuracy improved from 78.46% to 78.65%)
Epoch 96/100: 100%|██████████| 391/391 [01:45<00:00,  3.71it/s, Loss=0.918, Acc=96.9, LR=0.00018] 

Epoch: 96/100
Train Acc: 96.90% | Test Acc: 78.64% | Test Loss: 1.4896
Epoch 97/100: 100%|██████████| 391/391 [01:44<00:00,  3.73it/s, Loss=0.915, Acc=97, LR=0.00011]   

Epoch: 97/100
Train Acc: 96.96% | Test Acc: 78.85% | Test Loss: 1.4893
Saving best model... (accuracy improved from 78.65% to 78.85%)
Epoch 98/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=0.913, Acc=97.1, LR=6.01e-5]

Epoch: 98/100
Train Acc: 97.09% | Test Acc: 78.94% | Test Loss: 1.4885
Saving best model... (accuracy improved from 78.85% to 78.94%)
Epoch 99/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=0.91, Acc=97.1, LR=3e-5]    

Epoch: 99/100
Train Acc: 97.09% | Test Acc: 78.77% | Test Loss: 1.4867
Epoch 100/100: 100%|██████████| 391/391 [01:44<00:00,  3.74it/s, Loss=0.908, Acc=97.3, LR=2e-5]   

Epoch: 100/100
Train Acc: 97.29% | Test Acc: 78.86% | Test Loss: 1.4881

Training completed in 3.71 hours
Best test accuracy: 78.94%


**Last Updated**: October 2025