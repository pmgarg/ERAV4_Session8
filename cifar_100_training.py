import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import os
import time
import random
import platform
from tqdm import tqdm
from torchvision.transforms import RandAugment
from torchvision.models import resnet50, ResNet50_Weights
from torch.optim.lr_scheduler import OneCycleLR

# Check for device
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Using CPU")

# ============== CONFIGURATION ==============
class Config:
    # Data
    DATA_PATH = './data'
    BATCH_SIZE = 128
    NUM_CLASSES = 100
    
    # CIFAR-100 statistics
    MEAN = (0.5071, 0.4867, 0.4408)
    STD = (0.2675, 0.2565, 0.2761)
    
    # Training
    EPOCHS = 100
    LEARNING_RATE = 0.01
    MOMENTUM = 0.9
    WEIGHT_DECAY = 5e-4
    
    # Learning rate schedule
    LR_SCHEDULE = [60, 120, 160]  # Epochs to reduce LR
    LR_DECAY = 0.2  # Multiply LR by this factor
    
    # Augmentation
    CUTOUT_HOLES = 1
    CUTOUT_LENGTH = 16
    MIXUP_ALPHA = 1.0
    MIXUP_PROB = 0.5
    
    # Regularization
    DROPOUT_RATE = 0.3
    LABEL_SMOOTHING = 0.1

config = Config()

# ============== CUSTOM AUGMENTATION CLASSES ==============
class Cutout:
    """Randomly mask out square regions of input during training."""
    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img (Tensor): Tensor image of size (C, H, W).
        Returns:
            Tensor: Image with n_holes of dimension length x length cut out of it.
        """
        h = img.size(1)
        w = img.size(2)

        mask = np.ones((h, w), np.float32)

        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img

class RandomErasing:
    """Random Erasing Data Augmentation"""
    def __init__(self, probability=0.5, sl=0.02, sh=0.4, r1=0.3):
        self.probability = probability
        self.sl = sl
        self.sh = sh
        self.r1 = r1

    def __call__(self, img):
        if random.uniform(0, 1) > self.probability:
            return img

        area = img.size(1) * img.size(2)
        
        for _ in range(100):
            target_area = random.uniform(self.sl, self.sh) * area
            aspect_ratio = random.uniform(self.r1, 1/self.r1)

            h = int(round(np.sqrt(target_area * aspect_ratio)))
            w = int(round(np.sqrt(target_area / aspect_ratio)))

            if w < img.size(2) and h < img.size(1):
                x1 = random.randint(0, img.size(1) - h)
                y1 = random.randint(0, img.size(2) - w)
                img[:, x1:x1+h, y1:y1+w] = torch.randn_like(img[:, x1:x1+h, y1:y1+w])
                return img

        return img

# ============== DATA AUGMENTATION SETUP ==============
def get_transforms(config):
    """Get training and validation transforms with advanced augmentation"""
    aug = RandAugment(num_ops=2, magnitude=9)

    IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMNET_MEAN, IMNET_STD),
    ])

    
    return train_transform, val_transform

# ============== MIXUP AUGMENTATION ==============
def mixup_data(x, y, alpha=1.0):
    """Apply mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Calculate loss for mixup"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ============== IMPROVED RESNET ARCHITECTURE ==============
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.0):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else None
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.dropout is not None:
            out = self.dropout(out)
            
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, dropout_rate=0.0):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else None
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        if self.dropout is not None:
            out = self.dropout(out)
            
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100, dropout_rate=0.0):
        super(ResNet, self).__init__()
        self.in_channels = 64
        self.dropout_rate = dropout_rate
        
        # Initial convolution
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual layers
        self.layer1 = self._make_layer(block, 32, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 64, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 128, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 256, num_blocks[3], stride=2)
        
        # Final layers
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None
        self.fc = nn.Linear(256 * block.expansion, num_classes)
        
        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, self.dropout_rate))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        
        if self.dropout is not None:
            out = self.dropout(out)
            
        out = self.fc(out)
        return out

def ResNet50():
    """ResNet50 for better accuracy"""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=config.NUM_CLASSES, 
                  dropout_rate=config.DROPOUT_RATE)

def ResNet34():
    """ResNet34 with dropout"""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=config.NUM_CLASSES, 
                  dropout_rate=config.DROPOUT_RATE)

# ============== LABEL SMOOTHING ==============
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = torch.log_softmax(pred, dim=-1)
        loss = -log_preds.sum(dim=-1)
        nll = torch.nn.functional.nll_loss(log_preds, target, reduction='none')
        smooth_loss = loss / n_classes
        eps_i = self.smoothing / n_classes
        loss = (1 - self.smoothing) * nll + eps_i * smooth_loss.sum(dim=-1)
        return loss.mean()

# ============== DATA LOADERS ==============
def get_data_loaders(config):
    """Create data loaders with proper settings for different devices"""
    
    # Detect environment
    is_mac = platform.system() == 'Darwin'
    has_mps = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
    
    # Set num_workers and pin_memory based on device
    if is_mac or has_mps:
        num_workers = 0  # MPS doesn't work well with multiprocessing
        pin_memory = False
        print(f"Mac/MPS detected: num_workers={num_workers}, pin_memory={pin_memory}")
    else:
        num_workers = 4
        pin_memory = torch.cuda.is_available()
    
    train_transform, val_transform = get_transforms(config)
    
    # Load CIFAR-100 dataset
    train_dataset = torchvision.datasets.CIFAR100(
        root=config.DATA_PATH,
        train=True,
        transform=train_transform,
        download=True
    )
    
    val_dataset = torchvision.datasets.CIFAR100(
        root=config.DATA_PATH,
        train=False,
        transform=val_transform,
        download=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # For batch norm stability
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, train_dataset.classes

# ============== TRAINING FUNCTIONS ==============
def train_epoch(model, train_loader, criterion, optimizer, epoch, config, scheduler, use_mixup=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.EPOCHS}')
    for batch_idx, (inputs, targets) in enumerate(progress_bar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Apply mixup
        if use_mixup and random.random() < config.MIXUP_PROB:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, config.MIXUP_ALPHA)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            
            # Calculate accuracy for mixup (approximate)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += (lam * predicted.eq(targets_a).sum().item() + 
                       (1 - lam) * predicted.eq(targets_b).sum().item())
        else:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        running_loss += loss.item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': running_loss/(batch_idx+1),
            'Acc': 100.*correct/total,
            'LR': optimizer.param_groups[0]['lr']
        })
    
    return 100.*correct/total, running_loss/len(train_loader)

def validate(model, val_loader, criterion):
    model.eval()
    correct = 0
    total = 0
    val_loss = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    acc = 100.*correct/total
    avg_loss = val_loss/len(val_loader)
    return acc, avg_loss

# ============== MAIN TRAINING ==============
def main():
    print("="*50)
    print("CIFAR-100 ResNet Training with Advanced Augmentation")
    print("="*50)
    
    # Create data loaders
    train_loader, val_loader, classes = get_data_loaders(config)
    print(f"Dataset loaded: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")
    
    # Create model
    print("\nInitializing ResNet50...")
    # model = ResNet50().to(device)
    #model = resnet50()
    
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 100)
    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    if config.LABEL_SMOOTHING > 0:
        criterion = LabelSmoothingCrossEntropy(smoothing=config.LABEL_SMOOTHING)
        print(f"Using label smoothing with epsilon={config.LABEL_SMOOTHING}")
    else:
        criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY,
        nesterov=True
    )
    
    # Learning rate scheduler
    # scheduler = optim.lr_scheduler.MultiStepLR(
    #     optimizer, 
    #     milestones=config.LR_SCHEDULE, 
    #     gamma=config.LR_DECAY
    # )
    total_steps = Config.EPOCHS * len(train_loader)
    scheduler = OneCycleLR(
            optimizer,
            max_lr=0.1,
            total_steps=total_steps,
            pct_start=0.3,
            anneal_strategy='cos'
        )
    
    # Create checkpoint directory
    os.makedirs('checkpoints', exist_ok=True)
    
    # Training loop
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)
    
    best_acc = 0
    start_time = time.time()
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(config.EPOCHS):
        # Train
        train_acc, train_loss = train_epoch(
            model, train_loader, criterion, optimizer, epoch, config, scheduler, use_mixup=True
        )
        
        # Validate
        val_acc, val_loss = validate(model, val_loader, criterion)
        
        # Step scheduler
        #scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch results
        print(f'\n{"="*50}')
        print(f'Epoch: {epoch+1}/{config.EPOCHS}')
        print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
        print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
        print(f'{"="*50}')
        
        # Save best model
        if val_acc > best_acc:
            print(f'💾 Saving best model (accuracy improved: {best_acc:.2f}% → {val_acc:.2f}%)')
            best_acc = val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'classes': classes,
                'config': config.__dict__,
                'history': history
            }
            torch.save(checkpoint, 'checkpoints/best_model.pth')
        
        # Save latest checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'classes': classes,
            'config': config.__dict__,
            'history': history
        }
        torch.save(checkpoint, 'checkpoints/latest_model.pth')
        
        # # Early stopping if target reached
        # if val_acc >= 80:
        #     print(f"\n🎯 Target accuracy of 80% reached! Best accuracy: {best_acc:.2f}%")
        #     break
    
    # Training complete
    end_time = time.time()
    training_time = (end_time - start_time) / 3600
    print(f"\n{'='*50}")
    print(f"Training completed in {training_time:.2f} hours")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"{'='*50}")
    
    # Save final model for deployment
    print("\nSaving final model for HuggingFace deployment...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': classes,
        'normalization_mean': config.MEAN,
        'normalization_std': config.STD,
        'model_architecture': 'ResNet50',
        'best_accuracy': best_acc
    }, 'cifar100_resnet50_final.pth')
    print("✅ Model saved as 'cifar100_resnet50_final.pth'")

if __name__ == "__main__":
    main()