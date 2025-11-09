### Loads datasets for train.py
from torch.utils.data import DataLoader
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data import WeightedRandomSampler
import torch
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from collections import Counter

# Training transforms (with augmentation)
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.2
                                    ),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
    transforms.RandomRotation(degrees=(0, 15)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Validation and Test transforms (NO augmentation)
val_test_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# Load datasets from resized/padded images
train_dataset = datasets.ImageFolder(root="train_resize", transform=train_transforms)
val_dataset = datasets.ImageFolder(root="val_resize", transform=val_test_transforms)
test_dataset = datasets.ImageFolder(root="test_resize", transform=val_test_transforms)

print(f"Classes: {train_dataset.classes}")
print(f"Train size: {len(train_dataset)}")
print(f"Validation size: {len(val_dataset)}")
print(f"Test size: {len(test_dataset)}")

# Calculate class distribution
train_targets = [s[1] for s in train_dataset.samples]
class_counts = Counter(train_targets)
print(f"\nTrain class distribution: {class_counts}")

val_targets = [s[1] for s in val_dataset.samples]
val_class_counts = Counter(val_targets)
print(f"Val class distribution: {val_class_counts}")

test_targets = [s[1] for s in test_dataset.samples]
test_class_counts = Counter(test_targets)
print(f"Test class distribution: {test_class_counts}")

# Compute class weights for handling imbalance
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_targets),
    y=train_targets
)
print(f"\nClass weights: {class_weights}")

# Create sample weights for WeightedRandomSampler
sample_weights = torch.tensor([class_weights[t] for t in train_targets])

# WeightedRandomSampler to balance classes during training
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

def analyze_epoch_distribution(dataloader, dataset_name="Dataset"):
    """See class distribution across entire epoch"""
    all_labels = []
    for images, labels in dataloader:
        all_labels.extend(labels.tolist())
    
    label_counts = Counter(all_labels)
    print(f"\n{dataset_name} - Full Epoch Analysis:")
    print(f"Total samples: {len(all_labels)}")
    print(f"Class distribution: {dict(label_counts)}")
    
    for class_idx in sorted(label_counts.keys()):
        count = label_counts[class_idx]
        percentage = count / len(all_labels) * 100
        print(f"Class {class_idx}: {count} ({percentage:.1f}%)")
    
    return label_counts

# Data loaders
def train_loader(batch_size):
    """Training data loader with WeightedRandomSampler for class balancing"""
    return DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        sampler=sampler,  # Use sampler instead of shuffle=True
        pin_memory=True   # Optional: faster data transfer to GPU
    )

def val_loader(batch_size):
    """Validation data loader - NO shuffle, NO sampling"""
    return DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,     # Don't shuffle validation data
        pin_memory=True
    )

def test_loader(batch_size):
    """Test data loader - NO shuffle, NO sampling"""
    return DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,     # Don't shuffle test data for reproducible results
        pin_memory=True
    )

# Print sampler info
print(f'\nUsing WeightedRandomSampler: {sampler}')

# Analyze distributions (optional - comment out if too slow)
print("\n" + "="*60)
print("Analyzing Data Distributions:")
print("="*60)

# Check first few batches to verify sampler is working
print("\nChecking first 3 training batches:")
temp_train_loader = train_loader(32)
for i, (images, labels) in enumerate(temp_train_loader):
    if i < 3:
        batch_dist = Counter(labels.tolist())
        print(f"Batch {i}: {dict(batch_dist)}")
    else:
        break

