### Runs forward pass on model and stores all info to pass to utils.py

import torch
import argparse
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import time
from tqdm.auto import tqdm
from mlp_model import MLPModel
from relu_cnn_model import RELUCNNModel
from v2_leaky_relu_cnn_model import V2LeakyRELUCNNModel
from tanh_cnn_model import TANHCNNModel
from leaky_relu_cnn_model import LeakyRELUCNNModel
from dropout_relu_cnn_model import DropoutRELUCNNModel
from datasets import train_loader, val_loader, test_loader, train_dataset, val_dataset, analyze_epoch_distribution
from utils import save_model, save_plots
from collections import Counter
import math
from sklearn.metrics import classification_report
import pandas as pd
import matplotlib.pyplot as plt


#Pre trained CNN
from torchvision.models import mobilenet_v3_small, MobileNetV3

# Visualize images after transformations with label 
def visualize_samples(dataset, num_samples=5):
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
    
    for i in range(num_samples):
        image, label = dataset[i]
        
        # Convert tensor back to displayable image
        # Denormalize: img = img * std + mean
        img = image.permute(1, 2, 0)  # CHW -> HWC
        img = img * 0.5 + 0.5  # Reverse normalization
        
        axes[i].imshow(img)
        axes[i].set_title(f"Label: {dataset.classes[label]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

# Training function
def train(device, model, trainloader, optimizer, criterion):
    model.train()
    print('Training')
    train_running_loss = 0.0
    train_running_correct = 0
    counter = 0
    
    # Track labels for debugging
    all_epoch_labels = []
    
    for i, data in tqdm(enumerate(trainloader), total=len(trainloader)):
        counter += 1
        image, labels = data
        y_train = []
        predictions = []
        y_train = y_train + labels.tolist()
        # Collect labels for distribution check
        all_epoch_labels.extend(labels.tolist())
        print(f'training y_train: {y_train}')
        
        image = image.to(device)
        labels = labels.to(device)
        
        # Reset gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(image)
        preds = outputs.data.max(1, keepdim=True)[1]
        flatten_preds = torch.flatten(preds)
        predictions = predictions + flatten_preds.tolist()
        print(f'training predictions: {predictions}')
        
        # Calculate loss
        loss = criterion(outputs, labels)
        train_running_loss += loss.item()
        
        # Calculate accuracy
        _, preds = torch.max(outputs.data, 1)
        train_running_correct += (preds == labels).sum().item()
        
        # Backpropagation
        loss.backward()
        
        # Update optimizer parameters
        optimizer.step()
    
    # Print epoch label distribution
    epoch_dist = Counter(all_epoch_labels)
    print(f"Training epoch label distribution: {dict(epoch_dist)}")
    
    # Loss and accuracy for the complete epoch
    epoch_loss = train_running_loss / counter
    epoch_acc = 100. * (train_running_correct / len(trainloader.dataset))
    return epoch_loss, epoch_acc

# Validation/Test function
def validate(device, model, dataloader, criterion, phase="Validation"):
    model.eval()
    print(f'{phase}')
    running_loss = 0.0
    running_correct = 0
    counter = 0
    y_true = []
    predictions = []
    
    with torch.no_grad():
        for i, data in tqdm(enumerate(dataloader), total=len(dataloader)):
            counter += 1
            
            image, labels = data
            y_true = y_true + labels.tolist()
            image = image.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(image)
            
            # Get predictions
            preds = outputs.data.max(1, keepdim=True)[1]
            flatten_preds = torch.flatten(preds)
            predictions = predictions + flatten_preds.tolist()
            
            # Calculate loss
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            # Calculate accuracy
            _, preds = torch.max(outputs.data, 1)
            running_correct += (preds == labels).sum().item()
    
    # Loss and accuracy for the complete epoch
    epoch_loss = running_loss / counter
    epoch_acc = 100. * (running_correct / len(dataloader.dataset))
    return y_true, predictions, epoch_loss, epoch_acc

def run(device, epochs, criterion, model, optimizer, batch_size, lr, independent_variable=None, scheduler=None):
    train_loss, val_loss, test_loss = [], [], []
    train_acc, val_acc, test_acc = [], [], []
    val_precision = []
    val_recall = []
    val_f1 = []
    
    best_val_acc = 0.0
    best_epoch = 0
    
    # Start the training
    for epoch in range(epochs):
        print(f"\n{'='*60}")
        print(f"[INFO]: Epoch {epoch+1} of {epochs}")
        print(f"{'='*60}")
        
        # Training phase
        train_epoch_loss, train_epoch_acc = train(
            device, model, train_loader(batch_size), optimizer, criterion
        )
        
        # Validation phase
        y_val, y_pred, val_epoch_loss, val_epoch_acc = validate(
            device, model, val_loader(batch_size), criterion, phase="Validation"
        )
        
        # Generate classification report for validation
        report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
        
        # Store metrics for each class
        for index in range(len(train_dataset.classes)):
            if index > len(val_precision) - 1:
                val_precision.append([report[str(index)]['precision']])
                val_recall.append([report[str(index)]['recall']])
                val_f1.append([report[str(index)]['f1-score']])
            else:
                val_precision[index].append(report[str(index)]['precision'])
                val_recall[index].append(report[str(index)]['recall'])
                val_f1[index].append(report[str(index)]['f1-score'])
        
        # Store loss and accuracy
        train_loss.append(train_epoch_loss)
        train_acc.append(train_epoch_acc)
        val_loss.append(val_epoch_loss)
        val_acc.append(val_epoch_acc)
        if scheduler:
            scheduler.step()
        # Print metrics
        print(f"\nTraining   - Loss: {train_epoch_loss:.4f}, Acc: {train_epoch_acc:.2f}%")
        print(f"Validation - Loss: {val_epoch_loss:.4f}, Acc: {val_epoch_acc:.2f}%")
        
        # Save best model based on validation accuracy
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            best_epoch = epoch + 1
            save_model(epochs, model, optimizer, criterion)
            print(f"✓ New best validation accuracy: {best_val_acc:.2f}% (saved model)")
        
        print('-' * 60)
        time.sleep(1)
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"{'='*60}")
    
    # Final test evaluation (only once at the very end)
    print(f"\n[INFO]: Running final test evaluation on best model...")
    y_test, y_test_pred, final_test_loss, final_test_acc = validate(
        device, model, test_loader(batch_size), criterion, phase="Final Test"
    )
    
    print(f"\n{'='*60}")
    print(f"FINAL TEST RESULTS:")
    print(f"{'='*60}")
    print(f"Test Loss: {final_test_loss:.4f}")
    print(f"Test Accuracy: {final_test_acc:.2f}%")
    
    # Detailed test classification report
    test_report = classification_report(y_test, y_test_pred, 
                                       target_names=train_dataset.classes,
                                       zero_division=0)
    print(f"\nDetailed Classification Report:\n{test_report}")
    
    
    
    # Save plots (validation metrics, not test)
    save_plots(False, train_acc, val_acc, train_loss, val_loss, val_precision, val_recall, val_f1, train_dataset.classes, epochs, optimizer, lr, batch_size, model,independent_variable, scheduler)
    
    return final_test_acc

def main():
    # Construct the argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--epochs', type=int, default=20,
                       help='number of epochs to train our network for')
    parser.add_argument('-b', '--batch_size', type=int, default=32,
                       help='batch size for training')
    parser.add_argument('-lr', '--learning_rate', type=float, default=1e-3,
                       help='learning rate')
    args = vars(parser.parse_args())

    # Learning parameters 
    lr = args['learning_rate']
    epochs = args['epochs']
    batch_size = args['batch_size']
    
    device = ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Computation device: {device}\n")
    
    # # Visualize samples
    # print("Visualizing training samples...")
    # visualize_samples(train_dataset, num_samples=5)
    
    # # Print model info
    # total_params = sum(p.numel() for p in model.parameters())
    # print(f"\n{total_params:,} total parameters.")
    # total_trainable_params = sum(
    #     p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"{total_trainable_params:,} training parameters.")
    
    # Print dataset info
    print(f"\nDataset Information:")
    print(f"Classes: {train_dataset.classes}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Check first few batches
    print("\n" + "="*60)
    print("Checking first 3 training batches:")
    print("="*60)

    
    print(f"Learning rate: {lr}")
    print(f"Batch size: {batch_size}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n{'='*60}")
    print("Starting Training...")
    print(f"{'='*60}\n")

    # #Feaute extraction model
    # feature_extraction_model= mobilenet_v3_small(weights='DEFAULT')
    # feature_extraction_model.classifier[-1] = torch.nn.Linear(feature_extraction_model.classifier[-1].in_features, 2)
    # #Freeze layers
    # for param in feature_extraction_model.parameters():
    #     param.requires_grad = False
    # for param in feature_extraction_model.classifier[-1].parameters():
    #     param.requires_grad = True

    # feature_extraction_optimizer = optim.Adam(feature_extraction_model.parameters(), lr=lr)
    # run(device, epochs, criterion, feature_extraction_model, feature_extraction_optimizer, 32, 1e-3, 'feature extraction model', scheduler) 

    #Fine tuning model
    # fine_tuning_model = mobilenet_v3_small(weights='DEFAULT')
    # fine_tuning_model.classifier[-1] = torch.nn.Linear(fine_tuning_model.classifier[-1].in_features, 2)
    # fine_tuning_optimizer = optim.Adam(fine_tuning_model.parameters(), lr=lr)
    # scheduler = lr_scheduler.LinearLR(fine_tuning_optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    # run(device, epochs, criterion, fine_tuning_model, fine_tuning_optimizer, batch_size, lr, 'fine tuning model', scheduler) 

    # testing different models 
    # models_classes = [MLPModel, RELUCNNModel, TANHCNNModel, LeakyRELUCNNModel, DropoutRELUCNNModel]
    # for model_class in models_classes:
    #     model = model_class().to(device)  # Fresh model
    #     optimizer = optim.Adam(model.parameters(), lr=lr)  # Fresh optimizer
    #     scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)  # Fresh scheduler
    #     print(f'Model: {model.__class__.__name__}')
    #     run(device, epochs, criterion, model, optimizer, batch_size, lr, 'model', scheduler)

    # Compare scheduler vs no scheduler
    # model = LeakyRELUCNNModel().to(device)
    # optimizer = optim.RMSprop(model.parameters(), lr=1e-3)
    # run(device, epochs, criterion, model, optimizer, 32, 1e-3, 'scheduler', None)

   # Test different optimizers
    # for opt_class in [optim.Adam, optim.SGD, optim.RMSprop]:
    #     model = LeakyRELUCNNModel().to(device)  # Fresh model each time
    #     if opt_class == optim.SGD:
    #         optimizer = opt_class(model.parameters(), lr=lr, momentum=0.9)
    #     else:
    #         optimizer = opt_class(model.parameters(), lr=lr)
    #     scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    #     run(device, epochs, criterion, model, optimizer, batch_size, lr, 'optimizer', scheduler)

    #Test different batch sizes
    # for bs in [8, 16, 32, 64]:
    #     model = LeakyRELUCNNModel().to(device)  # Fresh model
    #     optimizer = optim.RMSprop(model.parameters(), lr=lr)  # Fresh optimizer
    #     scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    #     run(device, epochs, criterion, model, optimizer, bs, lr, 'bs', scheduler)

    # Find best learning rate
    # for lr_item in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
    #     model = RELUCNNModel().to(device)  # Fresh model
    #     optimizer = optim.Adam(model.parameters(), lr=lr_item)  # Use lr_item!
    #     scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    #     run(device, epochs, criterion, model, optimizer, batch_size, lr_item, 'lr', scheduler)


    # Test Leaky Relu and Dropout, best model
    # model = DropoutRELUCNNModel().to(device)
    # optimizer = optim.Adam(model.parameters(), lr=lr)
    # scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    # run(device, epochs, criterion, model, optimizer, 16, 1e-3, None, scheduler)

    # Test Leaky Relu that has one more convolution 
    # model = V2LeakyRELUCNNModel().to(device)  # Fresh model each time
    # optimizer = optim.RMSprop(model.parameters(), lr=lr)
    # scheduler = lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.3, total_iters=10)
    # run(device, epochs, criterion, model, optimizer, batch_size, lr, 'model', scheduler)

    print(f"\n{'='*60}")
    print('TRAINING COMPLETE')
    # print(f"Final Test Accuracy: {final_test_acc:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

