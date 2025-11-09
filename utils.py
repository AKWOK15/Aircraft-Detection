### Plots performance metrics and saves model
import torch
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import torch.optim as optim
import os
from torchvision.models import MobileNetV3

def save_confusion_matrix(y_test, predictions):
    #Generate confusion matrix
    cm = confusion_matrix(y_test, predictions)
    cm_plot = ConfusionMatrixDisplay(cm)
    cm_plot.plot().figure_.savefig('outputs/confusion_matrix.png') 

def save_model(epochs, model, optimizer, criterion):
    """
    Function to save the trained model to disk.
    Epoch - One complete pass through entire training dataset where every sample passes through model
    """
    model_name = str(type(model))
    
    torch.save({
                'epoch': epochs,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': criterion,
                }, f'outputs/{model_name}.pth')
    
# Generates accurracy, loss, precision, recall, and F1 plots and allocates it to correct directory 
def save_plots(test_flag, train_acc, test_val_acc, train_loss, test_loss, test_precision, test_recall, test_f1, dataset_classes, epochs, optimizer, lr, batch_size, model, indepent_variable=None, scheduler=None):
    """
    Function to save the loss and accuracy plots to disk.
    Organize plots based on independent variable
    """
    if test_flag:
        second_stage = 'test'
    else:
        second_stage = 'validation'
    if indepent_variable == 'optimizer':
        if isinstance(optimizer, optim.Adam):
            directory = 'outputs/optimizer/adam/'
        elif isinstance(optimizer, optim.RMSprop):
            directory = 'outputs/optimizer/RMSprop/'
        if isinstance(optimizer, optim.SGD):
            momentum = optimizer.param_groups[0]['momentum']
            if momentum == 0.0:
                directory = 'outputs/optimizer/SGD/'
            else:
                directory = 'outputs/optimizer/SGD_momentum/'
    elif indepent_variable == 'lr':
        directory = f'outputs/lr/lr_{lr}/'
    
        directory = f'outputs/lr/lr_{lr}/'
    elif indepent_variable == 'bs':
        directory = f'outputs/batch_size/bs_{batch_size}/'
    elif indepent_variable == 'model':
            directory = f'outputs/models/{type(model)}/'
    elif indepent_variable == 'fine tuning model':
        directory = f'outputs/models/fine_tuning_MobileNet/'
    elif indepent_variable == 'feature extraction model':
        directory = f'outputs/models/feature_extraction_MobileNet/'
    elif indepent_variable == 'scheduler':
        if scheduler:
            directory = 'outputs/scheduler/scheduler_'
        else:
            directory = f'outputs/scheduler/no_scheduler_'
    else:
        directory = 'outputs/'
    if not os.path.exists(directory):
        os.makedirs(directory)
    x_axis = [x for x in range(1, epochs+1)]
    # accuracy plots
    plt.figure(figsize=(10, 7))
    plt.plot(
        x_axis, train_acc, color='green', linestyle='-', 
        label='train accuracy'
    )
    plt.plot(
        x_axis, test_val_acc, color='blue', linestyle='-', 
        label=f'{second_stage} accuracy'
    )
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(f'{directory}{second_stage}_accuracy.png')
    
    # loss plots
    plt.figure(figsize=(10, 7))
    plt.plot(
        x_axis, train_loss, color='orange', linestyle='-', 
        label='train loss'
    )
    plt.plot(
        x_axis, test_loss, color='red', linestyle='-', 
        label='{second_stage} loss'
    )
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(f'{directory}{second_stage}_loss.png')
    
    #Precision Plot
    plt.figure(figsize=(10, 7))
    for class_precision, class_name  in zip(test_precision, dataset_classes):
        plt.plot(
            x_axis, class_precision, linestyle='-', 
            label=class_name
        )
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.legend()
    plt.savefig(f'{directory}{second_stage}_precision.png')

    #Recall Plot
    plt.figure(figsize=(10, 7))
    for class_recall, class_name  in zip(test_recall, dataset_classes):
        plt.plot(
            x_axis, class_recall, linestyle='-', 
            label=class_name
        )
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.legend()
    plt.savefig(f'{directory}{second_stage}_recall.png')

    #F1 plot
    plt.figure(figsize=(10, 7))
    for class_f1, class_name  in zip(test_f1, dataset_classes):
        plt.plot(
            x_axis, class_f1, linestyle='-', 
            label=class_name
        )
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.savefig(f'{directory}{second_stage}_f1_score.png')