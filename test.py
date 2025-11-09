from datasets import test_loader
from tqdm.auto import tqdm
from relu_cnn_model import RELUCNNModel
from dropout_relu_cnn_model import DropoutRELUCNNModel
import torch
import torchvision.transforms as transforms
import cv2 
import numpy 
import os
import shutil
from utils import save_confusion_matrix
from sklearn.metrics import classification_report
#pull in image
#need to label it using the model
device = ('cuda' if torch.cuda.is_available() else 'cpu')
model = DropoutRELUCNNModel().to(device)
checkpoint = torch.load("outputs/<class 'dropout_relu_cnn_model.DropoutRELUCNNModel'>.pth", map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

#Labels test result with actual and predicted class
def test(test_loader):
    model.eval()
    classes_dict = test_loader.dataset.class_to_idx
    idx_to_class = {idx: cls for cls, idx in classes_dict.items()}
    
    all_samples = test_loader.dataset.samples
    
    output_dir = 'test_labeled_output' 
    os.makedirs(output_dir, exist_ok=True)
    for cls_name in classes_dict.keys():
        os.makedirs(os.path.join(output_dir, cls_name), exist_ok=True)
    
    sample_idx = 0
    y_actual = []
    y_pred = []
    with torch.no_grad():
        for i, (images, labels) in tqdm(enumerate(test_loader), total=len(test_loader)):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            flatten_preds = torch.flatten(preds)
            y_pred = y_pred + flatten_preds.tolist()
            y_actual = y_actual + labels.tolist()
            for j in range(images.shape[0]):
                original_path, true_label = all_samples[sample_idx]
                predicted_label = preds[j].item()
                
                true_class = idx_to_class[true_label]
                pred_class = idx_to_class[predicted_label]
                
                
                img = cv2.imread(original_path)
                
                # Add label
                label_text = f"True: {true_class} | Pred: {pred_class}"
                if true_class == pred_class:
                    print(true_class)
                    print(pred_class)
                    color = (0, 255, 0)
                else:
                    color = (0, 0, 255)
                cv2.putText(img, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Save labeled copy to NEW directory
                filename = os.path.basename(original_path)
                output_path = os.path.join(output_dir, true_class, 
                                          f"{pred_class}_{filename}")
                cv2.imwrite(output_path, img)  # Saves to NEW location
                
                sample_idx += 1
    save_confusion_matrix(y_actual, y_pred)
    print(f'Classification Report: {classification_report(y_actual, y_pred, 
                                       target_names=test_loader.dataset.classes,
                                       zero_division=0)}')


test(test_loader(16))