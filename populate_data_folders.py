###Organizes data into format that pytorch ImageFolder accepts
import os
import shutil
import cv2
from PIL import Image
from PIL import ImageOps
from sklearn.model_selection import train_test_split
import random

# Create folder structure for train/val/test
def createImageFolder(current_dir, classes):
    for phase in ['train', 'val', 'test']:
        phase_dir = os.path.join(current_dir, phase)
        if not os.path.exists(phase_dir):
            os.makedirs(phase_dir)
        
        for cls in classes:
            class_dir = os.path.join(current_dir, phase, cls)
            if not os.path.exists(class_dir):
                os.makedirs(class_dir)
    print(f"Created folder structure in {current_dir}")

# Split data into train/val/test
def split_data_properly(current_dir, test_size=0.2, val_size=0.1, classes=['Z19', 'C5'], seed=42):
    """
    Splits data into train/val/test
    test_size: 0.2 = 20% for testing
    val_size: 0.1 = 10% for validation (from remaining 80%)
    Final split: 72% train, 8% val, 20% test
    """
    for cls in classes:
        cls_dir = os.path.join(current_dir, cls)
        all_files = [f for f in os.listdir(cls_dir) if not f.startswith('.')]
        
        # First split: train+val vs test
        train_val_files, test_files = train_test_split(
            all_files, 
            test_size=test_size, 
            random_state=seed,
            shuffle=True
        )
        
        # Second split: train vs val
        train_files, val_files = train_test_split(
            train_val_files,
            test_size=val_size/(1-test_size),  # Adjust val_size relative to remaining data
            random_state=seed,
            shuffle=True
        )
        
        print(f"Class {cls}:")
        print(f"  Train: {len(train_files)} ({len(train_files)/len(all_files)*100:.1f}%)")
        print(f"  Val:   {len(val_files)} ({len(val_files)/len(all_files)*100:.1f}%)")
        print(f"  Test:  {len(test_files)} ({len(test_files)/len(all_files)*100:.1f}%)")
        
        # Copy files
        for phase, files in [('train', train_files), ('val', val_files), ('test', test_files)]:
            phase_dir = os.path.join(current_dir, phase, cls)
            os.makedirs(phase_dir, exist_ok=True)
            
            for file_name in files:
                old_path = os.path.join(cls_dir, file_name)
                new_path = os.path.join(phase_dir, file_name)
                shutil.copyfile(old_path, new_path)

#Useful for trying to figure out value to resize images to
def get_min_dimensions():
    file = ''
    min_dimension = float('inf')
    for phase in ['train', 'val', 'test']:  # Added 'val'
        for cls in os.listdir(phase):
            if cls == '.DS_Store':
                continue
            for image in os.listdir(f'{phase}/{cls}'):
                im = cv2.imread(f'{phase}/{cls}/{image}')
                if im is None:
                    continue
                height, width, channels = im.shape
                if height < min_dimension:
                    min_dimension = height
                    file = image
                if width < min_dimension:
                    min_dimension = width
                    file = image
    print(f'Image with smallest dimension: {file}')
    return min_dimension

# Preserve aspect ratio of images
def resize_padding(dimension):
    """
    Apply padding to all images in train, val, and test sets
    """
    for phase in ['train', 'val', 'test']:  # Added 'val'
        print(f"\nProcessing {phase} set...")
        
        # Check if source directory exists
        if not os.path.exists(phase):
            print(f"Warning: {phase} directory not found, skipping...")
            continue
            
        for cls in os.listdir(phase):
            if cls == '.DS_Store':
                continue
            
            image_count = 0
            for image in os.listdir(f'{phase}/{cls}'):
                if image.startswith('.'):
                    continue
                    
                path = f'{phase}/{cls}/{image}'
                
                try:
                    im = Image.open(path).convert("RGB")
                    
                    # Create output directory
                    new_path = f'{phase}_resize/{cls}'
                    if not os.path.exists(new_path):
                        os.makedirs(new_path)
                    
                    # Apply padding with bottom-right centering
                    ImageOps.pad(
                        im, 
                        (dimension, dimension), 
                        color='black', 
                        centering=(1, 1)
                    ).save(os.path.join(new_path, image))
                    
                    image_count += 1
                    
                except Exception as e:
                    print(f"Error processing {path}: {e}")
            
            print(f"  {cls}: Processed {image_count} images")


def main():
    current_dir = os.getcwd()
    classes = ['Z19', 'C5']
    
    #createImageFolder(current_dir, classes)

    #split_data_properly(current_dir, test_size=0.2, val_size=0.1, classes=classes)
    # print(f"Minimum dimension: {get_min_dimensions()}")
    
    # Step 4: Apply padding to all images
    resize_padding(256)


if __name__ == "__main__":
    main()