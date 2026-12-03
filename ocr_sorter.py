import os
import shutil
import random
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================
# The folder where you put all 11,116 mis-sorted images
RAW_FOLDER = r"C:\Users\rolan\Documents\EagleEye\unsorted_images"

# The folder where you want the correctly sorted train/val dataset to live
DATASET_FOLDER = r"C:\Users\rolan\Documents\EagleEye\dataset_sorted"

VAL_SPLIT_RATIO = 0.2
# ==========================================

# 1. Define your model architecture
class EagleEyeNet(nn.Module):
    def __init__(self):
        super(EagleEyeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def create_directories():
    for split in ['train', 'val']:
        for i in range(10):
            folder_path = os.path.join(DATASET_FOLDER, split, str(i))
            os.makedirs(folder_path, exist_ok=True)

def sort_dataset():
    if not os.path.exists(RAW_FOLDER):
        print(f"Error: Raw folder '{RAW_FOLDER}' does not exist.")
        return

    create_directories()
    
    print("Loading EagleEyeNet model for auto-sorting...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EagleEyeNet().to(device)
    model.load_state_dict(torch.load("eagle_eye_model.pth", map_location=device, weights_only=True))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    files = [f for f in os.listdir(RAW_FOLDER) if f.endswith('.png')]
    random.shuffle(files)
    
    val_count = int(len(files) * VAL_SPLIT_RATIO)
    val_files = set(files[:val_count])
    
    success_count = 0
    error_count = 0

    print(f"Found {len(files)} images to sort.")
    print("Starting AI Sorting...")

    for i, filename in enumerate(files):
        src_path = os.path.join(RAW_FOLDER, filename)
        
        try:
            # Predict the digit using your custom model
            img = Image.open(src_path)
            tensor_img = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(tensor_img)
                # Get the predicted class (0-9)
                prediction = torch.argmax(output, dim=1).item()
            
            digit = str(prediction)
            
            # Decide if this file goes to train or val
            split = 'val' if filename in val_files else 'train'
            dest_folder = os.path.join(DATASET_FOLDER, split, digit)
            dest_path = os.path.join(dest_folder, filename)
            
            shutil.move(src_path, dest_path)
            success_count += 1
                
        except Exception as e:
            print(f"[{i}/{len(files)}] Failed to process {filename}: {e}")
            error_count += 1
            
        if i % 500 == 0 and i > 0:
            print(f"Processed {i}/{len(files)} images...")

    print("\nAI Sorting Complete!")
    print(f"Successfully sorted: {success_count} images")
    print(f"Failed to process: {error_count} images")

if __name__ == "__main__":
    sort_dataset()
