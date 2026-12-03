import os
import shutil
import random

# ==========================================
# CONFIGURATION
# ==========================================
# The folder where your capture script dumps all the raw images
RAW_FOLDER = r"c:\Users\rolan\Documents\EagleEye\unsorted_images"

# The folder where you want the sorted train/val dataset to live
DATASET_FOLDER = r"c:\Users\rolan\Documents\EagleEye\dataset_sorted"

# What percentage of data should go to the validation set?
VAL_SPLIT_RATIO = 0.2
# ==========================================

def create_directories():
    """Creates the train/val and 0-9 subdirectories if they don't exist."""
    for split in ['train', 'val']:
        for i in range(10):
            folder_path = os.path.join(DATASET_FOLDER, split, str(i))
            os.makedirs(folder_path, exist_ok=True)

def sort_dataset():
    if not os.path.exists(RAW_FOLDER):
        print(f"Error: Raw folder '{RAW_FOLDER}' does not exist.")
        return

    create_directories()
    
    # Get all PNG files in the raw folder
    files = [f for f in os.listdir(RAW_FOLDER) if f.endswith('.png')]
    
    if not files:
        print(f"No PNG files found in {RAW_FOLDER}.")
        return

    # Shuffle the files to ensure a random distribution between train and val
    random.shuffle(files)
    
    # Calculate how many files go to validation
    val_count = int(len(files) * VAL_SPLIT_RATIO)
    
    val_files = set(files[:val_count])
    
    success_count = 0
    error_count = 0

    print(f"Found {len(files)} images to sort.")
    print("Sorting...")

    for filename in files:
        # Example filename: round333_150720_hundreds.png
        name_without_ext = filename[:-4] # remove .png
        parts = name_without_ext.split('_')
        
        # We expect at least 3 parts: roundXXX, timestamp, position
        if len(parts) < 3 or not parts[0].startswith('round'):
            print(f"Skipping {filename}: Doesn't match expected naming format.")
            error_count += 1
            continue
            
        round_part = parts[0]
        pos_part = parts[-1] # hundreds, tens, or ones
        
        # Extract the round number string and pad with zeros to ensure it's 3 digits (e.g. '42' -> '042')
        round_num_str = round_part.replace('round', '')
        
        if not round_num_str.isdigit():
            print(f"Skipping {filename}: Round part '{round_part}' does not contain a valid number.")
            error_count += 1
            continue
            
        round_num_str = round_num_str.zfill(3) 

        # Determine which digit this image represents
        if pos_part == 'hundreds':
            digit = round_num_str[0]
        elif pos_part == 'tens':
            digit = round_num_str[1]
        elif pos_part == 'ones':
            digit = round_num_str[2]
        else:
            print(f"Skipping {filename}: Unknown position '{pos_part}'.")
            error_count += 1
            continue

        # Decide if this file goes to train or val
        split = 'val' if filename in val_files else 'train'
        
        # Construct source and destination paths
        src_path = os.path.join(RAW_FOLDER, filename)
        dest_folder = os.path.join(DATASET_FOLDER, split, digit)
        dest_path = os.path.join(dest_folder, filename)
        
        # Move the file
        try:
            shutil.move(src_path, dest_path)
            success_count += 1
        except Exception as e:
            print(f"Error moving {filename}: {e}")
            error_count += 1

    print("\nSorting Complete!")
    print(f"Successfully sorted: {success_count} images")
    print(f"Failed to sort: {error_count} images")

if __name__ == "__main__":
    sort_dataset()
