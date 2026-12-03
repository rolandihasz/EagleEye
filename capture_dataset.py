import mss
import mss.tools
from PIL import Image
import time
import os
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
# (No need for ROUND_NUMBER anymore, we'll sort with OCR later!)

# Enter the coordinates for the main crop (the full 3-digit number)
# You can find these by running calibrate.py and inspecting calibration.png
X = 1684     # Left X coordinate
Y = 29       # Top Y coordinate
WIDTH = 189  # Total width of the 3 digits
HEIGHT = 130 # Height of the digits

# Digit specific widths based on get_crop_coords.py
DIGIT1_W = 66
DIGIT2_W = 58
DIGIT3_W = 65

# Output folder
OUTPUT_FOLDER = r"C:\Users\rolan\Documents\EagleEye\unsorted_images"
# ==========================================

def capture_and_split():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        
    print(f"============================================")
    print(f"Starting Dataset Capture (Continuous Mode)")
    print(f"Output Directory: {OUTPUT_FOLDER}")
    print(f"Coordinates: X={X}, Y={Y}, W={WIDTH}, H={HEIGHT}")
    print(f"============================================\n")
    print("Press Ctrl+C in this terminal to stop capturing.\n")
    
    with mss.MSS() as sct:
        # Define the exact bounding box based on configuration
        monitor = {"top": Y, "left": X, "width": WIDTH, "height": HEIGHT}
        while True:
            try:
                # Generate unique timestamp
                timestamp = datetime.now().strftime('%d-%m-%Y-%H.%M.%S.%f')
                
                # 1. Grab the image data from screen
                sct_img = sct.grab(monitor)
                
                # 2. Convert to PIL Image for splitting
                img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
                
                # 3. Use exact split widths
                
                # 4. Crop into 3 pieces (left, middle, right)
                # Digit 1 (Hundreds)
                box1 = (0, 0, DIGIT1_W, HEIGHT)
                digit1 = img.crop(box1)
                
                # Digit 2 (Tens)
                box2 = (DIGIT1_W, 0, DIGIT1_W + DIGIT2_W, HEIGHT)
                digit2 = img.crop(box2)
                
                # Digit 3 (Ones)
                box3 = (DIGIT1_W + DIGIT2_W, 0, WIDTH, HEIGHT)
                digit3 = img.crop(box3)
                
                # 5. Save the chunks
                prefix = f"capture_{timestamp}"
                
                d1_path = os.path.join(OUTPUT_FOLDER, f"{prefix}_hundreds.png")
                d2_path = os.path.join(OUTPUT_FOLDER, f"{prefix}_tens.png")
                d3_path = os.path.join(OUTPUT_FOLDER, f"{prefix}_ones.png")
                
                digit1.save(d1_path)
                digit2.save(d2_path)
                digit3.save(d3_path)
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Captured {prefix} -> Saved 3 digits")
                
                # Wait 1 second
                time.sleep(1)
                
            except KeyboardInterrupt:
                print("\nCapture stopped by user.")
                break
            except Exception as e:
                print(f"Error occurred: {e}")
                time.sleep(1)

if __name__ == "__main__":
    capture_and_split()
