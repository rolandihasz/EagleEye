import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import time
import csv
from datetime import datetime
# 1. Define the exact same architecture used in training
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
time.sleep(5)  # import time

# 2. Setup Device & Load Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EagleEyeNet().to(device)
model.load_state_dict(torch.load("eagle_eye_model.pth", map_location=device, weights_only=True))
model.eval()

# 3. Define Preprocessing Pipeline
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def predict_digit(cropped_img):
    """Takes a PIL image of a single digit and returns the predicted number."""
    tensor_img = transform(cropped_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor_img)
        prediction = torch.argmax(output, dim=1).item()
    return str(prediction)

# 4. Open Webcam Stream (0 is usually the default webcam index)
cap = cv2.VideoCapture(0)

# Adjust these cooqrdinates to match the exact 3-digit bounding box on your screen
# FORMAT: [Y_START : Y_END, X_START : X_END]
ROI_Y, ROI_H = 10, 60
ROI_X, ROI_W = 560, 65

print("EagleEye live feed active. Press 'q' to exit.")

log_filename = "rounds.csv"
if not os.path.exists(log_filename):
    with open(log_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Time", "Round"])

last_logged_round = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Extract Region of Interest (ROI)
    roi = frame[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]

    if roi.size > 0:
        # Convert OpenCV BGR frame to PIL RGB image
        roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        w, h = roi_pil.size
        
        # Split ROI into 3 columns (Hundreds, Tens, Ones)
        digit_w = w / 3
        d1_crop = roi_pil.crop((0, 0, int(digit_w), h))
        d2_crop = roi_pil.crop((int(digit_w), 0, int(digit_w * 2), h))
        d3_crop = roi_pil.crop((int(digit_w * 2), 0, w, h))

        # Predict each column
        d1 = predict_digit(d1_crop)
        d2 = predict_digit(d2_crop)
        d3 = predict_digit(d3_crop)
        
        current_round = f"{d1}{d2}{d3}"

        if current_round != last_logged_round:
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{current_time}] New round detected: {current_round}")
            with open(log_filename, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([current_time, current_round])
            last_logged_round = current_round

        # Draw the detected round number on the screen preview
        text = f"Round: {current_round}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, text, (text_x, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.rectangle(frame, (ROI_X, ROI_Y), (ROI_X + ROI_W, ROI_Y + ROI_H), (0, 255, 0), 2)

    cv2.imshow("EagleEye Live Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
