# EagleEye Ai Model

My first deep learning project — a PyTorch Convolutional Neural Network (**EagleEyeNet**) built to recognize 3-digit round numbers from live screen/webcam feeds and log them automatically.

Trained on a custom dataset of **88,000+ digit images** (`0`–`9`), organized into training and validation splits (`dataset_sorted/train` and `dataset_sorted/val`).

---

## Hardware Support (CUDA & CPU Fallback)

- **Designed for NVIDIA CUDA**: Training (`EagleEye.py`) and inference (`live_reader.py`) are built to take advantage of NVIDIA GPUs via CUDA (`torch.cuda.is_available()`), as well as a GPU-enabled Docker setup in `docker-compose.yaml`.
- **Automatic CPU Fallback**: If you don't have an NVIDIA GPU or CUDA installed, the model **automatically falls back to the CPU** (or Apple Silicon MPS on macOS). Everything works out of the box—training on CPU just takes a bit longer than on a GPU.

---

## Project Structure

| File | Description |
| --- | --- |
| `EagleEye.py` | Main training script. Loads `dataset_sorted/train` as 28×28 grayscale images, trains `EagleEyeNet` for 5 epochs with Adam, and saves weights to `eagle_eye_model.pth`. |
| `live_reader.py` | Live inference script. Captures frames via OpenCV, crops the configured Region of Interest (ROI) into 3 digits, predicts each digit with `eagle_eye_model.pth`, and logs new rounds to `rounds.csv`. |
| `eagle_eye_model.pth` | Pre-trained PyTorch model weights. |
| `get_crop_coords.py` | Helper GUI tool to find exact digit crop coordinates from green marker lines on a reference screenshot. |
| `capture_dataset.py` | Continuous screen-capture script (`mss`) that splits the 3-digit ROI into individual digit images in `unsorted_images/`. |
| `capture_screen.py` | Screen-capture utility for grabbing full/cropped frames. |
| `auto_sorter.py` | Splits raw images from `unsorted_images/` into `dataset_sorted/train` and `dataset_sorted/val` (80/20 split). |
| `ocr_sorter.py` | Uses an existing `EagleEyeNet` model to sort `unsorted_images/` into digit folders `0`–`9`. |
| `EagleEye.ipynb` | Jupyter notebook for experimentation. |
| `docker-compose.yaml` | Optional GPU-accelerated PyTorch + JupyterLab container configuration. |
| `requirements.txt` | Python package dependencies. |

---

## Model Architecture (`EagleEyeNet`)

- **Input**: `1 × 28 × 28` normalized grayscale image
- **Conv1**: `Conv2d(1 → 16, kernel_size=3, padding=1)` + ReLU + `MaxPool2d(2, 2)`
- **Conv2**: `Conv2d(16 → 32, kernel_size=3, padding=1)` + ReLU + `MaxPool2d(2, 2)`
- **Classifier**: `Linear(32 * 7 * 7 → 128)` + ReLU → `Linear(128 → 10)` (digits `0`–`9`)

---

## Setup & Usage

### 1. Create a Virtual Environment & Install Dependencies

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on CUDA vs. CPU:** `requirements.txt` pins the CPU build of PyTorch (`+cpu`). If you have an NVIDIA GPU and want CUDA acceleration, install PyTorch from the official CUDA index (e.g., `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`) before or after installing the other packages.

### 2. Train the Model

Make sure your dataset is in `dataset_sorted/train/{0..9}` and `dataset_sorted/val/{0..9}`, then run:

```bash
python EagleEye.py
```

This will print the hardware device being used (`Training on: cuda` or `Training on: cpu`), train for 5 epochs, and save `eagle_eye_model.pth`.

### 3. Run Live Reader

```bash
python live_reader.py
```

Press `q` in the preview window to exit. Detected round changes are appended to `rounds.csv`.

---

## Git & Dataset Note

Because `dataset_sorted/` contains **88,000+ image files**, `dataset/`, `dataset_sorted/`, `unsorted_images/`, and `*.7z` archives are excluded in `.gitignore` to avoid hitting file-count and repository-size limits on GitHub.
