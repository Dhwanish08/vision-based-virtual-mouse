# 🖱️ Vision-Based Virtual Mouse

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Latest-00C7B7?style=for-the-badge&logo=google&logoColor=white)](https://google.github.io/mediapipe/)

**Vision-Based Virtual Mouse** is a real-time, gesture-controlled mouse system that utilizes a hybrid approach—combining **MediaPipe** for high-precision hand tracking and a custom **MobileNetV2 CNN** for specialized gesture classification. This project allows users to control their computer seamlessly using simple webcam-based hand gestures.

---

## ✨ Key Features

- 🏎️ **Real-Time Tracking**: Ultra-low latency cursor movement using MediaPipe's Task API.
- 🧠 **Hybrid Intellegence**: Combines rule-based landmark logic with Deep Learning (MobileNetV2) for robust gesture detection.
- 🖐️ **Intuitive Gestures**: Support for standard mouse actions and system controls.
- 📈 **Dynamic Feedback**: On-screen visual indicators for gesture source, confidence, and type.
- ⚙️ **Customizable**: Easy-to-tune smoothing, confidence thresholds, and gesture-to-action mapping.

---

## 🖐️ Gesture-to-Action Mapping

| Gesture | Image Source | System Action |
| :--- | :--- | :--- |
| **Index Finger Up** | Landmark | 🖱️ Move Cursor |
| **Index + Middle Up** | Landmark | 👆 Left Click |
| **Closed Fist** | Landmark | 🤝 Drag & Hold |
| **Thumb & Pinky Up** | CNN | 🔊 Volume Up |
| **L-Shape (Thumb/Index)** | CNN | 🔉 Volume Down |
| **No Gesture / Open Palm**| Default | 🧊 Idling / Release |

---

## 🏗️ Technical Architecture

The system operates on a **dual-logic pipeline** to ensure maximum reliability:

1.  **Hand Localization**: MediaPipe identifies 21 hand landmarks and provides normalized (x, y) coordinates for the index finger tip.
2.  **Logic Branching**:
    *   **Landmark Logic**: Direct mapping for simple gestures (clicks, movement) based on finger extension states.
    *   **CNN Logic**: For complex gestures, the hand is cropped, normalized, and fed into a **MobileNetV2** backbone (fine-tuned on 39,000+ images) for classification.
3.  **Action Driver**: Uses `pyautogui` to execute system-level mouse and keyboard events with smoothing to prevent jitter.

---

## 📂 Project Structure

```text
├── project_dataset/     # 39,890 images across 6 gesture classes
├── models/              # Saved model weights (.pth) and MediaPipe tasks
├── reports/             # Loss curves, accuracy plots, and confusion matrices
├── src/
│   ├── utils.py         # Transforms, Model Arch, and System Action wrappers
│   ├── train_model.py   # Fine-tuning pipeline using Transfer Learning
│   ├── evaluate_model.py # Performance analysis and metric generation
│   └── realtime_virtual_mouse.py # Main execution script
├── requirements.txt     # Environment dependencies
└── README.md            # You are here
```

---

## 🚀 Getting Started

### 1. Prerequisite Setup
Ensure you have Python 3.8+ installed. It is highly recommended to use the existing Virtual Environment:

```powershell
# Activate the environment
.\venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt

# (Optional) If running on CPU, ensure torch is optimized
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 2. Run the Virtual Mouse
Once dependencies are installed and the model weights are in `models/`, launch the tracker:

```bash
python src/realtime_virtual_mouse.py
```
*Tip: Use 'q' to quit the application safely.*

### 3. Training & Evaluation
To retrain the model or visualize performance:
```bash
# Start fine-tuning MobileNetV2
python src/train_model.py

# Generate performance reports
python src/evaluate_model.py
```

---

## 📊 Dataset Statistics

- **Total Samples**: 39,890 images.
- **Input Resolution**: 128x128 pixels (RGB).
- **Augmentations**: Random Rotation, Horizontal Flip, Color Jitter, and Shearing.
- **Model**: MobileNetV2 (Pre-trained on ImageNet).

---

## 🛠️ Built With

- **PyTorch**: Deep Learning framework for model training.
- **MediaPipe**: Real-time hand landmark detection.
- **OpenCV**: Video stream processing and UI overlays.
- **PyAutoGUI**: System-level hardware abstraction.

---

## 📝 License
This project is developed for academic purposes as part of the DL course (SEM 6).