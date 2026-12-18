
# Vision-Based Virtual Mouse

A real-time, gesture-controlled mouse built with Python, OpenCV, MediaPipe, and PyTorch. The system combines hand-landmark logic for basic mouse interactions with a fine-tuned MobileNetV2 CNN for selected gesture classifications.

## Overview

The project explores how computer vision and deep learning can work together to create a hands-free interface for desktop interaction.

MediaPipe tracks hand landmarks from a webcam stream. Landmark-based rules handle basic cursor and mouse actions, while a CNN classifies selected gestures that trigger additional system controls.

## Features

- **Jitter-Free Cursor Navigation**: 1-Euro Filter eliminates tremor at low speeds while maintaining instant response at high speeds.
- **Click Anchor Stabilization**: Freezes cursor coordinates during pinch closure so clicks never drift away from targets.
- **Double-Click (Open Files/Folders)**: Two quick pinches automatically trigger double-click for opening files and applications.
- **Robust Drag and Drop**: Pinch-and-hold (>0.35s) or closed fist grabs items; multi-frame hysteresis prevents accidental drops.
- **Right Click**: Secondary pinch (middle finger + thumb) opens Windows context menus.
- **System Volume Control**: Thumbs Up increases volume, Thumbs Down decreases volume with animated HUD bar.
- **Continuous AutoScroll**: Two fingers raised (index + middle) enables joystick-style smooth autoscrolling.
- **Deep Learning Integration**: MobileNetV2 CNN runs live inference on cropped hand with real-time confidence readout.
- **Presenter Clutch / Standby**: Quick hotkey ('c' or Space) freezes tracking so presenters can talk and rest hands without moving the cursor.
- **Audible Clicks**: Non-blocking audio feedback for clicks, double-clicks, and drag events.

## Gesture Mapping

| Gesture | Detection Method | System Action | Demo Usage |
|---|---|---|---|
| **Index finger pointing** | Hand landmarks + 1-Euro Filter | Smooth cursor movement | Navigate & hover over targets |
| **Quick pinch (Index + Thumb)** | Landmark metrics + Click Anchor | Single Left Click | Select item, focus window |
| **Two quick pinches in succession** | Multi-tap timing (<0.42s) | **Double Click** | **Open file or folder in File Explorer** |
| **Hold pinch (>0.35s) or Closed Fist** | Temporal duration + Finger states | **Drag & Drop** | **Pick up file/window, drag, and drop** |
| **Pinch (Middle + Thumb)** | Landmark metrics + Click Anchor | Right Click | Open Windows context menu |
| **Thumbs Up** | Landmark logic + CNN validation | **Volume Up [+]** | **Increase system volume** |
| **Thumbs Down** | Landmark logic + CNN validation | **Volume Down [-]** | **Decrease system volume** |
| **Two fingers raised (Index + Middle)** | Relative vertical displacement | AutoScroll [↑/↓] | Continuously scroll web/documents |
| **Key 'c' or 'Space'** | Keyboard event | Clutch / Pause | Freeze mouse to talk or rest hand |

*The mappings describe the intended behavior of the current implementation. Check the runtime code for the exact gesture conditions and release behavior.*

## Architecture

```text
Webcam Feed
    |
    v
OpenCV Frame Processing
    |
    v
MediaPipe Hand Tracking
    |
    +----------------------------+
    |                            |
    v                            v
Landmark-Based Logic       Hand Crop / Preprocessing
    |                            |
    v                            v
Basic Mouse Actions        MobileNetV2 CNN
                                 |
                                 v
                          Gesture Classification
    |                            |
    +-------------+--------------+
                  |
                  v
          System Action Layer
                  |
                  v
       Mouse / Keyboard / Volume
```

### 1. Hand tracking

MediaPipe detects the hand and provides 21 landmarks. Their positions are used to track finger movement and determine basic gestures.

### 2. Gesture recognition

The system uses two approaches:

- **Landmark logic:** finger positions and extension states determine basic mouse interactions.
- **Deep learning:** a fine-tuned MobileNetV2 model classifies selected gestures from processed hand images.

### 3. System interaction

PyAutoGUI translates recognized gestures into mouse and keyboard actions. Cursor smoothing helps reduce unwanted jitter during movement.

## Tech Stack

- **Language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Hand tracking:** MediaPipe
- **Image processing:** OpenCV
- **System control:** PyAutoGUI

## Dataset and Model

| Property | Details |
|---|---|
| Dataset size | 39,890 images |
| Gesture classes | 6 |
| Input resolution | 128 × 128 RGB |
| Model architecture | MobileNetV2 |
| Initialization | ImageNet-pretrained weights |
| Training approach | Transfer learning / fine-tuning |
| Augmentation | Random rotation, horizontal flip, color jitter, and shearing |

The CNN is used alongside landmark-based gesture logic rather than replacing the hand-tracking pipeline.

## Project Structure

```text
.
├── project_dataset/
├── models/
├── reports/
├── src/
│   ├── utils.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── realtime_virtual_mouse.py
├── requirements.txt
└── README.md
```

The dataset, model weights, and generated reports may not be included in the repository. Check their availability before running the project.

## Getting Started

### Prerequisites

- Python 3.8 or a compatible version supported by the installed dependencies
- A webcam
- A desktop environment that supports the required mouse and system-control operations

### 1. Clone the repository

```bash
git clone https://github.com/Dhwanish08/vision-based-virtual-mouse.git
cd vision-based-virtual-mouse
```

### 2. Create an environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Use dependency versions compatible with your Python version and operating system. If model weights are not committed, obtain them separately before running inference.

### 3. Run the application

```bash
python src/realtime_virtual_mouse.py
```

Follow the application's on-screen instructions to interact with the webcam-based controller. Use `q` to quit if supported by the current implementation.

### 4. Train or evaluate the model

```bash
python src/train_model.py
python src/evaluate_model.py
```

Training requires the dataset and the expected directory structure. Evaluation may also require trained model weights.

## Evaluation

The MobileNetV2 gesture classifier achieved **99.70% accuracy** on the held-out test split.

| Metric | Result |
|---|---:|
| Test images | 3,989 |
| Accuracy | 99.70% |
| Macro F1-score | 99.75% |
| Weighted F1-score | 99.70% |

The per-class precision, recall, and F1-scores are available in [the classification report](reports/classification_report.csv).

**How to interpret this result:** the dataset was shuffled and split by image within each gesture class (80% train / 10% validation / 10% test). This is an image-level evaluation, not a subject-independent benchmark; similar capture conditions or people may appear across splits. The result measures CNN gesture classification, not the accuracy of the complete hand-tracking and mouse-control system.

The real-time application displays a live FPS estimate in its HUD, but no controlled FPS or end-to-end latency benchmark is currently reported. Performance will depend on the camera, CPU/GPU, and runtime environment.

## Limitations

- Recognition may be affected by lighting, camera quality, and hand position.
- Cursor movement and gesture detection may require threshold and smoothing adjustments.
- System-control behavior can vary by operating system.
- Webcam access and mouse-control permissions are required.

## Academic Context

Developed as a deep-learning course project during Semester VI.

## Model Evaluation

The MobileNetV2 gesture classifier achieved approximately **99.70% reported classification accuracy** on the evaluation represented by the repository's classification report.

### Per-Class Results

| Gesture | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Drag | 1.0000 | 0.9967 | 0.9983 | 600 |
| Left click | 0.9975 | 1.0000 | 0.9988 | 400 |
| Move cursor | 0.9969 | 0.9963 | 0.9966 | 1,609 |
| No gesture | 1.0000 | 1.0000 | 1.0000 | 200 |
| Volume down | 0.9951 | 0.9967 | 0.9959 | 611 |
| Volume up | 0.9947 | 0.9965 | 0.9956 | 569 |

The metrics above are reported by `reports/classification_report.csv`.

**Important:** These results describe gesture classification, not end-to-end performance of the complete virtual mouse. Real-world robustness, cursor latency, and gesture performance under different lighting conditions require separate evaluation.

### Reproducibility

The repository includes saved PyTorch model weights and a numeric classification report. Training curves and confusion-matrix visualizations are not currently included in the reports directory.

