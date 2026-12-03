import os
import sys
import math
import time
import threading
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms, models
import pyautogui

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
IMG_SIZE = 128
CLASSES = ['drag', 'left_click', 'move_cursor', 'no_gesture', 'volume_down', 'volume_up']
DATA_DIR = str(BASE_DIR / 'project_dataset' / 'processed_data')

# System Actions setup
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True
SCREEN_W, SCREEN_H = pyautogui.size()

# ==============================================================================
# 1. AUDIO FEEDBACK (Native Windows Non-Blocking Audio Cues)
# ==============================================================================
class SoundFeedback:
    """Non-blocking audio feedback for gesture events."""
    def __init__(self, enabled=True):
        self.enabled = enabled
        self._has_winsound = False
        try:
            import winsound
            self._winsound = winsound
            self._has_winsound = True
        except ImportError:
            pass

    def _play_async(self, sound_func):
        if not self.enabled or not self._has_winsound:
            return
        threading.Thread(target=sound_func, daemon=True).start()

    def play_click(self):
        def _snd():
            try:
                self._winsound.MessageBeep(self._winsound.MB_OK)
            except Exception:
                pass
        self._play_async(_snd)

    def play_double_click(self):
        def _snd():
            try:
                self._winsound.MessageBeep(self._winsound.MB_ICONASTERISK)
            except Exception:
                pass
        self._play_async(_snd)

    def play_drag_start(self):
        def _snd():
            try:
                self._winsound.Beep(440, 60)
            except Exception:
                pass
        self._play_async(_snd)

    def play_drop(self):
        def _snd():
            try:
                self._winsound.Beep(330, 80)
            except Exception:
                pass
        self._play_async(_snd)

    def play_toggle(self):
        def _snd():
            try:
                self._winsound.Beep(880, 50)
            except Exception:
                pass
        self._play_async(_snd)

# Global sound instance
sound = SoundFeedback(enabled=True)


# ==============================================================================
# 2. ONE-EURO FILTER & SMOOTH CURSOR (Zero-Jitter & Click-Anchored)
# ==============================================================================
class _LowPassFilter:
    def __init__(self, alpha=0.5):
        self.alpha = float(alpha)
        self.s = None

    def filter(self, value, alpha=None):
        if alpha is not None:
            self.alpha = float(alpha)
        if self.s is None:
            self.s = value
        else:
            self.s = self.alpha * value + (1.0 - self.alpha) * self.s
        return self.s


class OneEuroFilter:
    """
    1-Euro Filter for human-computer interaction (Casiez, Roussel, Vogel 2012).
    - When stationary/slow: eliminates jitter completely (low cutoff frequency).
    - When moving fast: eliminates lag completely (cutoff frequency scales with velocity).
    """
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=1.0, beta=0.025, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_filt = _LowPassFilter()
        self.dx_filt = _LowPassFilter()
        self.t_prev = float(t0)
        self.x_filt.filter(x0)
        self.dx_filt.filter(dx0)

    def filter(self, x, t):
        t_e = max(1e-4, t - self.t_prev)
        prev_x = self.x_filt.s
        dx = (x - prev_x) / t_e if prev_x is not None else 0.0
        edx = self.dx_filt.filter(dx, alpha=self._alpha(t_e, self.d_cutoff))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        filtered = self.x_filt.filter(x, alpha=self._alpha(t_e, cutoff))
        self.t_prev = t
        return filtered

    def _alpha(self, t_e, cutoff):
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)


class SmoothCursor:
    """
    Advanced Cursor Engine:
    - 1-Euro Filter for jitter-free tracking
    - Anti-Drift Click Anchor: Freezes position during pinch-in so clicks land accurately
    - Non-linear pointer acceleration for reaching corners effortlessly
    - PyAutoGUI failsafe edge safety clamping
    """
    def __init__(self, min_cutoff=1.2, beta=0.035):
        self.filter_x = None
        self.filter_y = None
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.screen_w, self.screen_h = pyautogui.size()
        
        # State
        self.curr_x = None
        self.curr_y = None
        self.is_anchored = False
        self.anchor_x = None
        self.anchor_y = None

    def update(self, norm_x, norm_y, margin_x=0.15, margin_y=0.15, timestamp=None):
        if timestamp is None:
            timestamp = time.time()

        # 1. Map normalized camera coordinates to active screen space with margins
        target_x = np.interp(norm_x, [margin_x, 1.0 - margin_x], [15, self.screen_w - 15])
        target_y = np.interp(norm_y, [margin_y, 1.0 - margin_y], [15, self.screen_h - 15])

        # 2. Initialize filters if first call
        if self.filter_x is None:
            self.filter_x = OneEuroFilter(timestamp, target_x, min_cutoff=self.min_cutoff, beta=self.beta)
            self.filter_y = OneEuroFilter(timestamp, target_y, min_cutoff=self.min_cutoff, beta=self.beta)
            self.curr_x = target_x
            self.curr_y = target_y
            return int(target_x), int(target_y)

        # 3. Apply 1-Euro filter
        smooth_x = self.filter_x.filter(target_x, timestamp)
        smooth_y = self.filter_y.filter(target_y, timestamp)

        # 4. Safe screen clamping
        smooth_x = float(np.clip(smooth_x, 15, self.screen_w - 15))
        smooth_y = float(np.clip(smooth_y, 15, self.screen_h - 15))
        self.curr_x = smooth_x
        self.curr_y = smooth_y

        # If anchored (user is in the middle of a pinch/click), return the frozen anchor!
        if self.is_anchored and self.anchor_x is not None:
            return int(self.anchor_x), int(self.anchor_y)

        return int(smooth_x), int(smooth_y)

    def anchor(self):
        """Freezes cursor at current position to prevent pinch-drift during click/double-click."""
        if not self.is_anchored and self.curr_x is not None:
            self.is_anchored = True
            self.anchor_x = self.curr_x
            self.anchor_y = self.curr_y

    def unanchor(self):
        """Unfreezes cursor (e.g. when drag is initiated or pinch released)."""
        self.is_anchored = False
        self.anchor_x = None
        self.anchor_y = None

    def get_pos(self):
        if self.is_anchored and self.anchor_x is not None:
            return int(self.anchor_x), int(self.anchor_y)
        if self.curr_x is not None:
            return int(self.curr_x), int(self.curr_y)
        return self.screen_w // 2, self.screen_h // 2

    def reset(self):
        self.filter_x = None
        self.filter_y = None
        self.curr_x = None
        self.curr_y = None
        self.unanchor()


# ==============================================================================
# 3. HAND GEOMETRY & LANDMARK METRICS
# ==============================================================================
def get_palm_scale(landmarks):
    """Computes palm reference scale (distance from wrist to middle knuckle)."""
    wrist = landmarks[0]
    middle_mcp = landmarks[9]
    return max(0.01, float(np.hypot(wrist.x - middle_mcp.x, wrist.y - middle_mcp.y)))


def get_finger_states(landmarks):
    """
    Orientation-invariant finger extension detection.
    Compares tip distance to wrist vs PIP knuckle distance to wrist.
    Works at any hand tilt, rotation, or viewing angle.
    """
    wrist = landmarks[0]
    palm_scale = get_palm_scale(landmarks)

    def dist(a, b):
        return np.hypot(a.x - b.x, a.y - b.y)

    # Tip further than PIP joint * 1.12 indicates finger is extended
    index_extended = dist(wrist, landmarks[8]) > dist(wrist, landmarks[6]) * 1.12
    middle_extended = dist(wrist, landmarks[12]) > dist(wrist, landmarks[10]) * 1.12
    ring_extended = dist(wrist, landmarks[16]) > dist(wrist, landmarks[14]) * 1.12
    pinky_extended = dist(wrist, landmarks[20]) > dist(wrist, landmarks[18]) * 1.12

    # Thumb extension based on distance to pinky knuckle
    thumb_extended = dist(landmarks[4], landmarks[17]) > palm_scale * 1.05

    return {
        'index': index_extended,
        'middle': middle_extended,
        'ring': ring_extended,
        'pinky': pinky_extended,
        'thumb': thumb_extended
    }


def get_pinch_metrics(landmarks):
    """
    Returns normalized pinch metrics:
    - index_pinch: Normalized distance between Index Tip (8) and Thumb Tip (4)
    - middle_pinch: Normalized distance between Middle Tip (12) and Thumb Tip (4)
    Values < 0.28 indicate a touch/pinch.
    """
    palm_scale = get_palm_scale(landmarks)
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]

    index_pinch = np.hypot(index_tip.x - thumb_tip.x, index_tip.y - thumb_tip.y) / palm_scale
    middle_pinch = np.hypot(middle_tip.x - thumb_tip.x, middle_tip.y - thumb_tip.y) / palm_scale

    return {
        'index_pinch': float(index_pinch),
        'middle_pinch': float(middle_pinch)
    }


def get_hand_bbox(landmarks, frame_w, frame_h, margin=0.25):
    """
    Extracts a square bounding box around the hand with safety margins.
    Used to feed hand crops into the MobileNetV2 CNN classifier.
    """
    xs = [lm.x * frame_w for lm in landmarks]
    ys = [lm.y * frame_h for lm in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    box_w = max_x - min_x
    box_h = max_y - min_y
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0

    side = max(box_w, box_h) * (1.0 + margin)
    x1 = int(max(0, center_x - side / 2.0))
    y1 = int(max(0, center_y - side / 2.0))
    x2 = int(min(frame_w, center_x + side / 2.0))
    y2 = int(min(frame_h, center_y + side / 2.0))

    return x1, y1, x2, y2


def crop_hand_for_cnn(frame, bbox, img_size=128):
    """Crops and resizes hand region to PIL Image for the CNN model."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    # Convert BGR to RGB
    crop_rgb = crop[:, :, ::-1]
    pil_img = Image.fromarray(crop_rgb).resize((img_size, img_size), Image.BILINEAR)
    return pil_img


# ==============================================================================
# 4. DEEP LEARNING MODEL & TRANSFORMS
# ==============================================================================
def get_transforms():
    """Returns training and validation transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def get_model(num_classes, pretrained=True, unfreeze_backbone=False):
    """Returns a MobileNetV2 model with a custom classifier head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)

    for param in model.parameters():
        param.requires_grad = False

    if unfreeze_backbone:
        for param in model.features[-3:].parameters():
            param.requires_grad = True

    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model


# ==============================================================================
# 5. LEGACY ACTIONS & UTILITIES
# ==============================================================================
def perform_action(label, confidence, coords=None, threshold=0.7):
    """Maps legacy action labels to system actions."""
    if coords is not None:
        if label == 'move_cursor':
            x, y = coords
            target_x = np.interp(x, [0.15, 0.85], [15, SCREEN_W - 15])
            target_y = np.interp(y, [0.15, 0.85], [15, SCREEN_H - 15])
            pyautogui.moveTo(target_x, target_y)
            release_drag()
        elif label == 'drag':
            pyautogui.mouseDown()
            x, y = coords
            target_x = np.interp(x, [0.15, 0.85], [15, SCREEN_W - 15])
            target_y = np.interp(y, [0.15, 0.85], [15, SCREEN_H - 15])
            pyautogui.moveTo(target_x, target_y)
        return

    if confidence < threshold:
        return

    if label == 'left_click':
        pyautogui.click()
    elif label == 'volume_up':
        pyautogui.press('volumeup')
    elif label == 'volume_down':
        pyautogui.press('volumedown')
    elif label == 'no_gesture':
        release_drag()


def release_drag():
    try:
        pyautogui.mouseUp()
    except Exception:
        pass
