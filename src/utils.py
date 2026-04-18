import torch
import torch.nn as nn
from torchvision import transforms, models
import pyautogui
import os
import numpy as np

# Configuration
IMG_SIZE = 128
CLASSES = ['drag', 'left_click', 'move_cursor', 'no_gesture', 'volume_down', 'volume_up']
DATA_DIR = r'c:\SEM 6\DL\Project\project_dataset\processed_data'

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
    
    # Freeze background features for fine-tuning
    for param in model.parameters():
        param.requires_grad = False
        
    if unfreeze_backbone:
        # Unfreeze the top blocks for specialized feature extraction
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

# System Actions
pyautogui.PAUSE = 0  # Disable delay for faster movements
pyautogui.FAILSAFE = True

# Screen dimensions for mapping
SCREEN_W, SCREEN_H = pyautogui.size()

def get_finger_states(landmarks):
    """
    Returns boolean states for each finger.
    Assumes standard MediaPipe landmark orientation (y decreases upwards).
    """
    # Landmarks: Index=8, Middle=12, Ring=16, Pinky=20
    # Base joints: Index=6, Middle=10, Ring=14, Pinky=18
    states = {
        'index': landmarks[8].y < landmarks[6].y,
        'middle': landmarks[12].y < landmarks[10].y,
        'ring': landmarks[16].y < landmarks[14].y,
        'pinky': landmarks[20].y < landmarks[18].y,
        'thumb': landmarks[4].x < landmarks[3].x if landmarks[4].x < landmarks[17].x else landmarks[4].x > landmarks[3].x
    }
    return states

def perform_action(label, confidence, coords=None, threshold=0.7):
    """Maps predicted label to system action."""
    # Note: For movement/drag, we might skip confidence check if we trust the landmark logic
    
    # 1. Handle Continuous Actions (Movement, Dragging)
    if coords is not None:
        if label == 'move_cursor':
            x, y = coords
            target_x = np.interp(x, [0.1, 0.9], [0, SCREEN_W])
            target_y = np.interp(y, [0.1, 0.9], [0, SCREEN_H])
            pyautogui.moveTo(target_x, target_y)
            # Safety: Ensure mouse is UP if moving
            release_drag()
            
        elif label == 'drag':
            pyautogui.mouseDown()
            x, y = coords
            target_x = np.interp(x, [0.1, 0.9], [0, SCREEN_W])
            target_y = np.interp(y, [0.1, 0.9], [0, SCREEN_H])
            pyautogui.moveTo(target_x, target_y)
            
        return

    # 2. Handle One-Shot Actions (Clicks, Volume)
    if confidence < threshold:
        return
        
    if label == 'left_click':
        pyautogui.click()
        
    elif label == 'volume_up':
        pyautogui.press('volumeup')
        
    elif label == 'volume_down':
        # Keeping disabled for now as requested
        # pyautogui.press('volumedown')
        pass
        
    elif label == 'no_gesture':
        release_drag()

def release_drag():
    try:
        pyautogui.mouseUp()
    except:
        pass
