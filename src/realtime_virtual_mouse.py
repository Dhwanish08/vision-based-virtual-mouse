import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import time
from collections import deque
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils import get_model, get_transforms, perform_action, release_drag, CLASSES, get_finger_states

# Configuration
GESTURE_MODEL_PATH = r'c:\SEM 6\DL\Project\models\gesture_model.pth'
HAND_LANDMARKER_PATH = r'c:\SEM 6\DL\Project\models\hand_landmarker.task'
SMOOTHING_WINDOW = 8
CONFIDENCE_THRESHOLD = 0.85 
COOLDOWN_TIME = 0.5         
MARGIN = 30                 

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Inference on: {device}")
    
    # 1. Init Gesture Model (CNN)
    num_classes = len(CLASSES)
    model = get_model(num_classes, pretrained=False).to(device)
    if os.path.exists(GESTURE_MODEL_PATH):
        model.load_state_dict(torch.load(GESTURE_MODEL_PATH, map_location=device))
        print(f"Loaded gesture model from: {GESTURE_MODEL_PATH}")
    else:
        print(f"Warning: Gesture model not found at {GESTURE_MODEL_PATH}")
    model.eval()
    
    _, val_transform = get_transforms()
    
    # 2. Init MediaPipe Tasks API (Hand Tracking)
    if not os.path.exists(HAND_LANDMARKER_PATH):
        print(f"Error: MediaPipe model not found at {HAND_LANDMARKER_PATH}")
        return

    base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    # Webcam Setup
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
        
    prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)
    last_action_time = 0
    current_action = "no_gesture"
    
    print("Virtual Mouse Started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Mirror frame for intuitive control
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # KEY FIX: Create a clean copy for CNN processing before we draw anything on 'frame'
        display_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 1. MediaPipe Hand Tracking (Tasks API)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)
        
        coords = None
        confidence = 0.0
        stable_label = "no_gesture"
        top3_info = []
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            
            # Draw landmarks only on the DISPLAY frame
            for lm in hand_landmarks:
                lx, ly = int(lm.x * w), int(lm.y * h)
                cv2.circle(display_frame, (lx, ly), 3, (0, 255, 0), -1)
            
            idx_tip = hand_landmarks[8]
            coords = (idx_tip.x, idx_tip.y)
            
            # HYBRID LOGIC: Get Landmark Finger States
            f = get_finger_states(hand_landmarks)
            num_up = sum([f['index'], f['middle'], f['ring'], f['pinky']])
            
            # Determine Gesture Source
            logic_source = "Landmark"
            if f['index'] and not f['middle'] and not f['ring'] and not f['pinky']:
                # ONLY index finger is up
                stable_label = "move_cursor"
                confidence = 1.0 # Landmark logic is definitive
            elif f['index'] and f['middle'] and not f['ring'] and not f['pinky']:
                # Index and Middle are up
                stable_label = "left_click"
                confidence = 1.0
            elif not f['index'] and not f['middle'] and not f['ring'] and not f['pinky']:
                # All fingers down (Fist)
                stable_label = "drag"
                confidence = 1.0
            else:
                # Use CNN for potential auxiliary gestures (Volume Up/Down)
                logic_source = "CNN (Biased)"
                # 2. Extract bounding box from CLEAN frame for CNN
                x_px = [int(lm.x * w) for lm in hand_landmarks]
                y_px = [int(lm.y * h) for lm in hand_landmarks]
                x1, x2 = max(0, min(x_px) - MARGIN), min(w, max(x_px) + MARGIN)
                y1, y2 = max(0, min(y_px) - MARGIN), min(h, max(y_px) + MARGIN)
                
                hand_crop = frame[y1:y2, x1:x2]
                if hand_crop.size > 0:
                    cv2.imshow("Hand Preview (Clean)", cv2.resize(hand_crop, (256, 256)))
                    hand_crop_rgb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(hand_crop_rgb)
                    input_tensor = val_transform(pil_img).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probs = F.softmax(outputs, dim=1)
                        top_probs, top_idxs = torch.topk(probs, 3)
                        top3_info = [(CLASSES[idx], p.item()) for p, idx in zip(top_probs[0], top_idxs[0])]
                        conf, pred_idx = torch.max(probs, 1)
                    
                    stable_label = CLASSES[pred_idx.item()]
                    confidence = conf.item()
                else:
                    stable_label = "no_gesture"
                    confidence = 0.0
            
            prediction_buffer.append(stable_label)
        else:
            prediction_buffer.append("no_gesture")
            release_drag()
            current_action = "no_gesture"
            stable_label = "no_gesture"
            confidence = 0.0
            logic_source = "None"
        
        # 3. Action Execution
        # Smooth the label
        if prediction_buffer:
            stable_label = max(set(prediction_buffer), key=prediction_buffer.count)
        
        # Continuous: Move or Drag
        if coords:
            perform_action(stable_label, confidence, coords=coords, threshold=CONFIDENCE_THRESHOLD)
        
        # One-Shot: Clicks/Presses (with Cooldown)
        current_time = time.time()
        if current_time - last_action_time > COOLDOWN_TIME:
            if confidence > CONFIDENCE_THRESHOLD:
                if stable_label != current_action:
                    # Execute one-shot
                    if stable_label in ['left_click', 'volume_up', 'volume_down']:
                        perform_action(stable_label, confidence, threshold=CONFIDENCE_THRESHOLD)
                        last_action_time = current_time
                    current_action = stable_label
            else:
                current_action = "no_gesture"
        
        # UI Information
        disp_color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 0, 255)
        cv2.putText(display_frame, f"Source: {logic_source}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Gesture: {stable_label} ({confidence:.2f})", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, disp_color, 2)
        
        # Top 3 (only if CNN was used)
        if logic_source == "CNN (Biased)":
            y_offset = 90
            cv2.putText(display_frame, "CNN Probabilities:", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            for i, (lbl, prob) in enumerate(top3_info):
                cv2.putText(display_frame, f"{i+1}. {lbl}: {prob:.2f}", (20, y_offset + 20 + i*15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow("Vision Virtual Mouse - TRACKING ACTIVE", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    release_drag()

if __name__ == "__main__":
    import os
    main()
