import os
import sys
import argparse
import time
from pathlib import Path
from collections import deque
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import pyautogui
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Add src to path
sys.path.append(str(Path(__file__).resolve().parent))
from utils import (
    get_model,
    get_transforms,
    release_drag,
    CLASSES,
    get_palm_scale,
    get_finger_states,
    get_pinch_metrics,
    get_hand_bbox,
    crop_hand_for_cnn,
    SmoothCursor,
    sound,
    SCREEN_W,
    SCREEN_H
)

# Configuration & Paths
BASE_DIR = Path(__file__).resolve().parent.parent
GESTURE_MODEL_PATH = str(BASE_DIR / 'models' / 'gesture_model.pth')
HAND_LANDMARKER_PATH = str(BASE_DIR / 'models' / 'hand_landmarker.task')

# Interaction Tuning Constants
MARGIN_X = 0.14               # 14% frame margin for comfortable screen reach
MARGIN_Y = 0.14               # 14% frame margin
PINCH_THRESHOLD = 0.26        # Normalized distance for pinch trigger (< 0.26 is a touch)
PINCH_PRE_LOCK = 0.35         # Distance threshold to lock cursor anchor and prevent drift
DRAG_HOLD_DELAY = 0.35        # Seconds holding pinch/fist before triggering drag mode
DOUBLE_CLICK_WINDOW = 0.42    # Maximum seconds between two pinches for a double-click
DOUBLE_CLICK_RADIUS = 35      # Maximum pixel movement between clicks for a double-click
VOLUME_COOLDOWN = 0.18        # Seconds between volume adjustments while holding gesture
SCROLL_DEADZONE = 0.035       # Vertical displacement deadzone for rate-based autoscroll
DRAG_DEBOUNCE_FRAMES = 4      # Frames of lost contact before releasing a drag


def parse_args():
    parser = argparse.ArgumentParser(description="Vision-Based Virtual Mouse (Academic Demo Edition)")
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera index (e.g. 0, 1) or network stream URL (e.g. http://192.168.1.5:8080/video)"
    )
    return parser.parse_args()


def open_camera(camera_source):
    """Opens webcam using DirectShow on Windows for instant startup, or URL stream."""
    try:
        source_idx = int(camera_source)
        # Use CAP_DSHOW on Windows for fast startup and low latency
        cap = cv2.VideoCapture(source_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source_idx)
    except ValueError:
        source_idx = camera_source
        cap = cv2.VideoCapture(source_idx)
    return cap, source_idx


def draw_hud(display_frame, w, h, status_label, status_color, current_fps,
             cnn_pred, cnn_thumb, is_paused, is_dragging, is_anchored,
             volume_level=None, scroll_dy=0.0):
    """Renders a modern, high-contrast, informative HUD for project presentation."""
    # 1. Top status bar
    cv2.rectangle(display_frame, (0, 0), (w, 52), (20, 20, 20), -1)
    cv2.line(display_frame, (0, 52), (w, 52), (60, 60, 60), 1)

    # Status indicator pill
    pill_w = 340
    cv2.rectangle(display_frame, (10, 8), (10 + pill_w, 44), (35, 35, 35), -1)
    cv2.circle(display_frame, (25, 26), 7, status_color, -1)
    cv2.circle(display_frame, (25, 26), 9, (255, 255, 255), 1)

    disp_text = "PAUSED (PRESS 'C')" if is_paused else status_label
    disp_color = (120, 120, 255) if is_paused else status_color
    cv2.putText(display_frame, disp_text, (42, 33),
                cv2.FONT_HERSHEY_DUPLEX, 0.62, disp_color, 2, cv2.LINE_AA)

    # Anchored / Dragging badges
    if is_anchored and not is_dragging and not is_paused:
        cv2.rectangle(display_frame, (pill_w + 20, 12), (pill_w + 145, 40), (0, 140, 200), -1)
        cv2.putText(display_frame, "ANCHORED", (pill_w + 30, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    elif is_dragging and not is_paused:
        cv2.rectangle(display_frame, (pill_w + 20, 12), (pill_w + 145, 40), (0, 120, 255), -1)
        cv2.putText(display_frame, "DRAGGING", (pill_w + 30, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # FPS counter
    cv2.putText(display_frame, f"FPS: {current_fps:.1f}", (w - 110, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # 2. CNN Prediction & Thumbnail Box (Top-Right)
    if cnn_thumb is not None:
        th_w, th_h = 100, 100
        thumb_resized = cv2.resize(cnn_thumb, (th_w, th_h))
        x_off = w - th_w - 12
        y_off = 62
        # Border box
        cv2.rectangle(display_frame, (x_off - 2, y_off - 2), (x_off + th_w + 2, y_off + th_h + 2), (70, 70, 70), 1)
        display_frame[y_off:y_off + th_h, x_off:x_off + th_w] = thumb_resized
        cv2.putText(display_frame, "CNN Crop", (x_off + 4, y_off + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)

        if cnn_pred:
            cls_name, conf = cnn_pred
            pred_label = f"CNN: {cls_name}"
            conf_label = f"Conf: {conf * 100:.1f}%"
            cv2.rectangle(display_frame, (x_off - 120, y_off), (x_off - 8, y_off + 45), (25, 25, 25), -1)
            cv2.rectangle(display_frame, (x_off - 120, y_off), (x_off - 8, y_off + 45), (60, 60, 60), 1)
            cv2.putText(display_frame, pred_label, (x_off - 115, y_off + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)
            cv2.putText(display_frame, conf_label, (x_off - 115, y_off + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    # 3. Volume HUD Bar (Active when volume gesture is triggered)
    if volume_level is not None:
        bar_x = 20
        bar_y = h // 2 - 80
        bar_w = 24
        bar_h = 160
        cv2.rectangle(display_frame, (bar_x - 4, bar_y - 25), (bar_x + bar_w + 4, bar_y + bar_h + 10), (25, 25, 25), -1)
        cv2.rectangle(display_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), 1)
        fill_h = int(bar_h * (volume_level / 100.0))
        fill_color = (0, 255, 120) if volume_level >= 50 else (0, 200, 255)
        cv2.rectangle(display_frame, (bar_x + 1, bar_y + bar_h - fill_h), (bar_x + bar_w - 1, bar_y + bar_h), fill_color, -1)
        cv2.putText(display_frame, "VOL", (bar_x - 2, bar_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(display_frame, f"{int(volume_level)}%", (bar_x - 4, bar_y + bar_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, fill_color, 1, cv2.LINE_AA)

    # 4. Scroll Joystick HUD (Active when scrolling)
    if abs(scroll_dy) > 0.005:
        center_y = h // 2
        joy_x = 35
        cv2.line(display_frame, (joy_x, center_y - 60), (joy_x, center_y + 60), (90, 90, 90), 2)
        cv2.circle(display_frame, (joy_x, center_y), 5, (160, 160, 160), -1)
        indicator_y = int(np.clip(center_y + scroll_dy * 400, center_y - 60, center_y + 60))
        direction_color = (0, 220, 255) if scroll_dy < 0 else (255, 180, 0)
        cv2.circle(display_frame, (joy_x, indicator_y), 8, direction_color, -1)
        cv2.putText(display_frame, "SCROLL", (joy_x - 18, center_y - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, direction_color, 1, cv2.LINE_AA)

    # 5. Bottom Instructions Bar
    cv2.rectangle(display_frame, (0, h - 34), (w, h), (18, 18, 18), -1)
    cv2.line(display_frame, (0, h - 34), (w, h - 34), (50, 50, 50), 1)
    guide_text = "Point: Move | Quick Pinch: Click/Double-Click | Hold Pinch/Fist: Drag | Thumbs Up/Down: Volume | 'c': Pause | 'q': Quit"
    cv2.putText(display_frame, guide_text, (12, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (190, 190, 190), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Virtual Mouse] Initializing inference on: {device}")

    # 1. Initialize MobileNetV2 Gesture CNN
    num_classes = len(CLASSES)
    model = get_model(num_classes, pretrained=False).to(device)
    has_cnn = False
    if os.path.exists(GESTURE_MODEL_PATH):
        try:
            model.load_state_dict(torch.load(GESTURE_MODEL_PATH, map_location=device))
            model.eval()
            has_cnn = True
            print(f"[Virtual Mouse] Loaded MobileNetV2 CNN weights: {GESTURE_MODEL_PATH}")
        except Exception as e:
            print(f"[Virtual Mouse] Warning: Could not load gesture model: {e}")
    else:
        print(f"[Virtual Mouse] Notice: Model weights not found at {GESTURE_MODEL_PATH}")

    _, val_transform = get_transforms()

    # 2. Initialize MediaPipe Hand Landmarker (VIDEO Mode for temporal tracking)
    if not os.path.exists(HAND_LANDMARKER_PATH):
        print(f"[Virtual Mouse] Error: MediaPipe task model not found at {HAND_LANDMARKER_PATH}")
        return

    base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50
    )
    detector = vision.HandLandmarker.create_from_options(options)

    # 3. Setup Camera
    cap, active_source = open_camera(args.camera)
    if not cap.isOpened():
        print(f"[Virtual Mouse] Error: Could not open camera source '{active_source}'.")
        print("Tip: Run `python src/list_cameras.py` to view available camera indices.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 4. State Variables & Controllers
    cursor = SmoothCursor(min_cutoff=1.1, beta=0.035)

    is_paused = False
    is_pinching = False
    pinch_start_time = 0.0
    is_dragging = False
    drag_release_counter = 0

    last_click_time = 0.0
    last_click_pos = (0, 0)
    last_right_click_time = 0.0
    last_volume_action_time = 0.0

    scroll_anchor_y = None
    curr_scroll_dy = 0.0

    simulated_volume = 50.0   # Visual volume indicator for HUD
    volume_display_timer = 0.0

    last_cnn_check_time = 0.0
    cnn_pred = None
    cnn_thumb = None

    fps_history = deque(maxlen=20)
    prev_time = time.time()
    last_timestamp_ms = 0

    print("=" * 65)
    print(" VISION-BASED VIRTUAL MOUSE (ACADEMIC SUBMISSION ENGINE)")
    print("=" * 65)
    print(" Core Functionalities:")
    print("  1. FILE / FOLDER INTERACTION:")
    print("     - Hover over file/folder and QUICK PINCH index + thumb: Single Click")
    print("     - QUICK PINCH TWICE in succession: DOUBLE-CLICK (Opens File/Folder!)")
    print("     - PINCH Middle + Thumb: Right-Click (Opens Context Menu)")
    print("  2. DRAG AND DROP:")
    print("     - PINCH & HOLD (> 0.35s) OR CLOSE FIST: Picks up file/window")
    print("     - Move hand across screen: Drags item smoothly")
    print("     - OPEN HAND: Drops file/window cleanly (with anti-flicker debounce)")
    print("  3. VOLUME ADJUSTMENT:")
    print("     - THUMBS UP: Ramps System Volume UP [+]")
    print("     - THUMBS DOWN: Ramps System Volume DOWN [-]")
    print("  4. SCROLLING:")
    print("     - TWO FINGERS UP (Index + Middle): Continuous joystick autoscroll")
    print("  5. CONTROLS:")
    print("     - Press 'c' or 'Space': Toggle Pause / Standby (Clutch)")
    print("     - Press 's': Toggle Audio Click Sounds On/Off")
    print("     - Press 'q': Quit safely")
    print("=" * 65)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[Virtual Mouse] Failed to capture camera frame. Exiting.")
            break

        # Horizontal mirror so movement matches natural hand motion
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        display_frame = frame.copy()

        curr_time = time.time()
        fps_history.append(1.0 / max(1e-5, (curr_time - prev_time)))
        prev_time = curr_time
        current_fps = sum(fps_history) / len(fps_history)

        # Monotonically increasing timestamp for MediaPipe Video mode
        timestamp_ms = int(curr_time * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        # Active boundary box visualization
        bx1, by1 = int(MARGIN_X * w), int(MARGIN_Y * h)
        bx2, by2 = int((1.0 - MARGIN_X) * w), int((1.0 - MARGIN_Y) * h)
        cv2.rectangle(display_frame, (bx1, by1), (bx2, by2), (60, 60, 60), 1, cv2.LINE_AA)

        # MediaPipe Video Tracking
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)

        status_label = "Idle - No Hand"
        status_color = (130, 130, 130)
        curr_scroll_dy = 0.0

        if detection_result.hand_landmarks and not is_paused:
            landmarks = detection_result.hand_landmarks[0]

            idx_tip = landmarks[8]
            mid_tip = landmarks[12]
            thumb_tip = landmarks[4]
            thumb_mcp = landmarks[2]

            idx_px = (int(idx_tip.x * w), int(idx_tip.y * h))
            mid_px = (int(mid_tip.x * w), int(mid_tip.y * h))
            thumb_px = (int(thumb_tip.x * w), int(thumb_tip.y * h))

            finger_states = get_finger_states(landmarks)
            pinches = get_pinch_metrics(landmarks)
            idx_pinch = pinches['index_pinch']
            mid_pinch = pinches['middle_pinch']

            # Run MobileNetV2 CNN inference on cropped hand periodically (every 0.1s)
            if has_cnn and (curr_time - last_cnn_check_time > 0.10):
                bbox = get_hand_bbox(landmarks, w, h)
                pil_crop = crop_hand_for_cnn(frame, bbox, img_size=128)
                if pil_crop is not None:
                    cnn_thumb = cv2.cvtColor(np.array(pil_crop), cv2.COLOR_RGB2BGR)
                    tensor = val_transform(pil_crop).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = model(tensor)
                        probs = F.softmax(out, dim=1)[0]
                        conf, pred_idx = torch.max(probs, 0)
                        cnn_pred = (CLASSES[pred_idx.item()], conf.item())
                last_cnn_check_time = curr_time

            # Draw hand skeleton points
            for lm in landmarks:
                cv2.circle(display_frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 140), -1)

            # Check if Closed Fist gesture is active (all 4 fingers curled)
            fist_closed = (not finger_states['index'] and not finger_states['middle']
                           and not finger_states['ring'] and not finger_states['pinky'])

            # ==================================================================
            # GESTURE RECOGNITION PIPELINE
            # ==================================================================

            # --- 1. VOLUME CONTROL GESTURES ---
            # Thumbs Up: Thumb extended, other fingers curled, thumb pointing UP
            is_thumbs_up = (finger_states['thumb'] and fist_closed and (thumb_tip.y < thumb_mcp.y - 0.03))
            # Alternative: Thumb + Pinky extended
            is_shaka_up = (finger_states['thumb'] and finger_states['pinky'] and not finger_states['index'] and not finger_states['middle'])

            # Thumbs Down: Thumb extended, other fingers curled, thumb pointing DOWN
            is_thumbs_down = (finger_states['thumb'] and fist_closed and (thumb_tip.y > thumb_mcp.y + 0.03))

            if (is_thumbs_up or is_shaka_up):
                status_label = "Volume Up [+]"
                status_color = (0, 255, 120)
                cv2.circle(display_frame, thumb_px, 14, (0, 255, 120), 2)
                if curr_time - last_volume_action_time > VOLUME_COOLDOWN:
                    pyautogui.press('volumeup')
                    simulated_volume = min(100.0, simulated_volume + 2.0)
                    volume_display_timer = curr_time + 1.2
                    last_volume_action_time = curr_time
                scroll_anchor_y = None
                cursor.reset()

            elif is_thumbs_down:
                status_label = "Volume Down [-]"
                status_color = (0, 180, 255)
                cv2.circle(display_frame, thumb_px, 14, (0, 180, 255), 2)
                if curr_time - last_volume_action_time > VOLUME_COOLDOWN:
                    pyautogui.press('volumedown')
                    simulated_volume = max(0.0, simulated_volume - 2.0)
                    volume_display_timer = curr_time + 1.2
                    last_volume_action_time = curr_time
                scroll_anchor_y = None
                cursor.reset()

            # --- 2. SCROLLING MODE (Two Fingers Extended) ---
            elif (finger_states['index'] and finger_states['middle'] and not finger_states['ring']
                  and idx_pinch > 0.35 and mid_pinch > 0.35):
                status_label = "AutoScroll Mode"
                status_color = (255, 190, 0)
                cv2.line(display_frame, idx_px, mid_px, (255, 190, 0), 2)

                hand_center_y = (idx_tip.y + mid_tip.y) / 2.0
                if scroll_anchor_y is None:
                    scroll_anchor_y = hand_center_y

                curr_scroll_dy = hand_center_y - scroll_anchor_y
                if abs(curr_scroll_dy) > SCROLL_DEADZONE:
                    direction = -1 if curr_scroll_dy > 0 else 1
                    speed = int(abs(curr_scroll_dy) * 1800)
                    pyautogui.scroll(direction * max(10, speed))

                cursor.reset()

            # --- 3. PINCH & CLICK / DOUBLE-CLICK / DRAG ---
            else:
                scroll_anchor_y = None

                # Pre-lock Click Anchor when fingers are closing to touch (prevents drift!)
                if idx_pinch < PINCH_PRE_LOCK and not is_dragging:
                    cursor.anchor()

                # Pinch Active Trigger
                if idx_pinch < PINCH_THRESHOLD or (fist_closed and is_dragging):
                    # Visual feedback for pinch
                    cv2.line(display_frame, idx_px, thumb_px, (0, 255, 0), 2)
                    pinch_center = ((idx_px[0] + thumb_px[0]) // 2, (idx_px[1] + thumb_px[1]) // 2)
                    cv2.circle(display_frame, pinch_center, 8, (0, 255, 0), -1)

                    if not is_pinching:
                        is_pinching = True
                        pinch_start_time = curr_time

                    pinch_duration = curr_time - pinch_start_time

                    # Transition to Drag Mode if held > 0.35s or Fist formed
                    if pinch_duration > DRAG_HOLD_DELAY or (fist_closed and not is_dragging):
                        if not is_dragging:
                            is_dragging = True
                            pyautogui.mouseDown()
                            sound.play_drag_start()
                            cursor.unanchor()

                        status_label = "DRAGGING (Holding Item)"
                        status_color = (0, 140, 255)
                        drag_release_counter = 0

                        # While dragging, move smoothly with the hand
                        norm_x = (idx_tip.x + thumb_tip.x) / 2.0 if not fist_closed else idx_tip.x
                        norm_y = (idx_tip.y + thumb_tip.y) / 2.0 if not fist_closed else idx_tip.y
                        sx, sy = cursor.update(norm_x, norm_y, MARGIN_X, MARGIN_Y, timestamp=curr_time)
                        pyautogui.moveTo(sx, sy)

                    else:
                        status_label = "Pinch (Click Pending)"
                        status_color = (0, 255, 120)

                # Pinch Released
                else:
                    if is_dragging:
                        # Multi-frame debounce: require several frames of release before dropping item
                        drag_release_counter += 1
                        if drag_release_counter >= DRAG_DEBOUNCE_FRAMES:
                            pyautogui.mouseUp()
                            sound.play_drop()
                            is_dragging = False
                            is_pinching = False
                            cursor.unanchor()
                            status_label = "Dropped Item!"
                            status_color = (0, 255, 255)
                    elif is_pinching:
                        # Quick pinch release: SINGLE CLICK or DOUBLE CLICK!
                        pinch_duration = curr_time - pinch_start_time
                        anchor_pos = cursor.get_pos()

                        if pinch_duration < DRAG_HOLD_DELAY:
                            time_since_last = curr_time - last_click_time
                            dist_to_last = np.hypot(anchor_pos[0] - last_click_pos[0],
                                                    anchor_pos[1] - last_click_pos[1])

                            if time_since_last < DOUBLE_CLICK_WINDOW and dist_to_last < DOUBLE_CLICK_RADIUS:
                                # >>> DOUBLE CLICK (OPENS FOLDER / FILE) <<<
                                pyautogui.doubleClick(anchor_pos[0], anchor_pos[1])
                                sound.play_double_click()
                                status_label = "DOUBLE CLICK (OPEN FILE)!"
                                status_color = (50, 255, 50)
                                last_click_time = 0.0  # Reset
                            else:
                                # >>> SINGLE LEFT CLICK <<<
                                pyautogui.click(anchor_pos[0], anchor_pos[1])
                                sound.play_click()
                                status_label = "Left Click!"
                                status_color = (0, 255, 0)
                                last_click_time = curr_time
                                last_click_pos = anchor_pos

                        is_pinching = False
                        cursor.unanchor()

                    # --- 4. RIGHT CLICK (Middle Finger + Thumb Pinch) ---
                    elif mid_pinch < PINCH_THRESHOLD and finger_states['middle']:
                        cv2.line(display_frame, mid_px, thumb_px, (255, 0, 255), 3)
                        if curr_time - last_right_click_time > 0.40:
                            anchor_pos = cursor.get_pos()
                            pyautogui.rightClick(anchor_pos[0], anchor_pos[1])
                            sound.play_click()
                            last_right_click_time = curr_time
                        status_label = "Right Click (Context Menu)"
                        status_color = (255, 0, 255)

                    # --- 5. SMOOTH CURSOR NAVIGATION (Index Pointing) ---
                    elif finger_states['index']:
                        status_label = "Pointing / Moving"
                        status_color = (0, 255, 255)
                        cursor.unanchor()

                        # Visual pointer reticle
                        cv2.circle(display_frame, idx_px, 12, (0, 255, 255), 2)
                        cv2.circle(display_frame, idx_px, 3, (0, 255, 255), -1)

                        sx, sy = cursor.update(idx_tip.x, idx_tip.y, MARGIN_X, MARGIN_Y, timestamp=curr_time)
                        pyautogui.moveTo(sx, sy)

                    # --- 6. HAND RELAXED ---
                    else:
                        status_label = "Hand Relaxed"
                        status_color = (190, 190, 190)
                        cursor.reset()

        else:
            # No hand detected or Paused
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            is_pinching = False
            cursor.reset()
            scroll_anchor_y = None

        # Render HUD
        vol_to_show = simulated_volume if curr_time < volume_display_timer else None
        draw_hud(display_frame, w, h, status_label, status_color, current_fps,
                 cnn_pred, cnn_thumb, is_paused, is_dragging, cursor.is_anchored,
                 volume_level=vol_to_show, scroll_dy=curr_scroll_dy)

        cv2.imshow("Vision Virtual Mouse (Academic Demo)", display_frame)

        # Keyboard shortcuts
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') or key == ord(' '):
            # Toggle Pause / Standby Clutch
            is_paused = not is_paused
            if is_paused:
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                cursor.reset()
            sound.play_toggle()
            print(f"[Virtual Mouse] Status: {'PAUSED (CLUTCH ON)' if is_paused else 'RESUMED (ACTIVE)'}")
        elif key == ord('s'):
            # Toggle audio clicks
            sound.enabled = not sound.enabled
            print(f"[Virtual Mouse] Sound feedback: {'ENABLED' if sound.enabled else 'DISABLED'}")

    cap.release()
    cv2.destroyAllWindows()
    release_drag()
    print("[Virtual Mouse] Virtual Mouse closed safely.")


if __name__ == "__main__":
    main()
