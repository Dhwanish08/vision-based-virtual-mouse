import os
import shutil
import random
from PIL import Image
import glob
from collections import defaultdict

# Configuration
SOURCE_DIRS = [
    r'c:\SEM 6\DL\Project\archive(1)\leapGestRecog',
    r'c:\SEM 6\DL\Project\archive(2)\train\train'
]
TARGET_BASE = r'c:\SEM 6\DL\Project\project_dataset'
PROCESSED_DATA = os.path.join(TARGET_BASE, 'processed_data')
REPORTS_DIR = os.path.join(TARGET_BASE, 'reports')
IMG_SIZE = (128, 128)
SPLIT_RATIO = {'train': 0.8, 'val': 0.1, 'test': 0.1}

# Mapping definition
# Target classes: move_cursor, left_click, drag, volume_up, volume_down, no_gesture
CLASS_MAPPING = {
    # LeapGestRecog (Archive 1)
    '01_palm': 'move_cursor',
    '08_palm_moved': 'move_cursor',
    '06_index': 'left_click',
    '07_ok': 'left_click',
    '03_fist': 'drag',
    '04_fist_moved': 'drag',
    '02_l': 'drag',
    '05_thumb': 'volume_up',
    '10_down': 'volume_down',
    '09_c': 'no_gesture',
    
    # Archive 2
    'Stop Gesture_new': 'move_cursor',
    'Left Swipe_new': 'move_cursor',
    'Right Swipe_new': 'move_cursor',
    'Thumbs Up_new': 'volume_up',
    'Thumbs Down_new': 'volume_down',
    'Stop_new': 'move_cursor',
    'Left_Swipe_new': 'move_cursor',
    'Right_Swipe_new': 'move_cursor',
    'Thumbs_Up_new': 'volume_up',
    'Thumbs_Down_new': 'volume_down',
}

def setup_dirs():
    if os.path.exists(PROCESSED_DATA):
        shutil.rmtree(PROCESSED_DATA)
    for split in SPLIT_RATIO.keys():
        for target_class in set(CLASS_MAPPING.values()):
            os.makedirs(os.path.join(PROCESSED_DATA, split, target_class), exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

def get_files_archive1(base_path):
    files_by_class = defaultdict(list)
    # archive(1)/leapGestRecog/<subject>/<class>/<file>
    for subject_dir in os.listdir(base_path):
        subj_path = os.path.join(base_path, subject_dir)
        if not os.path.isdir(subj_path): continue
        for class_dir in os.listdir(subj_path):
            if class_dir == 'leapGestRecog': continue # Nesting issue in some versions
            actual_class = class_dir # e.g., '01_palm'
            if actual_class in CLASS_MAPPING:
                target_class = CLASS_MAPPING[actual_class]
                class_path = os.path.join(subj_path, class_dir)
                for f in os.listdir(class_path):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        files_by_class[target_class].append(os.path.join(class_path, f))
    return files_by_class

def get_files_archive2(base_path):
    files_by_class = defaultdict(list)
    # archive(2)/train/train/<gesture_folder>/<file>
    for gesture_folder in os.listdir(base_path):
        # Infer class from folder name
        matched_class = None
        for key in CLASS_MAPPING.keys():
            if key in gesture_folder:
                matched_class = CLASS_MAPPING[key]
                break
        
        if matched_class:
            folder_path = os.path.join(base_path, gesture_folder)
            for f in os.listdir(folder_path):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    files_by_class[matched_class].append(os.path.join(folder_path, f))
    return files_by_class

def process_and_save(file_path, target_path):
    try:
        with Image.open(file_path) as img:
            img = img.convert('RGB')
            img = img.resize(IMG_SIZE, Image.LANCZOS)
            img.save(target_path, 'JPEG', quality=90)
            return True
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False

def main():
    print("Setting up directories...")
    setup_dirs()
    
    all_files = defaultdict(list)
    
    print("Scanning Archive 1...")
    a1_files = get_files_archive1(SOURCE_DIRS[0])
    for k, v in a1_files.items(): all_files[k].extend(v)
    
    print("Scanning Archive 2...")
    a2_files = get_files_archive2(SOURCE_DIRS[1])
    for k, v in a2_files.items(): all_files[k].extend(v)
    
    report_data = {
        'total_found': sum(len(v) for v in all_files.values()),
        'class_counts': {k: len(v) for k, v in all_files.items()},
        'usable_count': 0,
        'split_counts': defaultdict(int),
        'skipped': []
    }
    
    print(f"Total files found: {report_data['total_found']}")
    
    for target_class, files in all_files.items():
        print(f"Processing class: {target_class} ({len(files)} files)")
        random.shuffle(files)
        
        n = len(files)
        n_train = int(n * SPLIT_RATIO['train'])
        n_val = int(n * SPLIT_RATIO['val'])
        
        splits = {
            'train': files[:n_train],
            'val': files[n_train:n_train + n_val],
            'test': files[n_train + n_val:]
        }
        
        for split_name, split_files in splits.items():
            for i, f in enumerate(split_files):
                dest_name = f"{target_class}_{split_name}_{i}.jpg"
                dest_path = os.path.join(PROCESSED_DATA, split_name, target_class, dest_name)
                if process_and_save(f, dest_path):
                    report_data['usable_count'] += 1
                    report_data['split_counts'][split_name] += 1
                else:
                    report_data['skipped'].append(f)
                    
    # Generate report
    with open(os.path.join(REPORTS_DIR, 'dataset_summary.txt'), 'w') as f:
        f.write("Vision-Based Virtual Mouse Dataset Summary Report\n")
        f.write("===============================================\n\n")
        f.write(f"Total images found: {report_data['total_found']}\n")
        f.write(f"Total usable images: {report_data['usable_count']}\n")
        f.write(f"Total skipped images: {len(report_data['skipped'])}\n\n")
        
        f.write("Images per Final Class:\n")
        for cls, count in report_data['class_counts'].items():
            f.write(f"- {cls}: {count}\n")
        f.write("\n")
        
        f.write("Train/Val/Test Counts:\n")
        for split, count in report_data['split_counts'].items():
            f.write(f"- {split}: {count}\n")
        f.write("\n")
        
        f.write("Assumptions:\n")
        f.write("- Palm gestures mapped to move_cursor.\n")
        f.write("- Index/OK gestures mapped to left_click.\n")
        f.write("- Fist/L gestures mapped to drag.\n")
        f.write("- Thumbs Up mapped to volume_up.\n")
        f.write("- Down/Thumbs Down mapped to volume_down.\n")
        f.write("- C gesture mapped to no_gesture.\n")
        
    with open(os.path.join(REPORTS_DIR, 'class_mapping.txt'), 'w') as f:
        f.write("Source-to-Target Class Mapping\n")
        f.write("==============================\n")
        for src, tgt in CLASS_MAPPING.items():
            f.write(f"{src} -> {tgt}\n")

    print("Done! Reports generated in project_dataset/reports/")

if __name__ == "__main__":
    main()
