import cv2

def scan_cameras(max_tested=4):
    print("Scanning for connected camera devices...")
    found = []
    for i in range(max_tested):
        # Use CAP_DSHOW on Windows for fast opening without FFMPEG warnings
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"  [+] Camera index {i}: Available ({w}x{h})")
                found.append(i)
            cap.release()
    if not found:
        print("  [-] No camera devices found.")
    else:
        print(f"\nFound {len(found)} active camera(s): {found}")
    return found

if __name__ == "__main__":
    scan_cameras()
