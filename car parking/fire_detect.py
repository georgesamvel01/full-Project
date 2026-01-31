# fire_detect.py
import cv2
import numpy as np
from config import FIRE_HSV_LOW, FIRE_HSV_HIGH, SMOKE_DIFF_THRESHOLD
# Optional ultralytics import for YOLO detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

# If you want to use YOLO model for fire detection, set model path in config and use load_model()
yolo_model = None

def load_yolo_model(model_path):
    global yolo_model
    if YOLO_AVAILABLE:
        yolo_model = YOLO(model_path)
        return True
    return False

def simple_fire_smoke_detect(frame):
    """
    Quick heuristic:
     - Detect bright orange/yellow patches for fire using HSV.
     - Detect low-contrast greyish regions for smoke by checking variance differences.
    Returns: {'fire':bool, 'smoke':bool, 'fire_area_pct':float}
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # fire mask
    low = np.array(FIRE_HSV_LOW, dtype=np.uint8)
    high = np.array(FIRE_HSV_HIGH, dtype=np.uint8)
    mask_fire = cv2.inRange(hsv, low, high)
    fire_area = cv2.countNonZero(mask_fire)
    fire_area_pct = fire_area / (w*h)

    # smoke detection: detect large low-contrast grayish areas
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # blur and detect low gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    grad = np.sqrt(grad_x**2 + grad_y**2)
    low_grad_pct = np.sum(grad < 20) / (w*h)

    fire_detected = fire_area_pct > 0.001  # small fraction; tune for your camera
    smoke_detected = low_grad_pct > SMOKE_DIFF_THRESHOLD

    return {'fire': fire_detected, 'smoke': smoke_detected, 'fire_area_pct': fire_area_pct, 'low_grad_pct': low_grad_pct}

def yolo_fire_detect(frame):
    """
    Use YOLO model to detect 'fire'/'smoke' classes if model is trained.
    Returns detection dict similar to above.
    """
    if yolo_model is None:
        return {'fire': False, 'smoke': False}
    results = yolo_model(frame)[0]
    fire = False
    smoke = False
    for r in results.boxes.cls:
        # depends on training labels: check label name instead
        pass
    # Simple fallback - if any detection, mark fire True
    if len(results.boxes) > 0:
        fire = True
    return {'fire': fire, 'smoke': smoke}
