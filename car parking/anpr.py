# anpr.py
import cv2
import numpy as np
import pytesseract
from config import TESSERACT_CMD
import re

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

def preprocess_plate(img):
    # convert to grayscale and threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # bilateral filter to reduce noise but keep edges
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, th = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

def ocr_plate(img):
    # Use pytesseract to read alphanumeric characters
    config = '-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- --psm 7'
    text = pytesseract.image_to_string(img, config=config)
    # clean up text
    text = re.sub(r'[^A-Z0-9\-]', '', text.upper())
    return text

def detect_plate(frame):
    """
    Simple contour-based plate localization.
    Returns plate_text or None, and bounding box if found.
    """
    img = frame.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Edge detection
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(blur, 30, 200)

    # Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]
    plate_candidate = None
    x = y = w = h = 0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            plate_candidate = frame[y:y+h, x:x+w]
            if w < 50 or h < 15:
                plate_candidate = None
                continue
            break

    if plate_candidate is None:
        # fallback: try sliding window / full-frame OCR (less accurate)
        small = cv2.resize(gray, (0,0), fx=0.7, fy=0.7)
        text = ocr_plate(small)
        if len(text) >= 4:
            return text, None
        return None, None

    processed = preprocess_plate(plate_candidate)
    text = ocr_plate(processed)
    if text and len(text) >= 4:
        return text, (x, y, w, h)
    else:
        # maybe try OCR on color plate candidate
        text = ocr_plate(cv2.cvtColor(plate_candidate, cv2.COLOR_BGR2GRAY))
        if text and len(text) >=4:
            return text, (x,y,w,h)
    return None, (x, y, w, h)
