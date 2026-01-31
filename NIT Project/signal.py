#!/usr/bin/env python3
"""
Car cabin/engine fire & smoke detector + alarm + SMS alert to owner.
Designed for Raspberry Pi / Linux devices with a camera.

Tune thresholds and min_area for your camera & lighting.
"""

import cv2
import numpy as np
import time
import os
import argparse
from datetime import datetime

# Twilio SMS support
try:
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except Exception:
    TWILIO_AVAILABLE = False

# Optional GPIO buzzer (Raspberry Pi)
USE_GPIO_BUZZER = False
try:
    if USE_GPIO_BUZZER:
        import RPi.GPIO as GPIO
        GPIO.setmode(GPIO.BCM)
        BUZZER_PIN = 18
        GPIO.setup(BUZZER_PIN, GPIO.OUT)
except Exception:
    USE_GPIO_BUZZER = False

# -------------- CONFIG --------------
VEHICLE_ID = "CAR_001"
OWNER_PHONE = "+911234567890"             # <-- owner phone
TWILIO_ACCOUNT_SID = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
TWILIO_AUTH_TOKEN  = "your_auth_token"
TWILIO_FROM_NUMBER = "+15556667777"       # <-- Twilio number
ALERT_COOLDOWN = 60.0                     # seconds between SMSs
SNAPSHOT_FOLDER = "snapshots"
MIN_AREA = 1200                            # tune to reduce false positives
PERSIST_FRAMES = 3                         # require N frames for persistence
SHOW_GUI = False                           # set True for debugging with display
# ------------------------------------

if not os.path.exists(SNAPSHOT_FOLDER):
    os.makedirs(SNAPSHOT_FOLDER, exist_ok=True)

twilio_client = None
if TWILIO_AVAILABLE:
    try:
        twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    except Exception:
    twilio_client = None

def alarm_beep(duration_ms=400):
    """Sound an alarm. Uses GPIO if available, otherwise system beep fallback."""
    if USE_GPIO_BUZZER:
        # simple pulse
        try:
            GPIO.output(BUZZER_PIN, GPIO.HIGH)
            time.sleep(duration_ms/1000.0)
            GPIO.output(BUZZER_PIN, GPIO.LOW)
            return
        except Exception:
            pass
    # fallback: print bell (may or may not beep on device)
    print("\a", end="", flush=True)

def send_sms_via_twilio(to_number, body):
    if not twilio_client:
        print("Twilio client not configured; cannot send SMS.")
        return False
    try:
        message = twilio_client.messages.create(
            body=body,
            from_=TWILIO_FROM_NUMBER,
            to=to_number
        )
        print("Twilio SMS sent, sid:", message.sid)
        return True
    except Exception as e:
        print("Twilio send error:", e)
        return False

def save_snapshot(frame, prefix="alert"):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    name = f"{prefix}_{VEHICLE_ID}_{ts}.jpg"
    path = os.path.join(SNAPSHOT_FOLDER, name)
    cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return path

# ---------- detection heuristics ----------
def moving_mask(prev_gray, gray, ksize=5, thresh=15):
    diff = cv2.absdiff(prev_gray, gray)
    blur = cv2.GaussianBlur(diff, (ksize, ksize), 0)
    _, th = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    th = cv2.dilate(th, np.ones((3,3), np.uint8), iterations=1)
    return th

def area_filter(mask, min_area=MIN_AREA):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            boxes.append(cv2.boundingRect(c))
    return boxes

def fire_mask_bgr(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0,  80, 150])
    upper1 = np.array([25, 255, 255])   # red/orange/yellow
    mask = cv2.inRange(hsv, lower1, upper1)
    v = hsv[:,:,2]
    bright = cv2.threshold(v, 140, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.bitwise_and(mask, bright)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)
    return mask

def smoke_mask_bgr(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s = hsv[:,:,1]
    v = hsv[:,:,2]
    low_sat = cv2.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)[1]   # S low
    mid_val = cv2.threshold(v, 100, 255, cv2.THRESH_BINARY)[1]      # V mid-high
    mask = cv2.bitwise_and(low_sat, mid_val)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=2)
    return mask

# ----------------- main -----------------
def main(source=0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Could not open camera:", source)
        return

    # init prev frame
    ret, frame = cap.read()
    if not ret:
        print("Camera returned no frames.")
        return
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    last_alert_time = 0
    fire_persistence = 0
    smoke_persistence = 0

    print("Monitoring started. Press Ctrl+C to exit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed; retrying...")
                time.sleep(0.5)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion = moving_mask(prev_gray, gray, ksize=5, thresh=12)
            prev_gray = gray

            fm = fire_mask_bgr(frame)
            fire_move = cv2.bitwise_and(fm, motion)
            fire_boxes = area_filter(fire_move)

            sm = smoke_mask_bgr(frame)
            smoke_move = cv2.bitwise_and(sm, motion)
            smoke_boxes = area_filter(smoke_move, min_area=int(MIN_AREA*1.3))

            # persistence logic
            if len(fire_boxes) > 0:
                fire_persistence += 1
            else:
                fire_persistence = max(0, fire_persistence - 1)

            if len(smoke_boxes) > 0:
                smoke_persistence += 1
            else:
                smoke_persistence = max(0, smoke_persistence - 1)

            # decide event
            event = None
            if fire_persistence >= PERSIST_FRAMES:
                event = "FIRE"
            elif smoke_persistence >= PERSIST_FRAMES:
                event = "SMOKE"

            now = time.time()
            if event is not None and (now - last_alert_time) > ALERT_COOLDOWN:
                # alarm & send alert
                alarm_beep(500)
                snapshot_path = save_snapshot(frame, prefix=event.lower())
                ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%SZ")
                body = f"ALERT: {event} detected in vehicle {VEHICLE_ID} at {ts} UTC."
                body += f" Snapshot saved on device: {snapshot_path}"
                print(body)

                # try sending SMS (Twilio)
                sent = False
                if TWILIO_AVAILABLE and twilio_client:
                    sent = send_sms_via_twilio(OWNER_PHONE, body)

                if not sent:
                    print("SMS not sent (Twilio not configured or failed).")
                    # (Optional) add email fallback here, or send to company server.

                last_alert_time = now
                # reduce persistence so we don't immediately re-alert
                fire_persistence = 0
                smoke_persistence = 0

            # GUI for debugging
            if SHOW_GUI:
                out = frame.copy()
                for (x,y,w,h) in fire_boxes:
                    cv2.rectangle(out, (x,y), (x+w,y+h), (0,0,255), 2)
                    cv2.putText(out, "FIRE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                for (x,y,w,h) in smoke_boxes:
                    cv2.rectangle(out, (x,y), (x+w,y+h), (200,200,200), 2)
                    cv2.putText(out, "SMOKE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
                cv2.imshow("Car Detector", out)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            # tiny sleep to reduce CPU (adjust as needed)
            time.sleep(0.03)

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        cap.release()
        if SHOW_GUI:
            cv2.destroyAllWindows()
        if USE_GPIO_BUZZER:
            try:
                GPIO.cleanup()
            except Exception:
                pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera index or path")
    args = parser.parse_args()
    # convert "0" to int 0 for local camera
    src = int(args.source) if args.source.isdigit() else args.source
  main(source=src)
