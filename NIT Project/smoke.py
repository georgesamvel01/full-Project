import cv2
import numpy as np
import time
import argparse
import sys

# ----------- Alarm helpers -----------
def alarm_beep():
    try:
        # Windows: winsound is built-in
        import winsound
        winsound.Beep(2000, 300)  # 2kHz for 300ms
    except Exception:
        # Cross-platform fallback using simpleaudio if available
        try:
            import numpy as np
            import pygame as pg

            fs = 44100
            t = np.linspace(0, 0.25, int(fs*0.25), False)
            tone = np.sin (2*np.pi*2000*t)  # 2 kHz
            audio = (tone * 32767).astype(np.int16)
            sa.play_buffer(audio, 1, 2, fs)
        except Exception:
            # Last resort: console bell
            print("\a", end="")

# ----------- Utilities -----------
def moving_mask(prev_gray, gray, ksize=5, thresh=15):
    # simple motion mask using frame differencing
    diff = cv2.absdiff(prev_gray, gray)
    blur = cv2.GaussianBlur(diff, (ksize, ksize), 0)
    _, th = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    th = cv2.dilate(th, np.ones((3,3), np.uint8), iterations=1)
    return th

def area_filter(mask, min_area=1500):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            boxes.append(cv2.boundingRect(c))
    return boxes

# ----------- Fire & Smoke heuristics -----------
def fire_mask_bgr(frame):
    """
    Fire is typically high V, medium-high S, Hue in red/orange/yellow.
    We use two HSV ranges to catch both red wraps (low H and high H).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # red/orange/yellow ranges (tuned)
    lower1 = np.array([0,   80, 180])    # red low
    upper1 = np.array([15, 255, 255])
    lower2 = np.array([16,  80, 180])    # orange/yellow
    upper2 = np.array([40, 255, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    # emphasize flicker by requiring local brightness
    v = hsv[:,:,2]
    bright = cv2.threshold(v, 180, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.bitwise_and(mask, bright)

    # clean up noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)
    return mask

def smoke_mask_bgr(frame):
    """
    Smoke tends to be gray/whitish, low saturation, medium/high value,
    and (importantly) moving and expanding.
    This mask is only the chromatic component (low S, mid-high V).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s = hsv[:,:,1]
    v = hsv[:,:,2]

    low_sat = cv2.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)[1]   # S < ~60
    high_val = cv2.threshold(v, 90, 255, cv2.THRESH_BINARY)[1]      # V > ~90

    mask = cv2.bitwise_and(low_sat, high_val)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=2)
    return mask

# ----------- Main loop -----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index or video path (default: 0)")
    ap.add_argument("--min_area", type=int, default=1500, help="min contour area")
    ap.add_argument("--cooldown", type=float, default=2.0, help="alarm cooldown seconds")
    ap.add_argument("--show_masks", action="store_true", help="debug: show fire/smoke masks")
    args = ap.parse_args()

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: could not open source:", args.source)
        sys.exit(1)

    # for motion
    ret, frame = cap.read()
    if not ret:
        print("Error: no frames")
        sys.exit(1)
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    last_alarm_t = 0
    fire_persistence = 0
    smoke_persistence = 0
    need_frames = 3  # require N consecutive frames to reduce false alarms

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # prepare motion mask
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion = moving_mask(prev_gray, gray, ksize=5, thresh=15)
        prev_gray = gray

        # fire detection
        fm = fire_mask_bgr(frame)
        fire_move = cv2.bitwise_and(fm, motion)  # moving fire pixels
        fire_boxes = area_filter(fire_move, min_area=args.min_area)

        # smoke detection
        sm = smoke_mask_bgr(frame)
        smoke_move = cv2.bitwise_and(sm, motion)
        smoke_boxes = area_filter(smoke_move, min_area=args.min_area*1.2)

        # persistency logic
        if len(fire_boxes) > 0:
            fire_persistence += 1
        else:
            fire_persistence = 0

        if len(smoke_boxes) > 0:
            smoke_persistence += 1
        else:
            smoke_persistence = 0

        # draw boxes & labels
        out = frame.copy()
        for (x,y,w,h) in fire_boxes:
            cv2.rectangle(out, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.putText(out, "FIRE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        for (x,y,w,h) in smoke_boxes:
            cv2.rectangle(out, (x,y), (x+w,y+h), (200,200,200), 2)
            cv2.putText(out, "SMOKE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        # status line
        status = []
        if fire_persistence >= need_frames:
            status.append("FIRE")
        if smoke_persistence >= need_frames:
            status.append("SMOKE")
        status_text = " | ".join(status) if status else "Monitoring..."
        cv2.putText(out, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        # alarm with cooldown
        now = time.time()
        if (fire_persistence >= need_frames or smoke_persistence >= need_frames) and (now - last_alarm_t > args.cooldown):
            alarm_beep()
            last_alarm_t = now

        # show
        cv2.imshow("Fire/Smoke Detection", out)
        if args.show_masks:
            cv2.imshow("Fire Mask (moving)", fire_move)
            cv2.imshow("Smoke Mask (moving)", smoke_move)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
