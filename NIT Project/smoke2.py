import cv2
import numpy as np
import time
import argparse
import sys

# ----------- Alarm helpers -----------
def alarm_beep():
    try:
        import winsound
        winsound.Beep(2000, 300)  # Windows
    except Exception:
        try:
            import simpleaudio as sa
            fs = 44100
            t = np.linspace(0, 0.25, int(fs*0.25), False)
            tone = np.sin(2*np.pi*2000*t)
            audio = (tone * 32767).astype(np.int16)
            sa.play_buffer(audio, 1, 2, fs)
        except Exception:
            print("\a", end="")  # Console beep fallback

# ----------- Motion mask -----------
def moving_mask(prev_gray, gray, ksize=5, thresh=15):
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

# ----------- Fire detection -----------
def fire_mask_bgr(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # red/orange/yellow ranges
    lower1 = np.array([0, 80, 180])
    upper1 = np.array([15, 255, 255])
    lower2 = np.array([16, 80, 180])
    upper2 = np.array([40, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    # ensure high brightness
    v = hsv[:,:,2]
    bright = cv2.threshold(v, 200, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.bitwise_and(mask, bright)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)
    return mask

# ----------- Smoke detection -----------
def smoke_mask_bgr(frame, motion_mask):
    """
    Smoke = low saturation + mid/high brightness + moving + spreading.
    Prevents false detection of empty space.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s = hsv[:,:,1]
    v = hsv[:,:,2]

    # Chromatic rules
    low_sat = cv2.threshold(s, 60, 255, cv2.THRESH_BINARY_INV)[1]   # low saturation
    high_val = cv2.threshold(v, 120, 255, cv2.THRESH_BINARY)[1]     # mid-high brightness

    mask = cv2.bitwise_and(low_sat, high_val)

    # Motion requirement → smoke must move
    mask = cv2.bitwise_and(mask, motion_mask)

    # Clean-up
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=2)

    return mask

# ----------- Main Loop -----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="Camera index or video path (default=0)")
    ap.add_argument("--min_area", type=int, default=1500, help="Minimum contour area")
    ap.add_argument("--cooldown", type=float, default=3.0, help="Alarm cooldown (seconds)")
    ap.add_argument("--show_masks", action="store_true", help="Debug: show fire/smoke masks")
    args = ap.parse_args()

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Error: could not open source:", args.source)
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print("Error: no frames")
        sys.exit(1)
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    last_alarm_t = 0
    fire_persistence = 0
    smoke_persistence = 0
    need_frames = 5  # require consecutive frames for accuracy

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion = moving_mask(prev_gray, gray)
        prev_gray = gray

        # Fire
        fm = fire_mask_bgr(frame)
        fire_move = cv2.bitwise_and(fm, motion)
        fire_boxes = area_filter(fire_move, args.min_area)

        # Smoke (fixed)
        sm = smoke_mask_bgr(frame, motion)
        smoke_boxes = area_filter(sm, int(args.min_area*1.5))

        # Persistence
        fire_persistence = fire_persistence+1 if fire_boxes else 0
        smoke_persistence = smoke_persistence+1 if smoke_boxes else 0

        out = frame.copy()
        for (x,y,w,h) in fire_boxes:
            cv2.rectangle(out, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.putText(out, "FIRE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        for (x,y,w,h) in smoke_boxes:
            cv2.rectangle(out, (x,y), (x+w,y+h), (200,200,200), 2)
            cv2.putText(out, "SMOKE", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        status = []
        if fire_persistence >= need_frames:
            status.append("🔥 FIRE")
        if smoke_persistence >= need_frames:
            status.append("💨 SMOKE")
        status_text = " | ".join(status) if status else "Monitoring..."
        cv2.putText(out, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        now = time.time()
        if (fire_persistence >= need_frames or smoke_persistence >= need_frames) and (now - last_alarm_t > args.cooldown):
            alarm_beep()
            last_alarm_t = now

        cv2.imshow("Fire & Smoke Detection", out)
        if args.show_masks:
            cv2.imshow("Fire Mask", fire_move)
            cv2.imshow("Smoke Mask", sm)

        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord('q')]:  # Esc or q
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
