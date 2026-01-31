# main.py
import cv2
import time
import threading
from config import CAMERA_INDEX, MQ2_ADC_CHANNEL, MQ2_THRESHOLD
from db import init_db, allocate_slot, free_slot_by_plate, get_slots_status
from anpr import detect_plate
from fire_detect import simple_fire_smoke_detect, load_yolo_model, yolo_fire_detect
from hardware import HardwareInterface
from config import YOLO_FIRE_MODEL

# Initialize
init_db()
hw = HardwareInterface()

# Optional: load YOLO if available and model path exists
try:
    load_yolo_model(YOLO_FIRE_MODEL)
    print("YOLO model loaded (if available).")
except Exception as e:
    print("YOLO model not loaded:", e)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError("Camera not available at index {}".format(CAMERA_INDEX))

last_detected_plate = None
plate_lock = threading.Lock()

def process_frame(frame):
    global last_detected_plate
    # 1) Fire/Smoke detection
    fs = simple_fire_smoke_detect(frame)
    if fs['fire'] or fs['smoke']:
        print("[ALERT] Fire or smoke detected:", fs)
        hw.buzz(duration=2)
        # Additional actions: send SMS, email, or trigger sprinkler integration (not implemented)

    # 2) ANPR detection
    plate, bbox = detect_plate(frame)
    if plate:
        with plate_lock:
            if last_detected_plate != plate:
                # If plate not currently parked, allocate slot
                print("Detected plate:", plate)
                # Check if this plate is already in some slot (we free on exit)
                # We assume if plate in DB as occupied => this is exit, else entry
                # Simple approach: check DB slots
                slots = get_slots_status()
                found = False
                for s in slots:
                    if s[1] == 1 and s[2] == plate:
                        found = True
                        break
                if not found:
                    # Entry -> allocate
                    slot_id = allocate_slot(plate)
                    if slot_id:
                        print(f"Allocated slot {slot_id} to {plate}")
                    else:
                        print("No free slot available - send notification or show full.")
                else:
                    # Exit -> free and calculate fee
                    record = free_slot_by_plate(plate)
                    if record:
                        print(f"Vehicle {plate} exited from slot {record['slot_id']}. Fee: ₹{record['fee']}")
                last_detected_plate = plate
    else:
        # no plate detected; clear last_detected_plate after some time so repeated detection allowed
        with plate_lock:
            last_detected_plate = None

def read_mq2_thread():
    # runs in background to continuously monitor MQ-2 analog
    while True:
        val = hw.read_adc(MQ2_ADC_CHANNEL)
        if val is None:
            time.sleep(1)
            continue
        if val > MQ2_THRESHOLD:
            print("[HARDWARE ALERT] MQ-2 smoke detected ADC:", val)
            hw.buzz(duration=2)
            # Could also log to DB or trigger other notifications
        time.sleep(2)

# start MQ-2 thread
t = threading.Thread(target=read_mq2_thread, daemon=True)
t.start()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame read failed, retrying...")
            time.sleep(0.1)
            continue
        # Resize to speed up processing
        frame_proc = cv2.resize(frame, (640, 480))
        # process frame (ANPR + fire detection)
        process_frame(frame_proc)

        # Optional display for debugging; remove when headless
        cv2.imshow("Parking Monitor", frame_proc)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Shutting down...")

finally:
    cap.release()
    cv2.destroyAllWindows()
    hw.cleanup()
