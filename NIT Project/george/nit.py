from ultralytics import YOLO
import cv2
import time
import winsound  # Windows sound

# 🔹 Load your trained YOLO model (replace with your best.pt path)
model = YOLO(r"C:\Users\George Samvel\Downloads\Fire and Smoke detection")

# 🔹 Webcam source (0 = default camera, or replace with video path)
cap = cv2.VideoCapture(0)

last_alarm_time = 0
cooldown = 2  # seconds between alarm sounds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO inference
    results = model(frame, stream=True)

    # Draw predictions
    annotated_frame = frame.copy()
    detected = False  # flag for alarm

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])  # class index
            label = model.names[cls]  # class name (e.g., Fire, Smoke)

            # Draw rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            detected = True  # something found

    # 🔔 Play alarm if Fire/Smoke detected
    if detected:
        now = time.time()
        if now - last_alarm_time > cooldown:
            winsound.Beep(2000, 500)  # 2kHz for 0.5s
            last_alarm_time = now

    # Show output
    cv2.imshow(" Fire & Smoke Detection", annotated_frame)

    # Quit with ESC or Q
    if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
        break

cap.release()
cv2.destroyAllWindows()
