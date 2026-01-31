import cv2
import time
import pygame
from ultralytics import YOLO

# Initialize pygame mixer
pygame.mixer.init()
pygame.mixer.music.load("alert.wav")  # or alert.mp3

# Load YOLOv8 model (replace with your trained model path)
model = YOLO("runs/detect/train/weights/best.pt")

# Video source: 0 = dashcam/webcam, or RTSP link for CCTV
video_source = 0
cap = cv2.VideoCapture(video_source)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)
    fire_smoke_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            if label.lower() in ["fire", "smoke"] and conf > 0.5:
                fire_smoke_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Trigger alert
    if fire_smoke_detected:
        if not pygame.mixer.music.get_busy():  # prevent overlapping sounds
            pygame.mixer.music.play()

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        cv2.imwrite(f"alert_{timestamp}.jpg", frame)

    cv2.imshow("🔥 Fire & Smoke Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
