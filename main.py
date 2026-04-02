import cv2
from ultralytics import YOLO
import pygame
from threading import Thread
import time

# Load AI model
model = YOLO("yolov8n.pt")

# Initialize sound
pygame.mixer.init()
pygame.mixer.music.load("alert.wav")

# Animal classes
animal_classes = ["person","cat","dog","horse","snake"]

last_alert_time = 0
cooldown = 3  # seconds

def play_sound():
    pygame.mixer.music.play()

# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not working")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detected = False

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label in animal_classes and box.conf[0] > 0.6:
                detected = True

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{label} DETECTED",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255), 2)

    current_time = time.time()
    if detected and (current_time - last_alert_time > cooldown):
        print("🚨 Animal detected!")
        Thread(target=play_sound).start()
        last_alert_time = current_time

    cv2.imshow("AI Animal Detection System", frame)

    if cv2.waitKey(1) == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()