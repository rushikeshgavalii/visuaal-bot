from ultralytics import YOLO
import cv2
import pyttsx3
import time

engine = pyttsx3.init()
engine.setProperty("rate", 150)

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

last_spoken = ""
last_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    boxes = results[0].boxes
    names = [results[0].names[int(c)] for c in boxes.cls] if boxes.cls is not None else []

    if len(boxes) > 3:
        sentence = "Obstacle ahead"
    elif names:
        sentence = ", ".join(set(names)) + " detected"
    else:
        sentence = ""

    if sentence and sentence != last_spoken and time.time() - last_time > 3:
        print(sentence)
        engine.say(sentence)
        engine.runAndWait()
        last_spoken = sentence
        last_time = time.time()

    frame = results[0].plot()

    cv2.imshow("SMART BLIND ASSISTANT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()