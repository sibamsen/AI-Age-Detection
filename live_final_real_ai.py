import cv2
import time
from ultralytics import YOLO
from deepface import DeepFace

# Load YOLO
yolo_model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

print("Press Q to exit...")

last_age = None
last_update_time = 0
UPDATE_INTERVAL = 4  # seconds between DeepFace runs

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    current_time = time.time()

    results = yolo_model(frame, conf=0.5, verbose=False)
    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes[:1]:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # 🔥 Run DeepFace only every few seconds
            if current_time - last_update_time > UPDATE_INTERVAL:
                try:
                    face_small = cv2.resize(face, (224, 224))

                    analysis = DeepFace.analyze(
                        face_small,
                        actions=['age'],
                        enforce_detection=False
                    )

                    last_age = int(analysis[0]['age'])
                    last_update_time = current_time

                except:
                    pass

            # Use last stable age
            if last_age is not None:
                age = last_age
            else:
                age = 0

            # Convert to range
            if age < 13:
                label = "0-12"
            elif age < 20:
                label = "13-19"
            elif age < 30:
                label = "20-30"
            elif age < 50:
                label = "31-50"
            else:
                label = "50+"

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"Age: {label}", (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Final Real AI Age Detector 🚀", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
