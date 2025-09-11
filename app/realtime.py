import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # or yolov8s for better accuracy

cap = cv2.VideoCapture(0)  # webcam

while True:
    ret, frame = cap.read()
    results = model(frame)
    annotated = results[0].plot()
    cv2.imshow("YOLOv8 Real-Time", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
