import cv2
from ultralytics import YOLO
from fuzzy import calculate_green_time
import time

model = YOLO("yolov8n.pt")

vehicle_classes = ['car', 'truck', 'bus', 'motorbike']
pedestrian_class = 'person'


cap = cv2.VideoCapture(0)
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    results = model(frame)
    vehicle_count = 0
    pedestrian_count = 0

    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = cls_name
            color = (0, 255, 0)

            if cls_name in vehicle_classes:
                vehicle_count += 1
                color = (0, 255, 0)
            elif cls_name == pedestrian_class:
                pedestrian_count += 1
                color = (0, 0, 255)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Every 5 seconds, apply fuzzy logic
    if time.time() - start_time > 5:
        green_time = calculate_green_time(vehicle_count, pedestrian_count)
        print(f"🟢 Vehicles: {vehicle_count} | 🚶 Pedestrians: {pedestrian_count} | ⏱️ Green Light Duration: {int(green_time)} seconds")
        start_time = time.time()

    # Display output
    cv2.imshow("Real-Time Traffic Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
