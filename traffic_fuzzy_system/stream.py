import streamlit as st
import cv2
from ultralytics import YOLO
from fuzzy import calculate_green_time
import time

st.set_page_config(page_title=" Traffic Control", layout="centered")

st.title("🚦  Traffic Management System (Fuzzy Logic)")
st.markdown("Live detection of vehicles and pedestrians with fuzzy-based signal control.")

# Load YOLOv8
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

frame_placeholder = st.empty()
info_placeholder = st.empty()

last_calc_time = time.time()
green_time = 10.0  

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        st.error("Failed to access camera.")
        break

    results = model(frame)[0]

    vehicle_count = 0
    pedestrian_count = 0

    for result in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = result
        class_name = model.names[int(class_id)]

        if class_name in ['car', 'truck', 'bus', 'motorbike']:
            vehicle_count += 1
        elif class_name == 'person':
            pedestrian_count += 1

        # Draw box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.putText(frame, class_name, (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    # Every 5 sec, update fuzzy logic
    if time.time() - last_calc_time > 5:
        green_time = calculate_green_time(vehicle_count, pedestrian_count)
        last_calc_time = time.time()

    # Show values in Streamlit
    info_placeholder.markdown(f"""
        **🚗 Vehicles Detected:** {vehicle_count}  
        **🚶 Pedestrians Detected:** {pedestrian_count}  
        **🟢 Green Light Duration:** `{green_time:.2f} seconds`  
    """)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame, channels="RGB", use_column_width=True)

cap.release()
