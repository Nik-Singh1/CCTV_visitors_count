import cv2
from deepface import DeepFace
import pandas as pd
import os
from datetime import datetime, timedelta

# Create logs folder if it doesn't exist
log_file = "data/logs/visits.csv"
os.makedirs(os.path.dirname(log_file), exist_ok=True)

# Initialize webcam (0 = default webcam)
cap = cv2.VideoCapture(0)

# Dictionary to track visits and last logged time
visits = {}
last_log_time = datetime.now()

# Time interval to save CSV (seconds)
log_interval = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces in the frame
    try:
        results = DeepFace.extract_faces(img_path=frame, detector_backend='opencv', enforce_detection=False)
    except:
        results = []

    for face in results:
        # Extract facial area safely
        face_area = face['facial_area']
        if isinstance(face_area, dict):
            x = face_area.get('x', 0)
            y = face_area.get('y', 0)
            w = face_area.get('w', 0)
            h = face_area.get('h', 0)
        elif isinstance(face_area, (list, tuple)):
            x, y, w, h = face_area
        else:
            continue

        # Create simple ID
        person_id = f"{x}_{y}_{w}_{h}"

        # Track visits
        if person_id not in visits:
            visits[person_id] = 1
        else:
            visits[person_id] += 1

        # Draw rectangle and text on frame
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{person_id} Visits:{visits[person_id]}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow("Visitor Counter", frame)

    # Save to CSV every log_interval seconds
    if (datetime.now() - last_log_time) > timedelta(seconds=log_interval) and visits:
        df = pd.DataFrame([{
            "timestamp": datetime.now(),
            "person_id": pid,
            "visits": count
        } for pid, count in visits.items()])
        
        if not os.path.exists(log_file):
            df.to_csv(log_file, index=False)
        else:
            df.to_csv(log_file, mode='a', header=False, index=False)
        
        last_log_time = datetime.now()

    # Quit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
