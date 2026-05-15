"""attendance.py
Run webcam, detect faces, recognize using the trained LBPH model, and mark attendance in attendance.csv.
Make sure you have run encode_faces.py first to create 'trainer.yml' and 'labels.txt'.
"""

import cv2
import os
from pathlib import Path
import pandas as pd
from datetime import datetime
import numpy as np

BASE_DIR = Path(__file__).parent
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
TRAINER_PATH = BASE_DIR / 'trainer.yml'
LABELS_PATH = BASE_DIR / 'labels.txt'
ATTENDANCE_CSV = BASE_DIR / 'attendance.csv'

# Load labels
if not LABELS_PATH.exists():
    raise FileNotFoundError('labels.txt not found. Run encode_faces.py first.')
with open(LABELS_PATH, 'r', encoding='utf-8') as f:
    labels = [line.strip() for line in f.readlines()]

# Load recognizer
if not TRAINER_PATH.exists():
    raise FileNotFoundError('trainer.yml not found. Run encode_faces.py first.')
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(TRAINER_PATH))

# Prepare attendance file
if not ATTENDANCE_CSV.exists():
    pd.DataFrame(columns=['Name','Date','Time']).to_csv(ATTENDANCE_CSV, index=False)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

def mark_attendance(name):
    df = pd.read_csv(ATTENDANCE_CSV)
    today = datetime.now().date().isoformat()
    already = ((df['Name'] == name) & (df['Date'] == today)).any()
    if already:
        return
    now = datetime.now()
    row = {'Name': name, 'Date': now.date().isoformat(), 'Time': now.time().strftime('%H:%M:%S')}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(ATTENDANCE_CSV, index=False)
    print(f"Marked {name} at {row['Time']}")

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('Could not open webcam. If you have multiple cameras, change index in VideoCapture(0)')

print('Webcam started. Press q to quit.')

while True:
    ret, frame = cap.read()
    if not ret:
        print('Failed to read from webcam')
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    for (x,y,w,h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_img, (200,200))
        label_id, confidence = recognizer.predict(face_resized)
        # lower confidence -> better match. Threshold may need tuning.
        if confidence < 80:
            name = labels[label_id]
            mark_attendance(name)
            color = (0,255,0)
            label_text = f"{name} ({int(confidence)})"
        else:
            name = 'Unknown'
            color = (0,0,255)
            label_text = name
        # draw rectangle and label
        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.imshow('Attendance', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
