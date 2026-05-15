"""encode_faces.py
Train an LBPH face recognizer using images in the 'known' folder.
Each image file should be named exactly as the display name you want in attendance (e.g., 'Alice.jpg').
This script will:
- detect the face region using Haar cascade,
- convert to grayscale, resize, and collect face samples and labels,
- train an LBPH model and save it to 'trainer.yml',
- save a small labels mapping file 'labels.txt'.
"""

import cv2
import os
import numpy as np
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).parent
KNOWN_DIR = BASE_DIR / 'known'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
TRAINER_PATH = BASE_DIR / 'trainer.yml'
LABELS_PATH = BASE_DIR / 'labels.txt'

def prepare_training_data():
    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    face_samples = []
    face_labels = []
    label_names = []
    for file in sorted(KNOWN_DIR.iterdir()):
        if file.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue
        name = file.stem  # filename without extension -> display name
        # load image and convert to gray
        img = Image.open(file).convert('L')  # grayscale
        img_np = np.array(img, 'uint8')
        # detect faces
        faces = face_detector.detectMultiScale(img_np, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            print(f'WARNING: No face detected in {file.name}. Try another photo.')
            continue
        # assume the largest face is the target
        x,y,w,h = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
        face = img_np[y:y+h, x:x+w]
        face_resized = cv2.resize(face, (200,200))
        label_id = len(label_names)
        label_names.append(name)
        face_samples.append(face_resized)
        face_labels.append(label_id)
        print(f'Added training sample for {name}')

    return face_samples, face_labels, label_names

def train_and_save():
    samples, labels, names = prepare_training_data()
    if not samples:
        print('No training samples found. Add images to known/ and rerun.')
        return
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(samples, np.array(labels))
    recognizer.write(str(TRAINER_PATH))
    # save labels
    with open(LABELS_PATH, 'w', encoding='utf-8') as f:
        for n in names:
            f.write(n + '\n')
    print(f'Training complete. {len(names)} labels saved. Trainer saved to {TRAINER_PATH}')

if __name__ == '__main__':
    train_and_save()
