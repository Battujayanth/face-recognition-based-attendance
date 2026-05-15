# Face Attendance System (Multi-person) - LBPH (OpenCV)

This project recognizes multiple people (from images in `known/`) using OpenCV's LBPH face recognizer and marks attendance in `attendance.csv`.

## Overview
- Uses Haar cascade to detect faces.
- Trains LBPH recognizer on images in `known/` (files named as the person's display name).
- Runs webcam, recognizes faces, and logs attendance (Name, Date, Time) in attendance.csv.

## Quick steps
1. Create and activate a virtual environment in this folder.
2. Install dependencies:
   pip install -r requirements.txt
3. (Optional) Add more images to `known/` (one image per person, filename = display name).
4. Run training to create `trainer.yml`:
   python encode_faces.py
5. Run attendance:
   python attendance.py
6. Press 'q' to quit the webcam window.

## Notes
- The LBPH recognizer works robustly for frontal faces; good lighting improves results.
- To add more people later: put their image in `known/` and re-run `encode_faces.py` to retrain.
- Filenames in `known/` determine the display name used in attendance.csv.
