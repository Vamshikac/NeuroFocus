import cv2
import numpy as np


def detect_face(frame, face_mesh):
    """Return pixel coordinates for one face, or None when no face is visible."""
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    return np.array([
        (landmark.x * width, landmark.y * height)
        for landmark in landmarks
    ], dtype=np.float64)
