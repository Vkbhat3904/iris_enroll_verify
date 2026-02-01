import cv2
import numpy as np

# Try to import mediapipe with fallback
try:
    import mediapipe as mp
    mp_solutions = mp.solutions
    FaceMesh = mp_solutions.face_mesh.FaceMesh
except (ImportError, AttributeError):
    try:
        from mediapipe.solutions import face_mesh
        FaceMesh = face_mesh.FaceMesh
    except (ImportError, AttributeError):
        print("Warning: MediaPipe not properly installed. Using fallback.")
        FaceMesh = None

def detect_iris(frame):
    """Return iris landmark coordinates"""
    if FaceMesh is None:
        return None
    
    try:
        with FaceMesh(refine_landmarks=True) as face_mesh_detector:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh_detector.process(rgb)
            if not result.multi_face_landmarks:
                return None
            landmarks = result.multi_face_landmarks[0].landmark
            iris_idx = [474, 475, 476, 477]  # left/right iris points
            h, w, _ = frame.shape
            coords = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in iris_idx]
            return coords
    except Exception as e:
        print(f"Error in detect_iris: {e}")
        return None
