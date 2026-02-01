import cv2
import math

def extract_frames(video_path, max_frames=10):
    """
    Extract up to max_frames evenly spaced frames from a video
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return frames

    interval = max(1, math.floor(total_frames / max_frames))

    count = 0
    saved = 0
    while cap.isOpened() and saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if count % interval == 0:
            frames.append(frame)
            saved += 1
        count += 1

    cap.release()
    return frames
