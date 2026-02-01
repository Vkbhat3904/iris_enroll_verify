import cv2

def crop_iris(frame, coords):
    x = [p[0] for p in coords]
    y = [p[1] for p in coords]
    x1, x2 = max(min(x)-20,0), min(max(x)+20, frame.shape[1])
    y1, y2 = max(min(y)-20,0), min(max(y)+20, frame.shape[0])
    crop = frame[y1:y2, x1:x2]
    return cv2.resize(crop, (64,64))

def quality_check(crop):
    """Check sharpness and brightness"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = gray.mean()
    return blur_score > 120 and 50 < brightness < 200
