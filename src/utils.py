import os
import numpy as np
from src.verification import verify

ENROLL_PATH = "data/enrollment"

def save_enrollment(user_id, embedding):
    os.makedirs(ENROLL_PATH, exist_ok=True)
    np.save(f"{ENROLL_PATH}/{user_id}.npy", embedding)
    print(f"Enrollment saved for {user_id}")

def load_enrollment(user_id):
    path = f"{ENROLL_PATH}/{user_id}.npy"
    if not os.path.exists(path):
        return None
    return np.load(path)

def list_enrolled_users():
    if not os.path.exists(ENROLL_PATH):
        return []
    return [f.split(".npy")[0] for f in os.listdir(ENROLL_PATH) if f.endswith(".npy")]

def find_best_match(test_emb):
    enrolled_users = list_enrolled_users()
    if not enrolled_users:
        return None, 0
    best_user = None
    best_score = -1
    for uid in enrolled_users:
        emb = load_enrollment(uid)
        _, score = verify(emb, test_emb)
        if score > best_score:
            best_score = score
            best_user = uid
    return best_user, best_score
