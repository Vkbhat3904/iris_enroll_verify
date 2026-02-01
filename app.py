from src.frame_extraction import extract_frames
from src.mediapipe_iris import detect_iris
from src.preprocessing import crop_iris, quality_check
from src.embedding import get_embedding
from src.aggregation import aggregate_embeddings
from src.liveliness import check_liveness
from src.verification import verify
from src.utils import save_enrollment, load_enrollment, list_enrolled_users, find_best_match

def process_video(video_path):
    frames = extract_frames(video_path, max_frames=10)
    embeddings, iris_centers = [], []
    for frame in frames:
        coords = detect_iris(frame)
        if coords:
            crop = crop_iris(frame, coords)
            if quality_check(crop):
                emb = get_embedding(crop)
                embeddings.append(emb)
                iris_centers.append(coords[0])
    agg_emb = aggregate_embeddings(embeddings)
    return agg_emb, iris_centers

def enroll_user(user_id, video_path=None):
    """Enroll user from a single eye video, extracting multiple frames"""
    embeddings = []

    if not video_path or not video_path.strip():
        print("No video path provided. Enrollment failed ❌")
        return

    print(f"Processing eye video: {video_path}")
    try:
        frames = extract_frames(video_path, max_frames=10)
        print(f"Extracted {len(frames)} frames from video")
        
        for i, frame in enumerate(frames):
            coords = detect_iris(frame)
            if coords:
                crop = crop_iris(frame, coords)
                if quality_check(crop):
                    emb = get_embedding(crop)
                    embeddings.append(emb)
                    print(f"  Frame {i+1}: ✓ Iris detected and embedded")
                else:
                    print(f"  Frame {i+1}: ✗ Quality check failed")
            else:
                print(f"  Frame {i+1}: ✗ Iris not detected")
        
        if not embeddings:
            print("No valid embeddings found. Enrollment failed ❌")
            return

        # Aggregate embeddings from all frames
        agg_emb = aggregate_embeddings(embeddings)
        save_enrollment(user_id, agg_emb)
        print(f"\nUser '{user_id}' enrolled successfully ✅")
        print(f"  Total frames processed: {len(frames)}")
        print(f"  Valid embeddings: {len(embeddings)}")
        
    except Exception as e:
        print(f"Error processing video: {e}")
        return


def verify_user_hybrid(user_id, video_path):
    test_emb, iris_motion = process_video(video_path)
    if test_emb is None:
        print("Failed to extract embedding from test video.")
        return

    if not check_liveness(iris_motion):
        print("Liveness check failed ❌")
        return

    enroll_emb = load_enrollment(user_id)
    if enroll_emb is not None:
        result, score = verify(enroll_emb, test_emb)
        print(f"1:1 Verification {'✅ PASSED' if result else '❌ FAILED'}, score={score:.3f}")
    else:
        print(f"User ID '{user_id}' not found, running 1:N search...")
        best_user, best_score = find_best_match(test_emb)
        if best_score > 0.6:
            print(f"1:N Verification PASSED → Closest match: {best_user}, score={best_score:.3f}")
        else:
            print("1:N Verification FAILED")

if __name__ == "__main__":
    print("Enrolled users:", list_enrolled_users())
    choice = input("Choose action (enroll / verify): ").strip().lower()
    user_id = input("Enter user ID: ").strip()
    
    if choice == "enroll":
        video_path = input("Enter eye video path: ").strip()
        enroll_user(user_id, video_path)
    elif choice == "verify":
        video_path = input("Enter test video path: ").strip()
        verify_user_hybrid(user_id, video_path)
    else:
        print("Invalid choice.")
