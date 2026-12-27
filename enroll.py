import os
import sys
import pickle
import numpy as np
import cv2

# ================= Configuration =================
STUDENTS_DIR = "students"
DB_DIR = "face_database"
DB_FILE = os.path.join(DB_DIR, "embeddings.pkl")

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"
# =================================================

# Verify model files
for model in [YUNET_MODEL, SFACE_MODEL]:
    if not os.path.exists(model):
        print(f"[ERROR] Model '{model}' not found in current directory.")
        sys.exit(1)

# Initialize YuNet Detector
detector = cv2.FaceDetectorYN.create(
    model=YUNET_MODEL,
    config="",
    input_size=(320, 240),
    score_threshold=0.6,
    nms_threshold=0.3,
    top_k=5000,
    backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
    target_id=cv2.dnn.DNN_TARGET_CPU
)

# Initialize SFace Recognizer
recognizer = cv2.FaceRecognizerSF.create(
    model=SFACE_MODEL,
    config="",
    backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
    target_id=cv2.dnn.DNN_TARGET_CPU
)


def extract_embedding(image_path):
    """Loads an image file, detects face via YuNet, and returns normalized SFace feature."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [WARN] Failed to read image: {image_path}")
        return None

    h, w, _ = img.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)

    if faces is None or len(faces) == 0:
        print(f"  [WARN] No face found in: {os.path.basename(image_path)}")
        return None

    face = faces[0]
    aligned_face = recognizer.alignCrop(img, face)
    feature = recognizer.feature(aligned_face)
    return feature


def build_database():
    if not os.path.exists(STUDENTS_DIR):
        print(f"[ERROR] '{STUDENTS_DIR}' directory not found.")
        return

    os.makedirs(DB_DIR, exist_ok=True)

    student_folders = [f for f in os.listdir(STUDENTS_DIR) if os.path.isdir(os.path.join(STUDENTS_DIR, f))]
    if not student_folders:
        print(f"[ERROR] No student folders found in '{STUDENTS_DIR}'.")
        return

    database = {}  # { "Roll_Name": averaged_128D_vector }

    print(f"[INFO] Found {len(student_folders)} student folder(s). Generating embeddings...\n")

    for folder in sorted(student_folders):
        folder_path = os.path.join(STUDENTS_DIR, folder)
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if not image_files:
            print(f"[SKIP] No images found in {folder}")
            continue

        print(f"--> Processing {folder} ({len(image_files)} images)...")
        embeddings = []

        for img_name in image_files:
            img_path = os.path.join(folder_path, img_name)
            feat = extract_embedding(img_path)
            if feat is not None:
                embeddings.append(feat)

        if embeddings:
            # Average multiple embeddings to create a single robust profile
            avg_feature = np.mean(embeddings, axis=0)
            norm = np.linalg.norm(avg_feature)
            if norm > 0:
                avg_feature = avg_feature / norm

            database[folder] = avg_feature
            print(f"    [OK] Enrolled {folder} using {len(embeddings)} image(s).")
        else:
            print(f"    [FAIL] Could not generate embeddings for {folder}.")

    # Save to disk
    with open(DB_FILE, "wb") as f:
        pickle.dump(database, f)

    print(f"\n[SUCCESS] Database built successfully!")
    print(f"Total enrolled: {len(database)} students")
    print(f"Saved to: {DB_FILE}")


if __name__ == "__main__":
    build_database()