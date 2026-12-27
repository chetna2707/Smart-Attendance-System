import os
import sys
import time
import pickle
import requests
import numpy as np
import cv2

# ================= Configuration =================
ESP32_IP = "10.149.199.177"  # Verify your ESP32's current IP
URL = f"http://{ESP32_IP}/capture"

WIDTH = 320
HEIGHT = 240
EXPECTED_BYTES = WIDTH * HEIGHT * 2

DB_FILE = os.path.join("face_database", "embeddings.pkl")
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

COSINE_THRESHOLD = 0.363  # Official OpenCV SFace threshold
# =================================================

# 1. Load Precomputed Database
if not os.path.exists(DB_FILE):
    print(f"[ERROR] Database '{DB_FILE}' not found. Run enroll.py first.")
    sys.exit(1)

with open(DB_FILE, "rb") as f:
    database = pickle.load(f)

print(f"[INFO] Loaded database with {len(database)} enrolled student(s):")
for name in database.keys():
    print(f"  - {name}")

# 2. Verify Models
for model in [YUNET_MODEL, SFACE_MODEL]:
    if not os.path.exists(model):
        print(f"[ERROR] Model file '{model}' not found.")
        sys.exit(1)

# Initialize YuNet Detector
detector = cv2.FaceDetectorYN.create(
    model=YUNET_MODEL,
    config="",
    input_size=(WIDTH, HEIGHT),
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


def fetch_frame():
    """Fetches raw RGB565 frame and converts to BGR."""
    try:
        response = requests.get(URL, timeout=8)
        if response.status_code != 200 or len(response.content) != EXPECTED_BYTES:
            return None

        raw_u16 = np.frombuffer(response.content, dtype=np.dtype('>u2')).reshape((HEIGHT, WIDTH))
        r = (((raw_u16 >> 11) & 0x1F) * 255 // 31).astype(np.uint8)
        g = (((raw_u16 >> 5) & 0x3F) * 255 // 63).astype(np.uint8)
        b = ((raw_u16 & 0x1F) * 255 // 31).astype(np.uint8)
        return np.stack([b, g, r], axis=-1)
    except Exception:
        return None


def match_face(face_feature):
    """Finds best matching enrolled student via Cosine Similarity."""
    best_identity = "Unknown"
    max_score = -1.0

    for identity, ref_feature in database.items():
        score = recognizer.match(ref_feature, face_feature, cv2.FaceRecognizerSF_FR_COSINE)
        if score > max_score:
            max_score = score
            best_identity = identity

    if max_score >= COSINE_THRESHOLD:
        return best_identity, max_score
    else:
        return "Unknown", max_score


def main():
    print("\n[INFO] Starting recognition stream...")
    print("[INFO] Press 'q' on the image window to stop.\n")

    detector.setInputSize((WIDTH, HEIGHT))

    while True:
        frame = fetch_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        _, faces = detector.detect(frame)

        if faces is not None:
            for face in faces:
                box = face[0:4].astype(int)

                # Crop, align, and generate 128D embedding
                aligned_face = recognizer.alignCrop(frame, face)
                live_feature = recognizer.feature(aligned_face)

                # Match against enrolled database
                identity, score = match_face(live_feature)

                is_known = identity != "Unknown"
                color = (0, 255, 0) if is_known else (0, 0, 255)
                label = f"{identity} ({score:.2f})"

                # Draw bounding box & label
                cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (box[0], max(box[1] - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA
                )

        # 2x upscale display
        display_frame = cv2.resize(frame, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("ESP32-CAM Recognition", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()