import os
import sys
import requests
import numpy as np
import cv2

# ================= Configuration =================
ESP32_IP = "10.149.199.176"  # Use your current working IP
URL = f"http://{ESP32_IP}/capture"

WIDTH = 320
HEIGHT = 240
EXPECTED_BYTES = WIDTH * HEIGHT * 2

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

# Official OpenCV SFace Cosine Threshold
COSINE_THRESHOLD = 0.363
# =================================================

# Verify models
for model in [YUNET_MODEL, SFACE_MODEL]:
    if not os.path.exists(model):
        print(f"[ERROR] Model '{model}' not found in current directory.")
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

print("[INFO] YuNet and SFace loaded successfully.")


def fetch_frame():
    """Fetches raw RGB565 from ESP32 and converts to BGR."""
    try:
        response = requests.get(URL, timeout=15)
        if response.status_code != 200 or len(response.content) != EXPECTED_BYTES:
            return None

        raw_u16 = np.frombuffer(response.content, dtype=np.dtype('>u2')).reshape((HEIGHT, WIDTH))
        r = (((raw_u16 >> 11) & 0x1F) * 255 // 31).astype(np.uint8)
        g = (((raw_u16 >> 5) & 0x3F) * 255 // 63).astype(np.uint8)
        b = ((raw_u16 & 0x1F) * 255 // 31).astype(np.uint8)
        return np.stack([b, g, r], axis=-1)
    except Exception as e:
        print(f"[ERROR] HTTP fetch failed: {e}")
        return None


def get_face_embedding(frame):
    """Detects primary face, aligns it, and computes 128D SFace feature vector."""
    h, w, _ = frame.shape
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        return None, None

    # Pick the highest confidence face
    primary_face = faces[0]

    # Align the face using YuNet's 5 landmarks
    aligned_face = recognizer.alignCrop(frame, primary_face)

    # Extract 128-D feature vector
    feature = recognizer.feature(aligned_face)
    return primary_face, feature


def main():
    print("\n--- STEP 1: CAPTURE ENROLLMENT (REFERENCE) ---")
    input("Look straight at the camera and press ENTER in this terminal to capture enrollment...")

    enroll_frame = fetch_frame()
    if enroll_frame is None:
        print("[ERROR] Failed to fetch frame from ESP32.")
        return

    face_box, ref_feature = get_face_embedding(enroll_frame)
    if ref_feature is None:
        print("[ERROR] No face detected for enrollment! Ensure good lighting and face visibility.")
        return

    print("[SUCCESS] Reference face enrolled and 128D embedding generated!")

    print("\n--- STEP 2: VERIFICATION TEST ---")
    input("Press ENTER to capture a LIVE frame to test recognition...")

    live_frame = fetch_frame()
    if live_frame is None:
        print("[ERROR] Failed to fetch live frame.")
        return

    live_face, live_feature = get_face_embedding(live_frame)
    if live_feature is None:
        print("[ERROR] No face detected in live frame.")
        return

    # Compare features using Cosine Similarity (NORM_L2)
    similarity = recognizer.match(ref_feature, live_feature, cv2.FaceRecognizerSF_FR_COSINE)

    is_match = similarity >= COSINE_THRESHOLD
    verdict = "MATCH (Identified)" if is_match else "UNKNOWN (Mismatch)"

    print(f"\n==============================")
    print(f"Cosine Similarity Score : {similarity:.4f}")
    print(f"Threshold Required      : {COSINE_THRESHOLD}")
    print(f"Result                  : {verdict}")
    print(f"==============================\n")

    # Annotate live frame with result
    box = live_face[0:4].astype(int)
    color = (0, 255, 0) if is_match else (0, 0, 255)
    cv2.rectangle(live_frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), color, 2)
    cv2.putText(
        live_frame,
        f"{verdict} ({similarity:.2f})",
        (box[0], max(box[1] - 8, 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA
    )

    display_frame = cv2.resize(live_frame, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("SFace Verification Test", display_frame)
    print("Press any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    