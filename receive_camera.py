import os
import sys
import requests
import numpy as np
import cv2

# ================= Configuration =================
ESP32_IP = "10.149.199.177"  # <-- Replace with your actual ESP32 IP address
URL = f"http://{ESP32_IP}/capture"

WIDTH = 320
HEIGHT = 240
EXPECTED_BYTES = WIDTH * HEIGHT * 2  # 153,600 bytes for RGB565

MODEL_PATH = "face_detection_yunet_2023mar.onnx"
SCORE_THRESHOLD = 0.6  # Filter out low-confidence detections (0.0 to 1.0)
NMS_THRESHOLD = 0.3    # Suppress overlapping boxes
# =================================================

# 1. Verify Model Existence
if not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model file '{MODEL_PATH}' not found in current directory.")
    print("Please download it and ensure it resides in the same folder as this script.")
    sys.exit(1)

# 2. Initialize YuNet Detector
try:
    detector = cv2.FaceDetectorYN.create(
        model=MODEL_PATH,
        config="",
        input_size=(WIDTH, HEIGHT),
        score_threshold=SCORE_THRESHOLD,
        nms_threshold=NMS_THRESHOLD,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU
    )
    print("[INFO] YuNet detector initialized successfully.")
except Exception as e:
    print(f"[ERROR] Failed to initialize YuNet: {e}")
    sys.exit(1)


def fetch_frame():
    """Fetches a raw RGB565 frame from the ESP32 and converts it to BGR."""
    try:
        response = requests.get(URL, timeout=15)
        if response.status_code != 200:
            print(f"[WARN] ESP32 returned HTTP status {response.status_code}")
            return None

        raw_bytes = response.content
        if len(raw_bytes) != EXPECTED_BYTES:
            print(f"[WARN] Incomplete frame. Received {len(raw_bytes)} bytes, expected {EXPECTED_BYTES}.")
            return None

        # Read Big-Endian 16-bit words (RGB565 from ESP32 GC2145)
        raw_u16 = np.frombuffer(raw_bytes, dtype=np.dtype('>u2')).reshape((HEIGHT, WIDTH))

        # Bitwise unpack 5-6-5 channels and scale to 8-bit (0-255)
        # Red: top 5 bits -> (0-31) * 255 / 31
        r = (((raw_u16 >> 11) & 0x1F) * 255 // 31).astype(np.uint8)
        # Green: middle 6 bits -> (0-63) * 255 / 63
        g = (((raw_u16 >> 5) & 0x3F) * 255 // 63).astype(np.uint8)
        # Blue: bottom 5 bits -> (0-31) * 255 / 31
        b = ((raw_u16 & 0x1F) * 255 // 31).astype(np.uint8)

        # Stack into BGR image for OpenCV
        bgr = np.stack([b, g, r], axis=-1)
        return bgr

    except requests.exceptions.RequestException as e:
        print(f"[ERROR] HTTP Request failed: {e}")
        return None


def detect_and_draw(image):
    """Passes the image through YuNet and annotates detected faces."""
    h, w, _ = image.shape
    # Ensure detector input size matches current frame
    detector.setInputSize((w, h))

    # faces: array where each row represents:
    # [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
    _, faces = detector.detect(image)

    annotated = image.copy()
    count = 0

    if faces is not None:
        count = len(faces)
        for face in faces:
            # Bounding box coordinates
            box = face[0:4].astype(int)
            confidence = face[-1]

            cv2.rectangle(
                annotated,
                (box[0], box[1]),
                (box[0] + box[2], box[1] + box[3]),
                (0, 255, 0),
                2
            )

            label = f"{confidence * 100:.1f}%"
            cv2.putText(
                annotated,
                label,
                (box[0], max(box[1] - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA
            )

            # 5 Key Facial Landmarks (Right eye, Left eye, Nose tip, Right mouth corner, Left mouth corner)
            landmarks = face[4:14].astype(int).reshape((5, 2))
            colors = [
                (255, 0, 0),   # Right eye (Blue)
                (0, 0, 255),   # Left eye (Red)
                (0, 255, 255), # Nose tip (Yellow)
                (255, 0, 255), # Right mouth corner (Magenta)
                (0, 255, 0)    # Left mouth corner (Green)
            ]
            for idx, pt in enumerate(landmarks):
                cv2.circle(annotated, (pt[0], pt[1]), 2, colors[idx], -1)

    return annotated, count


def main():
    print(f"[INFO] Requesting image from ESP32 at {URL}...")
    frame = fetch_frame()

    if frame is None:
        print("[ERROR] Could not obtain a valid frame from the ESP32.")
        return

    output_frame, face_count = detect_and_draw(frame)
    print(f"[RESULT] Faces detected: {face_count}")

    # Display 2x scaled for clear desktop inspection
    display_frame = cv2.resize(output_frame, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_NEAREST)
    cv2.imshow("ESP32-CAM YuNet Detection (320x240)", display_frame)

    print("[INFO] Press any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()