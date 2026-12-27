import os
import sys
import time
import threading
from datetime import datetime
import pickle
import requests
import numpy as np
import cv2
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

# ================= Configuration =================
ESP32_IP = "10.24.2.177"  # Update with IP displayed on LCD
URL_CAPTURE = f"http://{ESP32_IP}/capture"
URL_DISPLAY = f"http://{ESP32_IP}/display"

WIDTH = 160
HEIGHT = 120
EXPECTED_BYTES = WIDTH * HEIGHT * 2

DB_FILE = os.path.join("face_database", "embeddings.pkl")
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

COSINE_THRESHOLD = 0.42 
MARGIN_THRESHOLD = 0.05
STABLE_FRAMES_REQUIRED = 2

ATTENDANCE_FILE = f"attendance_{datetime.now().strftime('%Y-%m-%d')}.xlsx"
# =================================================

if not os.path.exists(DB_FILE):
    print(f"[ERROR] Database file '{DB_FILE}' not found. Run enroll.py first.", flush=True)
    sys.exit(1)

with open(DB_FILE, "rb") as f:
    database = pickle.load(f)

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

recognizer = cv2.FaceRecognizerSF.create(
    model=SFACE_MODEL,
    config="",
    backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
    target_id=cv2.dnn.DNN_TARGET_CPU
)


def send_lcd(line1, line2):
    """Sends display text to ESP32 LCD synchronously for important session states or async for live updates."""
    try:
        l1 = str(line1)[:16]
        l2 = str(line2)[:16]
        requests.get(URL_DISPLAY, params={"l1": l1, "l2": l2}, timeout=1.5)
    except Exception:
        pass


def send_lcd_async(line1, line2):
    threading.Thread(target=send_lcd, args=(line1, line2), daemon=True).start()


class AttendanceManager:
    def __init__(self, filename, enrolled_students):
        self.filename = filename
        self.enrolled_students = sorted(enrolled_students)
        self.attendance_cache = {s: {"present": False, "last_seen": 0} for s in self.enrolled_students}
        self.last_unknown_alert = 0
        self._init_excel()

    def _init_excel(self):
        if not os.path.exists(self.filename):
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Attendance"

            headers = ["Roll Number", "Student Name", "Date", "Time", "Status"]
            ws.append(headers)

            header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
            header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

            for col_num in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col_num)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            for student in self.enrolled_students:
                parts = student.split("_", 1)
                roll = parts[0]
                name = parts[1] if len(parts) > 1 else ""
                ws.append([roll, name, datetime.now().strftime("%Y-%m-%d"), "--", "Absent"])

            for col in ws.columns:
                max_len = max(len(str(cell.value or '')) for cell in col)
                col_letter = openpyxl.utils.get_column_letter(col[0].column)
                ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

            wb.save(self.filename)
            print(f"[INFO] Initialized attendance ledger: {self.filename}", flush=True)
        else:
            print(f"[INFO] Resuming attendance ledger: {self.filename}", flush=True)
            wb = openpyxl.load_workbook(self.filename)
            ws = wb.active
            for row in range(2, ws.max_row + 1):
                roll = str(ws.cell(row=row, column=1).value).strip()
                status = str(ws.cell(row=row, column=5).value).strip()
                for key in self.attendance_cache:
                    if key.startswith(roll) and status == "Present":
                        self.attendance_cache[key]["present"] = True

    def mark_attendance(self, identity):
        now = time.time()

        if identity == "Unknown":
            if now - self.last_unknown_alert > 3.0:
                self.last_unknown_alert = now
                send_lcd_async("Unknown Person", "Access Denied")
                print("[ALERT] Unknown person detected! Access Denied.", flush=True)
            return "UNKNOWN"

        record = self.attendance_cache.get(identity)
        if not record:
            return "UNKNOWN"

        if now - record["last_seen"] < 3.0:
            return "DUPLICATE" if record["present"] else "DEBOUNCE"
        record["last_seen"] = now

        display_name = identity.split("_")[1] if "_" in identity else identity

        if record["present"]:
            send_lcd_async(display_name, "Already Marked")
            print(f"[STATUS] {identity} - Already Marked Present.", flush=True)
            return "DUPLICATE"

        # Log Attendance
        record["present"] = True
        current_time = datetime.now().strftime("%H:%M:%S")
        current_date = datetime.now().strftime("%Y-%m-%d")
        roll = identity.split("_")[0]

        wb = openpyxl.load_workbook(self.filename)
        ws = wb.active
        for row in range(2, ws.max_row + 1):
            if str(ws.cell(row=row, column=1).value).strip() == roll:
                ws.cell(row=row, column=3, value=current_date)
                ws.cell(row=row, column=4, value=current_time)
                status_cell = ws.cell(row=row, column=5, value="Present")
                status_cell.font = Font(name="Calibri", size=11, bold=True, color="006100")
                status_cell.fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
                break

        wb.save(self.filename)
        print(f"[SUCCESS] Marked {identity} at {current_time}", flush=True)
        send_lcd_async(display_name, "Marked Present!")
        return "MARKED"


def fetch_frame():
    try:
        response = requests.get(URL_CAPTURE, timeout=5)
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
    scores = []
    for identity, ref_feature in database.items():
        score = recognizer.match(ref_feature, face_feature, cv2.FaceRecognizerSF_FR_COSINE)
        scores.append((score, identity))

    scores.sort(key=lambda x: x[0], reverse=True)
    top_score, top_identity = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0.0

    if top_score >= COSINE_THRESHOLD and (top_score - second_score) >= MARGIN_THRESHOLD:
        return top_identity, top_score
    else:
        return "Unknown", top_score


def main():
    manager = AttendanceManager(ATTENDANCE_FILE, list(database.keys()))
    detector.setInputSize((WIDTH, HEIGHT))

    send_lcd_async("DEMO READY", "LOOK AT CAMERA")

    candidate_history = []
    last_terminal_log_time = 0

    print("\n[INFO] Demo Attendance Terminal Running Live.", flush=True)
    print("[INFO] Click the OpenCV Video Window and press 'q' to end session.\n", flush=True)

    while True:
        frame = fetch_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        _, faces = detector.detect(frame)

        if faces is not None and len(faces) > 0:
            face = faces[0]
            box = face[0:4].astype(int)
            aligned_face = recognizer.alignCrop(frame, face)
            live_feature = recognizer.feature(aligned_face)

            identity, score = match_face(live_feature)

            candidate_history.append(identity)
            if len(candidate_history) > STABLE_FRAMES_REQUIRED:
                candidate_history.pop(0)

            if len(candidate_history) == STABLE_FRAMES_REQUIRED and len(set(candidate_history)) == 1:
                confirmed_id = candidate_history[0]
                action_state = manager.mark_attendance(confirmed_id)
            else:
                confirmed_id = identity
                action_state = "VERIFYING"

            # Terminal log update every second for live tracking
            now = time.time()
            if now - last_terminal_log_time > 1.0:
                last_terminal_log_time = now
                print(f"[LIVE MATCH] Target: {confirmed_id} | Score: {score:.2f} | Status: {action_state}", flush=True)

            if action_state == "MARKED":
                box_color = (0, 255, 0)
            elif action_state == "DUPLICATE":
                box_color = (0, 255, 255)
            elif action_state == "UNKNOWN" or confirmed_id == "Unknown":
                box_color = (0, 0, 255)
            else:
                box_color = (255, 165, 0)

            label = f"{confirmed_id} ({score:.2f}) [{action_state}]"

            cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), box_color, 2)
            cv2.putText(frame, label, (box[0], max(box[1] - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, box_color, 1, cv2.LINE_AA)
        else:
            candidate_history.clear()

        display_frame = cv2.resize(frame, (WIDTH * 3, HEIGHT * 3), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Smart Attendance Terminal (VDSE)", display_frame)

        # Check for 'q' key on OpenCV window
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[INFO] Session ended by user.", flush=True)
            print("[INFO] Updating LCD to INACTIVE state...", flush=True)
            send_lcd("ATTENDANCE OFF", "SESSION ENDED")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()