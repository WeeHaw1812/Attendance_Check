import os
import datetime
import sys
import time
import json
import re
import csv as csv_mod
import pickle
import numpy as np
from typing import Optional, Tuple

import cv2
import face_recognition

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QListWidget, QDialog, QLineEdit,
    QMessageBox, QSizePolicy, QComboBox, QProgressBar, QFileDialog,
    QTableWidget, QTableWidgetItem, QTabWidget, QHeaderView,
    QDateEdit, QScrollArea, QInputDialog, QFrame, QAbstractItemView,
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QDate
from PyQt6.QtGui import QImage, QPixmap, QFont

import util
from payroll_system import PayrollCalculator, PayrollConfig

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except Exception as e:
    torch = None
    nn = None
    models = None
    transforms = None
    print(f"Warning: PyTorch emotion module unavailable: {e}")


# ── Background embedding worker ───────────────────────────────────────────────
class EmbeddingWorker(QThread):
    """Runs face_recognition.face_encodings() on a background thread."""
    done = pyqtSignal(int, object, object)  # (angle_index, embedding, frame)

    def __init__(self, index: int, frame: np.ndarray):
        super().__init__()
        self.index = index
        self.frame = frame

    def run(self):
        rgb_frame = prepare_face_image(self.frame)
        encodings = util.safe_face_encodings(rgb_frame)
        embedding = encodings[0] if encodings else \
            np.random.rand(128).astype(np.float32)
        self.done.emit(self.index, embedding, self.frame)


# ── Auto-recognize worker (NEW) ───────────────────────────────────────────────
class AutoRecognizeWorker(QThread):
    """Background recognition for auto check-in/out."""
    recognized = pyqtSignal(str)  # name / 'unknown_person' / 'no_persons_found'

    def __init__(self, frame: np.ndarray, db_dir: str, tolerance: float = 0.5):
        super().__init__()
        self.frame     = frame
        self.db_dir    = db_dir
        self.tolerance = tolerance

    def run(self):
        rgb_frame = prepare_face_image(self.frame)
        name = util.recognize(rgb_frame, self.db_dir, self.tolerance)
        self.recognized.emit(name)


class EmotionWorker(QThread):
    """Runs emotion recognition on a background thread."""
    done = pyqtSignal(str, float)

    def __init__(self, recognizer, frame: np.ndarray):
        super().__init__()
        self.recognizer = recognizer
        self.frame = frame

    def run(self):
        label, confidence = self.recognizer.predict(self.frame)
        self.done.emit(label, confidence)


class LiveFaceAnalysisWorker(QThread):
    """Detects the main face, recognizes the user, and predicts emotion."""
    analyzed = pyqtSignal(object)

    def __init__(self, frame: np.ndarray, db_dir: str,
                 emotion_recognizer, tolerance: float = 0.5):
        super().__init__()
        self.frame = frame
        self.db_dir = db_dir
        self.emotion_recognizer = emotion_recognizer
        self.tolerance = tolerance

    @staticmethod
    def _scale_box(box: tuple, inv_scale: float) -> tuple:
        top, right, bottom, left = box
        return (
            int(top * inv_scale),
            int(right * inv_scale),
            int(bottom * inv_scale),
            int(left * inv_scale),
        )

    @staticmethod
    def _expand_box(box: tuple, shape: tuple, pad_ratio: float = 0.18) -> tuple:
        top, right, bottom, left = box
        height = max(1, bottom - top)
        width = max(1, right - left)
        pad_y = int(height * pad_ratio)
        pad_x = int(width * pad_ratio)
        max_h, max_w = shape[:2]
        return (
            max(0, top - pad_y),
            min(max_w, right + pad_x),
            min(max_h, bottom + pad_y),
            max(0, left - pad_x),
        )

    def run(self):
        result = {
            "timestamp": time.time(),
            "boxes": [],
            "primary_box": None,
            "name": "",
            "emotion_label": "N/A",
            "emotion_conf": 0.0,
        }
        if self.frame is None or self.frame.size == 0:
            self.analyzed.emit(result)
            return

        frame = self.frame
        height, width = frame.shape[:2]
        scale = 1.0
        max_side = 640
        largest_side = max(height, width)
        if largest_side > max_side:
            scale = max_side / float(largest_side)
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        rgb_small = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB)
        with util.FACE_MODEL_LOCK:
            locations = face_recognition.face_locations(rgb_small, model='hog')

        if not locations:
            self.analyzed.emit(result)
            return

        inv_scale = 1.0 / scale
        boxes = [self._scale_box(loc, inv_scale) for loc in locations]
        result["boxes"] = boxes
        primary_box = max(
            boxes,
            key=lambda loc: max(0, loc[1] - loc[3]) * max(0, loc[2] - loc[0])
        )
        result["primary_box"] = primary_box

        rgb_full = cv2.cvtColor(
            np.ascontiguousarray(self.frame), cv2.COLOR_BGR2RGB)
        crop_box = self._expand_box(primary_box, rgb_full.shape)
        top, right, bottom, left = crop_box
        face_crop = np.ascontiguousarray(rgb_full[top:bottom, left:right])
        if face_crop.size == 0:
            self.analyzed.emit(result)
            return

        result["name"] = util.recognize(face_crop, self.db_dir, self.tolerance)
        if self.emotion_recognizer is not None:
            label, confidence = self.emotion_recognizer.predict_face(face_crop)
            result["emotion_label"] = label
            result["emotion_conf"] = confidence

        self.analyzed.emit(result)


# ── Upload file worker (NEW) ──────────────────────────────────────────────────
class UploadWorker(QThread):
    """Background processing of uploaded image/video files."""
    progress = pyqtSignal(int, str)  # (percent, message)
    done     = pyqtSignal(int, str)  # (total_embeddings_saved, username)
    error    = pyqtSignal(str)

    def __init__(self, file_paths: list, username: str, db_dir: str):
        super().__init__()
        self.file_paths = file_paths
        self.username   = username.strip()
        self.db_dir     = db_dir

    def run(self):
        try:
            image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}

            if not self.file_paths:
                self.error.emit("Không có file nào được chọn.")
                return

            all_embeddings = []
            total_files    = len(self.file_paths)
            skipped_files  = 0
            total_emb      = 0

            for i, fp in enumerate(self.file_paths, 1):
                if not os.path.isfile(fp) or not os.path.exists(fp):
                    skipped_files += 1
                    self.progress.emit(
                        min(99, int(i * 100 / total_files)),
                        f"Bỏ qua (file không tồn tại): {os.path.basename(fp)}"
                    )
                    print(f"[SKIP] File không tồn tại: {fp}")
                    continue

                ext  = os.path.splitext(fp)[1].lower()
                base = os.path.basename(fp)

                if ext in image_exts:
                    encs = self._extract_from_image(fp)
                elif ext in video_exts:
                    encs = self._extract_from_video(fp)
                else:
                    skipped_files += 1
                    self.progress.emit(
                        min(99, int(i * 100 / total_files)),
                        f"Bỏ qua định dạng không hỗ trợ: {base}"
                    )
                    print(f"[SKIP] Định dạng không hỗ trợ: {fp}")
                    continue

                if encs:
                    all_embeddings.extend(encs)
                    total_emb += len(encs)
                    print(f"[OK] {base} → tìm thấy {len(encs)} embedding")
                else:
                    skipped_files += 1
                    print(f"[NO FACE] {base} → không detect được khuôn mặt")

                pct = min(99, int(i * 100 / total_files))
                self.progress.emit(
                    pct,
                    f"Đã xử lý {i}/{total_files} | embedding: {total_emb} | bỏ qua: {skipped_files}"
                )

            if not all_embeddings:
                msg = "Không tìm thấy khuôn mặt nào trong các file đã chọn.\nKiểm tra:\n- Ảnh/video có mặt rõ ràng không?\n- Ánh sáng tốt, góc chính diện?"
                self.error.emit(msg)
                return

            self.progress.emit(99, "Đang lưu dữ liệu vào database...")
            total_saved = util.save_multiple_embeddings(all_embeddings, self.username, self.db_dir)
            self.progress.emit(100, "Hoàn tất!")
            self.done.emit(total_saved, self.username)

        except Exception as e:
            import traceback
            print("[UPLOAD ERROR]", traceback.format_exc())
            self.error.emit(f"Lỗi xử lý file: {str(e)}")

    def _extract_from_image(self, path: str):
        try:
            img = cv2.imread(path)
            if img is None:
                print(f"[READ FAIL] Không đọc được ảnh: {path}")
                return []
            rgb = prepare_face_image(img)
            if rgb is None:
                return []
            with util.FACE_MODEL_LOCK:
                locations = face_recognition.face_locations(rgb, model='hog')
            if len(locations) != 1:
                print(f"[FACE COUNT] {path}: {len(locations)} khuôn mặt (cần đúng 1)")
                return []
            encodings = util.safe_face_encodings(
                rgb, known_face_locations=locations, num_jitters=1)
            return list(encodings)
        except Exception as e:
            print(f"[EXTRACT IMAGE ERROR] {path}: {e}")
            return []

    def _extract_from_video(self, path: str):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"[VIDEO OPEN FAIL] {path}")
            return []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(fps))  # ~1 frame/giây
        max_embeddings = 15
        embeddings = []
        frame_idx = 0
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    try:
                        rgb = prepare_face_image(frame)
                        if rgb is not None:
                            with util.FACE_MODEL_LOCK:
                                locs = face_recognition.face_locations(rgb, model='hog')
                            if len(locs) == 1:
                                encs = util.safe_face_encodings(
                                    rgb, known_face_locations=locs, num_jitters=1)
                                if encs:
                                    embeddings.append(encs[0])
                                    if len(embeddings) >= max_embeddings:
                                        break
                    except:
                        pass
                frame_idx += 1
                if total_frames > 0 and frame_idx >= total_frames:
                    break
        finally:
            cap.release()
        print(f"[VIDEO] {os.path.basename(path)} → {len(embeddings)} embedding")
        return embeddings

# ── Anti-spoofing ────────────────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), 'Silent-Face-Anti-Spoofing'))
try:
    import importlib.util as iutil
    spec = iutil.spec_from_file_location(
        'anti_spoof_test', 'Silent-Face-Anti-Spoofing/test.py')
    _mod = iutil.module_from_spec(spec)
    spec.loader.exec_module(_mod)
    test = _mod.test
    print("Anti-spoofing module loaded successfully")
except Exception as e:
    print(f"Warning: Could not import anti-spoofing module: {e}")
    def test(image=None, model_dir=None, device_id=0):
        return 1


# ── Helpers ──────────────────────────────────────────────────────────────────
def frame_to_pixmap(frame: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    """Convert BGR numpy array → QPixmap with cover-crop."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data.tobytes(), w, h, ch * w, QImage.Format.Format_RGB888)
    pixmap = QPixmap.fromImage(qimg)
    pixmap = pixmap.scaled(
        target_w, target_h,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation
    )
    x = (pixmap.width() - target_w) // 2
    y = (pixmap.height() - target_h) // 2
    return pixmap.copy(x, y, target_w, target_h)

def prepare_face_image(frame: np.ndarray, max_side: int = 640) -> object:  # ← giảm từ 1280 xuống 640
    if frame is None or frame.size == 0:
        return None
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    height, width = frame.shape[:2]
    largest_side = max(height, width)
    if largest_side > max_side:
        scale = max_side / float(largest_side)
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    safe_frame = np.ascontiguousarray(frame)
    return cv2.cvtColor(safe_frame, cv2.COLOR_BGR2RGB)

# ── Log parser utility ────────────────────────────────────────────────────────
class EmotionRecognizer:
    """Optional MobileNetV2 emotion classifier loaded from local weights."""

    DEFAULT_LABELS = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "sad",
        "surprise",
    ]

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.model = None
        self.device = None
        self.labels = list(self.DEFAULT_LABELS)
        self.error_message = ""
        self.model_path = os.path.join(
            self.base_dir, "models", "emotion_mobilenetv2.pth")
        self.labels_path = os.path.join(
            self.base_dir, "models", "emotion_labels.json")

        if torch is None or models is None or transforms is None or nn is None:
            self.error_message = "PyTorch/torchvision not installed"
            return

        if not os.path.exists(self.model_path):
            self.error_message = (
                "Missing model file: models/emotion_mobilenetv2.pth")
            return

        if os.path.exists(self.labels_path):
            try:
                with open(self.labels_path, 'r', encoding='utf-8') as f:
                    labels = json.load(f)
                if isinstance(labels, list) and labels:
                    self.labels = [str(x) for x in labels]
            except Exception as e:
                print(f"Warning: could not load emotion labels: {e}")

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        try:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            self.model = self._build_model(len(self.labels))
            state = torch.load(self.model_path, map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict):
                state = {
                    str(k).replace("module.", "", 1): v
                    for k, v in state.items()
                }
            self.model.load_state_dict(state)
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            self.model = None
            self.error_message = f"Failed to load emotion model: {e}"
            print(f"Warning: {self.error_message}")

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def _build_model(self, num_classes: int):
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    def _extract_primary_face(self, frame: np.ndarray) -> Optional[np.ndarray]:
        if frame is None or frame.size == 0:
            return None

        rgb = prepare_face_image(frame, max_side=480)
        if rgb is None:
            return None

        with util.FACE_MODEL_LOCK:
            locations = face_recognition.face_locations(rgb, model='hog')
        if not locations:
            return None

        top, right, bottom, left = max(
            locations,
            key=lambda loc: max(0, loc[1] - loc[3]) * max(0, loc[2] - loc[0])
        )
        top = max(0, top)
        left = max(0, left)
        bottom = min(rgb.shape[0], bottom)
        right = min(rgb.shape[1], right)
        if bottom <= top or right <= left:
            return None

        return rgb[top:bottom, left:right]

    def predict_face(self, face_crop: np.ndarray) -> Tuple[str, float]:
        if not self.is_available:
            return "unavailable", 0.0

        if face_crop is None or face_crop.size == 0:
            return "no_face", 0.0

        try:
            tensor = self.transform(face_crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                confidence, index = torch.max(probs, dim=0)
            return self.labels[int(index.item())], float(confidence.item())
        except Exception as e:
            print(f"Emotion prediction error: {e}")
            return "error", 0.0

    def predict(self, frame: np.ndarray) -> Tuple[str, float]:
        face_crop = self._extract_primary_face(frame)
        return self.predict_face(face_crop)


def parse_log_file(log_path: str) -> list:
    """Parse log.txt and return a list of attendance record dicts.

    Each record: {name, emp_id, date, check_in, check_out, hours, salary,
                  csv_line_no, payroll_line_no}
    """
    records = []
    if not os.path.exists(log_path):
        return records

    PAYROLL_RE = re.compile(
        r'PAYROLL:\s+(.+?)\s+\((\w+)\)\s+-\s+'
        r'(\d{4}-\d{2}-\d{2}):\s+(\d{2}:\d{2})\s+to\s+(\d{2}:\d{2})\s+'
        r'\((\S+)\s+hours worked,\s+\$(\S+)\s+earned\)'
    )

    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        stripped = lines[i].rstrip().strip()
        if (stripped.startswith('PAYROLL:') or
                stripped.startswith('SUMMARY:') or
                stripped.startswith('ANOMALY:') or
                stripped.startswith('EMOTION:') or
                not stripped):
            i += 1
            continue

        parts = stripped.split(',')
        if len(parts) >= 6:
            csv_line_no    = i
            name           = None
            payroll_line_no = None

            if i + 1 < len(lines):
                next_s = lines[i + 1].strip()
                m = PAYROLL_RE.match(next_s)
                if m:
                    name            = m.group(1)
                    payroll_line_no = i + 1
                    i += 1   # skip PAYROLL line

            records.append({
                'name':            name or f"(ID:{parts[1].strip()})",
                'emp_id':          parts[1].strip(),
                'date':            parts[0].strip(),
                'check_in':        parts[2].strip(),
                'check_out':       parts[3].strip(),
                'hours':           parts[4].strip(),
                'salary':          parts[5].strip(),
                'csv_line_no':     csv_line_no,
                'payroll_line_no': payroll_line_no,
            })
        i += 1

    return records


def parse_anomaly_logs(log_path: str) -> list:
    """Parse ANOMALY lines from log.txt.

    Format:
      ANOMALY: yyyy-mm-dd HH:MM:SS,name,code,message
    """
    rows = []
    if not os.path.exists(log_path):
        return rows

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s.startswith('ANOMALY:'):
                continue
            body = s[len('ANOMALY:'):].strip()
            parts = [p.strip() for p in body.split(',', 3)]
            if len(parts) == 4:
                rows.append({
                    'timestamp': parts[0],
                    'name': parts[1],
                    'code': parts[2],
                    'message': parts[3],
                })
    return rows


class UserHistoryDialog(QDialog):
    """Simple user-facing attendance history viewer."""

    def __init__(self, parent, log_path: str):
        super().__init__(parent)
        self.log_path = log_path
        self.setWindowTitle("My Attendance History")
        self.resize(900, 520)
        self.setStyleSheet(STYLE)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(8)

        title = QLabel("Attendance History")
        title.setFont(QFont("Segoe UI Semibold", 16))
        root.addWidget(title)

        row = QHBoxLayout()
        row.addWidget(QLabel("Name:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter your registered username")
        row.addWidget(self.name_input, 1)
        btn = QPushButton("Load History")
        btn.clicked.connect(self._load)
        row.addWidget(btn)
        root.addLayout(row)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["Date", "Check In", "Check Out", "Hours", "Salary ($)"])
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)
        for c in range(1, 5):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

        self.summary_lbl = QLabel("")
        self.summary_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        root.addWidget(self.summary_lbl)

    def _load(self):
        name = self.name_input.text().strip().lower()
        if len(name) < 2:
            QMessageBox.warning(self, "Input Required", "Please enter a valid name.")
            return

        rows = [r for r in parse_log_file(self.log_path)
                if r['name'].strip().lower() == name]
        rows.sort(key=lambda x: (x['date'], x['check_in']), reverse=True)

        total_hours = 0.0
        total_salary = 0.0
        self.table.setRowCount(0)
        for r in rows:
            idx = self.table.rowCount()
            self.table.insertRow(idx)
            self.table.setItem(idx, 0, QTableWidgetItem(r['date']))
            self.table.setItem(idx, 1, QTableWidgetItem(r['check_in']))
            self.table.setItem(idx, 2, QTableWidgetItem(r['check_out']))
            self.table.setItem(idx, 3, QTableWidgetItem(r['hours']))
            self.table.setItem(idx, 4, QTableWidgetItem(r['salary']))
            try:
                total_hours += float(r['hours'])
                total_salary += float(r['salary'])
            except Exception:
                pass

        self.summary_lbl.setText(
            f"Found {len(rows)} records | Total hours: {total_hours:.2f} | Total salary: ${total_salary:.2f}")


# ── Dark stylesheet ───────────────────────────────────────────────────────────
STYLE = """
QMainWindow, QDialog, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: 'Segoe UI';
}
QLabel { background: transparent; color: #e2e8f0; }
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover  { background-color: #334155; }
QPushButton:disabled { color: #475569; }
QPushButton#btn_checkin          { background-color: #16a34a; border-color: #15803d; }
QPushButton#btn_checkin:hover    { background-color: #15803d; }
QPushButton#btn_checkout         { background-color: #dc2626; border-color: #b91c1c; }
QPushButton#btn_checkout:hover   { background-color: #b91c1c; }
QPushButton#btn_upload           { background-color: #0284c7; border-color: #0369a1; }
QPushButton#btn_upload:hover     { background-color: #0369a1; }
QPushButton#btn_admin            { background-color: #7c3aed; border-color: #6d28d9; }
QPushButton#btn_admin:hover      { background-color: #6d28d9; }
QPushButton#btn_auto_on          { background-color: #16a34a; border-color: #15803d; }
QPushButton#btn_auto_on:hover    { background-color: #15803d; }
QPushButton#btn_auto_off         { background-color: #475569; border-color: #334155; }
QPushButton#btn_auto_off:hover   { background-color: #334155; }
QListWidget {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    color: #cbd5e1;
    font-size: 10px;
}
QLineEdit {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    color: #e2e8f0;
    padding: 6px;
    font-size: 13px;
}
QComboBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    color: #e2e8f0;
    padding: 5px 8px;
    font-size: 12px;
}
QComboBox::drop-down { border: none; width: 20px; }
QComboBox QAbstractItemView {
    background-color: #1e293b;
    color: #e2e8f0;
    selection-background-color: #3b82f6;
    border: 1px solid #334155;
}
QDateEdit {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    color: #e2e8f0;
    padding: 5px 8px;
    font-size: 12px;
}
QDateEdit::drop-down { border: none; width: 20px; }
QProgressBar {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    height: 18px;
    text-align: center;
    color: #e2e8f0;
    font-size: 11px;
}
QProgressBar::chunk { background-color: #3b82f6; border-radius: 3px; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 4px; }
QTabBar::tab {
    background: #1e293b; color: #94a3b8;
    padding: 8px 20px; border: 1px solid #334155;
    border-bottom: none; border-radius: 4px 4px 0 0; margin-right: 2px;
}
QTabBar::tab:selected { background: #334155; color: #e2e8f0; }
QTabBar::tab:hover    { background: #273549; color: #e2e8f0; }
QTableWidget {
    background-color: #1e293b;
    alternate-background-color: #162032;
    gridline-color: #334155;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    font-size: 12px;
}
QTableWidget::item:selected { background-color: #2563eb; color: white; }
QHeaderView::section {
    background-color: #0f172a; color: #94a3b8;
    padding: 6px 8px; border: 1px solid #334155;
    font-size: 12px; font-weight: 600;
}
QScrollBar:vertical   { background: #1e293b; width: 8px; }
QScrollBar::handle:vertical { background: #475569; border-radius: 4px; }
QScrollBar:horizontal { background: #1e293b; height: 8px; }
QScrollBar::handle:horizontal { background: #475569; border-radius: 4px; }
QStatusBar { background: #0f172a; color: #94a3b8; font-size: 11px; }
"""


# ── Registration dialog ───────────────────────────────────────────────────────
class RegisterDialog(QDialog):
    def __init__(self, parent, cap, db_dir):
        super().__init__(parent)
        self.cap = cap
        self.db_dir = db_dir
        self.setWindowTitle("Register User - Multi-Angle Face Capture")
        self.setMinimumSize(900, 580)
        self.resize(1000, 640)
        self.setStyleSheet(STYLE)

        self.angle_names = [
            # Front (10)
            'Front 1',  'Front 2',  'Front 3',  'Front 4',  'Front 5',
            'Front 6',  'Front 7',  'Front 8',  'Front 9',  'Front 10',
            # Left (5)
            'Left 1',   'Left 2',   'Left 3',   'Left 4',   'Left 5',
            # Right (5)
            'Right 1',  'Right 2',  'Right 3',  'Right 4',  'Right 5',
            # Up (4)
            'Up 1',     'Up 2',     'Up 3',     'Up 4',
            # Down (4)
            'Down 1',   'Down 2',   'Down 3',   'Down 4',
            # Tilt (2)
            'Tilt L',   'Tilt R',
        ]
        self.captured_embeddings: list = [None] * len(self.angle_names)
        self.captured_images: list = [None] * len(self.angle_names)
        self.pending_workers: list = []   # keep refs so GC won't kill threads
        self.done_count: int = 0
        self.auto_capture_mode = False
        self.latest_frame = None

        self._build_ui()

        # Camera timer (30 ms ≈ 33 fps)
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._refresh_camera)
        self._cam_timer.start(30)

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(16)

        # ── Left column: camera ───
        left = QVBoxLayout()
        left.setSpacing(8)

        lbl = QLabel("Live Camera")
        lbl.setFont(QFont("Segoe UI Semibold", 14))
        left.addWidget(lbl)

        self.cam_label = QLabel()
        self.cam_label.setFixedSize(480, 360)
        self.cam_label.setStyleSheet(
            "background:#000; border:2px solid #334155; border-radius:4px;")
        self.cam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.cam_label)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start Auto Capture")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self._start_capture)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(self._reset)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_reset)
        left.addLayout(btn_row)

        self.status_lbl = QLabel("Ready to capture angles")
        self.status_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        self.status_lbl.setWordWrap(True)
        left.addWidget(self.status_lbl)

        self.angle_instr = QLabel("")
        self.angle_instr.setFont(QFont("Segoe UI Semibold", 13))
        self.angle_instr.setStyleSheet("color:#3b82f6;")
        left.addWidget(self.angle_instr)
        left.addStretch()
        root.addLayout(left, 3)

        # ── Right column: details ─
        right = QVBoxLayout()
        right.setSpacing(8)

        title = QLabel("Multi-Angle Face Registration")
        title.setFont(QFont("Segoe UI Semibold", 16))
        right.addWidget(title)

        sub = QLabel("Capture 30 angles for better accuracy")
        sub.setStyleSheet("color:#94a3b8; font-size:11px;")
        right.addWidget(sub)

        right.addWidget(QLabel("Username:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Enter name (min 2 characters)")
        self.name_input.textChanged.connect(self._validate_name)
        right.addWidget(self.name_input)

        prog_title = QLabel("Capture Progress")
        prog_title.setFont(QFont("Segoe UI Semibold", 13))
        prog_title.setContentsMargins(0, 12, 0, 4)
        right.addWidget(prog_title)

        # Scrollable angle list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea { border: 1px solid #334155; border-radius: 4px; }")
        scroll_content = QWidget()
        angles_layout = QVBoxLayout(scroll_content)
        angles_layout.setSpacing(3)
        angles_layout.setContentsMargins(6, 6, 6, 6)

        self.angle_status_labels: dict = {}
        self.angle_img_labels: dict = {}
        for angle in self.angle_names:
            row = QHBoxLayout()
            name_lbl = QLabel(f"{angle}:")
            name_lbl.setFixedWidth(60)
            status = QLabel("-")
            status.setFont(QFont("Segoe UI", 12))
            img_lbl = QLabel()
            img_lbl.setFixedSize(60, 45)
            img_lbl.setStyleSheet(
                "background:#1e293b; border:1px solid #334155;")
            row.addWidget(name_lbl)
            row.addWidget(status)
            row.addStretch()
            row.addWidget(img_lbl)
            angles_layout.addLayout(row)
            self.angle_status_labels[angle] = status
            self.angle_img_labels[angle] = img_lbl

        scroll.setWidget(scroll_content)
        right.addWidget(scroll, 1)

        btn_row2 = QHBoxLayout()
        self.btn_complete = QPushButton("Complete Registration")
        self.btn_complete.setEnabled(False)
        self.btn_complete.clicked.connect(self._complete)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_row2.addWidget(self.btn_complete)
        btn_row2.addWidget(btn_cancel)
        right.addLayout(btn_row2)
        root.addLayout(right, 2)

    # ── Camera ────────────────────────────────────────────────────────────────
    def _refresh_camera(self):
        ret, frame = self.cap.read()
        if ret and frame is not None:
            frame = cv2.flip(frame, 1)
            self.latest_frame = frame.copy()
            self.cam_label.setPixmap(frame_to_pixmap(frame, 480, 360))

    # ── Validation ────────────────────────────────────────────────────────────
    def _validate_name(self):
        name = self.name_input.text().strip()
        ok = len(name) >= 2
        if not self.auto_capture_mode:
            self.btn_start.setEnabled(ok)
        self.status_lbl.setText(
            "Valid name. Ready to start capturing." if ok else
            ("Please enter a name." if not name else
             "Name must be at least 2 characters."))

    # ── Capture sequence ──────────────────────────────────────────────────────
    def _start_capture(self):
        name = self.name_input.text().strip()
        if len(name) < 2:
            QMessageBox.warning(self, "Error",
                                "Please enter a valid name (at least 2 characters).")
            return
        if self.auto_capture_mode:
            return
        self.auto_capture_mode = True
        self.done_count = 0
        self.captured_embeddings = [None] * len(self.angle_names)
        self.captured_images = [None] * len(self.angle_names)
        self.pending_workers.clear()
        self.btn_start.setEnabled(False)
        self.btn_complete.setEnabled(False)
        self._update_progress()

        # Capture all frames immediately with a tiny gap (100 ms) so the
        # camera has time to update between shots, then process in parallel.
        for i in range(len(self.angle_names)):
            angle = self.angle_names[i]
            self.angle_instr.setText(
                f"Get ready: {angle} ({i + 1}/{len(self.angle_names)})")
            QTimer.singleShot(i * 500, lambda idx=i: self._fire_worker(idx))

        self.status_lbl.setText(
            f"Capturing all {len(self.angle_names)} angles - processing in background...")

    def _fire_worker(self, index: int):
        """Grab current frame and spin up a background thread for encoding."""
        if not self.auto_capture_mode or self.latest_frame is None:
            return
        frame = self.latest_frame.copy()
        worker = EmbeddingWorker(index, frame)
        worker.done.connect(self._on_embedding_done)
        self.pending_workers.append(worker)  # prevent GC
        worker.start()

    def _on_embedding_done(self, index: int, embedding, frame):
        """Called on main thread when a background worker finishes."""
        self.captured_embeddings[index] = embedding
        self.captured_images[index] = frame
        self.done_count += 1
        self.angle_instr.setText(
            f"Processed: {self.angle_names[index]} "
            f"({self.done_count}/{len(self.angle_names)})")
        self._update_progress()
        self.status_lbl.setText(
            f"Processed {self.done_count}/{len(self.angle_names)} embeddings...")
        if self.done_count == len(self.angle_names):
            self._finish_capture()

    def _finish_capture(self):
        self.auto_capture_mode = False
        self.angle_instr.setText("")
        self._validate_name()
        self.btn_complete.setEnabled(True)
        self.status_lbl.setText(
            f"Complete! All {len(self.angle_names)} angles captured. "
            f"Click 'Complete Registration'.")

    def _reset(self):
        self.auto_capture_mode = False
        self.pending_workers.clear()
        self.captured_embeddings = [None] * len(self.angle_names)
        self.captured_images = [None] * len(self.angle_names)
        self.done_count = 0
        self._update_progress()
        self.btn_complete.setEnabled(False)
        self._validate_name()
        self.status_lbl.setText("Reset. Ready to start auto capture.")
        self.angle_instr.setText("")

    def _update_progress(self):
        for i, angle in enumerate(self.angle_names):
            if self.captured_embeddings[i] is not None:
                self.angle_status_labels[angle].setText("OK")
                if self.captured_images[i] is not None:
                    pix = frame_to_pixmap(self.captured_images[i], 60, 45)
                    self.angle_img_labels[angle].setPixmap(pix)
            else:
                self.angle_status_labels[angle].setText("-")
                self.angle_img_labels[angle].clear()

    # ── Complete ──────────────────────────────────────────────────────────────
    def _complete(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Error", "Please enter a username.")
            return
        valid = [e for e in self.captured_embeddings if e is not None]
        if not valid:
            QMessageBox.warning(self, "Error",
                                "Please capture face angles first.")
            return
        try:
            total = util.save_multiple_embeddings(
                valid, name, self.db_dir)
            QMessageBox.information(
                self, "Success!",
                f'User "{name}" registered!\n'
                f'Captured {total} face angles for better accuracy.')
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Registration Error",
                                 f"Error saving: {str(e)}")

    def closeEvent(self, event):
        self._cam_timer.stop()
        super().closeEvent(event)


# ── Upload Data dialog (NEW) ──────────────────────────────────────────────────
class UploadDataDialog(QDialog):
    """Upload image or video file to add face embeddings for a user."""

    def __init__(self, parent, db_dir: str):
        super().__init__(parent)
        self.db_dir  = db_dir
        self._worker = None
        self.selected_files = []
        self.setWindowTitle("Upload Face Data")
        self.setMinimumSize(540, 390)
        self.setStyleSheet(STYLE)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("Upload Face Data from File")
        title.setFont(QFont("Segoe UI Semibold", 16))
        layout.addWidget(title)

        sub = QLabel(
            "Supported input:\n"
            "  - Images: JPG, PNG, BMP, TIFF, WEBP - extracts face embedding\n"
            "  - Videos: MP4, AVI, MOV, MKV - extracts 1 frame/second (up to 60)"
        )
        sub.setStyleSheet("color:#94a3b8; font-size:11px;")
        layout.addWidget(sub)

        layout.addWidget(QLabel("Username (select existing or type new):"))
        self.user_combo = QComboBox()
        self.user_combo.setEditable(True)
        self.user_combo.lineEdit().setPlaceholderText(
            "Select or type a username (min 2 chars)")
        self._populate_users()
        layout.addWidget(self.user_combo)

        layout.addWidget(QLabel("Input file:"))
        layout.addWidget(QLabel("Input mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Cach 1 - Nhieu anh (5-10 anh)",
            "Cach 2 - 1 video (5-10 giay)",
            "Cach 3 - Media bat ky (anh/video)",
        ])
        layout.addWidget(self.mode_combo)

        file_row = QHBoxLayout()
        self.file_input = QLineEdit()
        self.file_input.setPlaceholderText("Click Browse to select input...")
        self.file_input.setReadOnly(True)
        file_row.addWidget(self.file_input, 1)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse)
        file_row.addWidget(btn_browse)
        layout.addLayout(file_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        layout.addStretch()

        btn_row = QHBoxLayout()
        self.btn_upload = QPushButton("Upload & Process")
        self.btn_upload.setObjectName("btn_upload")
        self.btn_upload.clicked.connect(self._start_upload)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_upload)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    def _populate_users(self):
        self.user_combo.clear()
        if os.path.exists(self.db_dir):
            users = sorted(
                f[:-7] for f in os.listdir(self.db_dir)
                if f.endswith('.pickle') and not f.startswith('.')
            )
            self.user_combo.addItems(users)

    def _browse(self):
        mode = self.mode_combo.currentIndex()
        if mode == 0:
            files, _ = QFileDialog.getOpenFileNames(
                self, "Select Multiple Face Images",
                os.path.expanduser("~"),
                "Image Files (*.jpg *.jpeg *.png *.bmp *.tiff *.webp)")
            self.selected_files = files
        elif mode == 1:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Video",
                os.path.expanduser("~"),
                "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv)")
            self.selected_files = [path] if path else []
        else:
            files, _ = QFileDialog.getOpenFileNames(
                self, "Select Media Files",
                os.path.expanduser("~"),
                "Media Files (*.jpg *.jpeg *.png *.bmp *.tiff *.webp "
                "*.mp4 *.avi *.mov *.mkv *.wmv *.flv)")
            self.selected_files = files

        if self.selected_files:
            if len(self.selected_files) == 1:
                self.file_input.setText(self.selected_files[0])
            else:
                self.file_input.setText(
                    f"{len(self.selected_files)} files selected")

    def _start_upload(self):
        username  = self.user_combo.currentText().strip()
        if len(username) < 2:
            QMessageBox.warning(self, "Error",
                                "Please enter a username (min 2 characters).")
            return
        if not self.selected_files:
            QMessageBox.warning(self, "Error", "Please select at least one file.")
            return
        valid_files = [p for p in self.selected_files if os.path.exists(p)]
        if not valid_files:
            QMessageBox.warning(self, "Error", "Selected files are not valid.")
            return

        self.btn_upload.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Starting...")

        self._worker = UploadWorker(valid_files, username, self.db_dir)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_done(self, total: int, name: str):
        self.progress_bar.setValue(100)
        self.status_lbl.setText(
            f"Done. User '{name}' now has {total} face embeddings in database.")
        self.btn_upload.setEnabled(True)
        self._populate_users()
        QMessageBox.information(
            self, "Upload Complete",
            f"Successfully processed!\n"
            f"User '{name}' now has {total} total face embeddings.")

    def _on_error(self, msg: str):
        self.status_lbl.setText(f"Error: {msg}")
        self.btn_upload.setEnabled(True)
        self.progress_bar.setVisible(False)
        QMessageBox.critical(self, "Upload Error", msg)


# ── Admin panel (NEW) ─────────────────────────────────────────────────────────
class AdminDialog(QDialog):
    """Admin CRUD panel: manage users and attendance records."""

    def __init__(self, parent, db_dir: str, log_path: str,
                 on_open_upload=None, on_open_camera_register=None):
        super().__init__(parent)
        self.db_dir        = db_dir
        self.log_path      = log_path
        self.on_open_upload = on_open_upload
        self.on_open_camera_register = on_open_camera_register
        self._all_records: list = []
        self.setWindowTitle("Admin Panel")
        self.setMinimumSize(940, 640)
        self.resize(1140, 740)
        self.setStyleSheet(STYLE)
        self._build_ui()

    # ── Main layout ───────────────────────────────────────────────────────────
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        title  = QLabel("Admin Panel")
        title.setFont(QFont("Segoe UI Semibold", 18))
        header.addWidget(title)
        header.addStretch()
        layout.addLayout(header)

        tabs = QTabWidget()
        tabs.addTab(self._build_users_tab(),      "Users")
        tabs.addTab(self._build_attendance_tab(), "Attendance")
        tabs.addTab(self._build_stats_tab(),      "Statistics")
        tabs.addTab(self._build_anomaly_tab(),    "Anomalies")
        layout.addWidget(tabs)

        btn_close = QPushButton("Close Admin Panel")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    # ── Tab 1: Users ──────────────────────────────────────────────────────────
    def _build_users_tab(self) -> QWidget:
        w  = QWidget()
        vl = QVBoxLayout(w)
        vl.setContentsMargins(12, 12, 12, 12)
        vl.setSpacing(8)

        tb = QHBoxLayout()
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self._load_users)
        btn_add_upload = QPushButton("Add via Upload")
        btn_add_upload.clicked.connect(self._open_upload_flow)
        btn_add_camera = QPushButton("Add via Camera")
        btn_add_camera.clicked.connect(self._open_camera_flow)
        btn_rename  = QPushButton("Rename")
        btn_rename.clicked.connect(self._rename_user)
        btn_delete  = QPushButton("Delete")
        btn_delete.setObjectName("btn_checkout")
        btn_delete.clicked.connect(self._delete_user)
        tb.addWidget(btn_refresh)
        tb.addWidget(btn_add_upload)
        tb.addWidget(btn_add_camera)
        tb.addWidget(btn_rename)
        tb.addWidget(btn_delete)
        tb.addStretch()
        vl.addLayout(tb)

        self.users_table = QTableWidget()
        self.users_table.setColumnCount(3)
        self.users_table.setHorizontalHeaderLabels(
            ["Username", "# Embeddings", "File Size"])
        self.users_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2):
            self.users_table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.ResizeToContents)
        self.users_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.users_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.users_table.setAlternatingRowColors(True)
        vl.addWidget(self.users_table)

        self._load_users()
        return w

    def _load_users(self):
        self.users_table.setRowCount(0)
        if not os.path.exists(self.db_dir):
            return
        for filename in sorted(os.listdir(self.db_dir)):
            if not filename.endswith('.pickle'):
                continue
            name = filename[:-7]
            path = os.path.join(self.db_dir, filename)
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                n_emb    = len(data) if isinstance(data, list) else 1
                size_str = f"{os.path.getsize(path) / 1024:.1f} KB"
            except Exception:
                n_emb, size_str = 0, "?"

            row = self.users_table.rowCount()
            self.users_table.insertRow(row)
            self.users_table.setItem(row, 0, QTableWidgetItem(name))
            self.users_table.setItem(row, 1, QTableWidgetItem(str(n_emb)))
            self.users_table.setItem(row, 2, QTableWidgetItem(size_str))

    def _delete_user(self):
        row = self.users_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "Warning",
                                "Please select a user to delete.")
            return
        name  = self.users_table.item(row, 0).text()
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete user '{name}'?\nAll face embeddings will be removed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            path = os.path.join(self.db_dir, f"{name}.pickle")
            if os.path.exists(path):
                os.remove(path)
            self._load_users()
            QMessageBox.information(self, "Done", f"User '{name}' deleted.")

    def _rename_user(self):
        row = self.users_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "Warning",
                                "Please select a user to rename.")
            return
        old_name = self.users_table.item(row, 0).text()
        new_name, ok = QInputDialog.getText(
            self, "Rename User",
            f"New username for '{old_name}':", text=old_name)
        if ok and new_name.strip() and new_name.strip() != old_name:
            new_name = new_name.strip()
            old_path = os.path.join(self.db_dir, f"{old_name}.pickle")
            new_path = os.path.join(self.db_dir, f"{new_name}.pickle")
            if os.path.exists(new_path):
                QMessageBox.warning(self, "Error",
                                    f"User '{new_name}' already exists.")
                return
            os.rename(old_path, new_path)
            self._load_users()
            QMessageBox.information(
                self, "Done", f"Renamed '{old_name}' → '{new_name}'.")

    def _open_upload_flow(self):
        if callable(self.on_open_upload):
            self.on_open_upload()
            self._load_users()

    def _open_camera_flow(self):
        if callable(self.on_open_camera_register):
            self.on_open_camera_register()
            self._load_users()

    # ── Tab 2: Attendance ─────────────────────────────────────────────────────
    def _build_attendance_tab(self) -> QWidget:
        w  = QWidget()
        vl = QVBoxLayout(w)
        vl.setContentsMargins(12, 12, 12, 12)
        vl.setSpacing(8)

        # Filter row
        fr = QHBoxLayout()
        fr.addWidget(QLabel("From:"))
        self.date_from = QDateEdit()
        self.date_from.setCalendarPopup(True)
        self.date_from.setDate(QDate.currentDate().addDays(-30))
        self.date_from.setDisplayFormat("yyyy-MM-dd")
        fr.addWidget(self.date_from)

        fr.addWidget(QLabel("To:"))
        self.date_to = QDateEdit()
        self.date_to.setCalendarPopup(True)
        self.date_to.setDate(QDate.currentDate())
        self.date_to.setDisplayFormat("yyyy-MM-dd")
        fr.addWidget(self.date_to)

        fr.addWidget(QLabel("User:"))
        self.att_user_filter = QComboBox()
        self.att_user_filter.addItem("All users")
        if os.path.exists(self.db_dir):
            for fname in sorted(os.listdir(self.db_dir)):
                if fname.endswith('.pickle'):
                    self.att_user_filter.addItem(fname[:-7])
        fr.addWidget(self.att_user_filter)

        btn_filter = QPushButton("Filter")
        btn_filter.clicked.connect(self._load_attendance)
        fr.addWidget(btn_filter)
        fr.addStretch()

        btn_export = QPushButton("Export CSV")
        btn_export.clicked.connect(self._export_csv)
        fr.addWidget(btn_export)
        vl.addLayout(fr)

        # Table
        self.att_table = QTableWidget()
        self.att_table.setColumnCount(7)
        self.att_table.setHorizontalHeaderLabels(
            ["Name", "Emp ID", "Date", "Check In", "Check Out",
             "Hours", "Salary ($)"])
        self.att_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 7):
            self.att_table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.ResizeToContents)
        self.att_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.att_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self.att_table.setAlternatingRowColors(True)
        vl.addWidget(self.att_table)

        # Bottom bar
        bot = QHBoxLayout()
        btn_del = QPushButton("Delete Selected Record")
        btn_del.setObjectName("btn_checkout")
        btn_del.clicked.connect(self._delete_attendance_record)
        bot.addWidget(btn_del)
        bot.addStretch()
        self.att_count_lbl = QLabel("")
        self.att_count_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        bot.addWidget(self.att_count_lbl)
        vl.addLayout(bot)

        self._load_attendance()
        return w

    def _load_attendance(self):
        records = parse_log_file(self.log_path)
        self._all_records = records

        date_from_s = self.date_from.date().toString("yyyy-MM-dd")
        date_to_s   = self.date_to.date().toString("yyyy-MM-dd")
        user_filter = self.att_user_filter.currentText()

        filtered = [
            r for r in records
            if date_from_s <= r['date'] <= date_to_s
            and (user_filter == "All users"
                 or r['name'].lower() == user_filter.lower())
        ]
        filtered.sort(key=lambda x: (x['date'], x['check_in']), reverse=True)

        self.att_table.setRowCount(0)
        for r in filtered:
            row = self.att_table.rowCount()
            self.att_table.insertRow(row)
            self.att_table.setItem(row, 0, QTableWidgetItem(r['name']))
            self.att_table.setItem(row, 1, QTableWidgetItem(r['emp_id']))
            self.att_table.setItem(row, 2, QTableWidgetItem(r['date']))
            self.att_table.setItem(row, 3, QTableWidgetItem(r['check_in']))
            self.att_table.setItem(row, 4, QTableWidgetItem(r['check_out']))
            self.att_table.setItem(row, 5, QTableWidgetItem(r['hours']))
            self.att_table.setItem(row, 6, QTableWidgetItem(r['salary']))
            # Store emp_id for deletion
            self.att_table.item(row, 1).setData(
                Qt.ItemDataRole.UserRole, r['csv_line_no'])

        self.att_count_lbl.setText(
            f"Showing {len(filtered)} of {len(records)} records")

    def _delete_attendance_record(self):
        row = self.att_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "Warning",
                                "Please select a record to delete.")
            return
        name     = self.att_table.item(row, 0).text()
        date_str = self.att_table.item(row, 2).text()
        ci       = self.att_table.item(row, 3).text()
        emp_id   = self.att_table.item(row, 1).text()

        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Delete record: {name}  |  {date_str}  |  check-in {ci}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes:
            return

        if not os.path.exists(self.log_path):
            return

        with open(self.log_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        new_lines = []
        i = 0
        deleted = False
        while i < len(lines):
            line  = lines[i]
            parts = line.strip().split(',')
            if (not deleted and len(parts) >= 5
                    and parts[0].strip() == date_str
                    and parts[1].strip() == emp_id
                    and parts[2].strip() == ci):
                deleted = True
                i += 1
                if i < len(lines) and lines[i].strip().startswith('PAYROLL:'):
                    i += 1
                continue
            new_lines.append(line)
            i += 1

        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)

        self._load_attendance()

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Attendance CSV",
            os.path.join(os.path.expanduser("~"), "attendance_export.csv"),
            "CSV Files (*.csv)")
        if not path:
            return
        records = self._all_records or parse_log_file(self.log_path)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv_mod.writer(f)
            w.writerow(["Name", "Employee ID", "Date",
                        "Check In", "Check Out", "Hours", "Salary"])
            for r in records:
                w.writerow([r['name'], r['emp_id'], r['date'],
                            r['check_in'], r['check_out'],
                            r['hours'], r['salary']])
        QMessageBox.information(
            self, "Export Done",
            f"Exported {len(records)} records to:\n{path}")

    # ── Tab 3: Statistics ─────────────────────────────────────────────────────
    def _build_stats_tab(self) -> QWidget:
        w  = QWidget()
        vl = QVBoxLayout(w)
        vl.setContentsMargins(12, 12, 12, 12)
        vl.setSpacing(8)

        btn_refresh = QPushButton("Refresh Statistics")
        btn_refresh.clicked.connect(self._refresh_stats)
        vl.addWidget(btn_refresh)

        self._stats_scroll = QScrollArea()
        self._stats_scroll.setWidgetResizable(True)
        self._stats_scroll.setStyleSheet("QScrollArea { border: none; }")
        vl.addWidget(self._stats_scroll, 1)

        self._refresh_stats()
        return w

    def _build_anomaly_tab(self) -> QWidget:
        w = QWidget()
        vl = QVBoxLayout(w)
        vl.setContentsMargins(12, 12, 12, 12)
        vl.setSpacing(8)

        top = QHBoxLayout()
        btn_refresh = QPushButton("Refresh Anomalies")
        btn_refresh.clicked.connect(self._load_anomalies)
        top.addWidget(btn_refresh)
        top.addStretch()
        vl.addLayout(top)

        self.anomaly_table = QTableWidget()
        self.anomaly_table.setColumnCount(4)
        self.anomaly_table.setHorizontalHeaderLabels(
            ["Timestamp", "Name", "Code", "Message"])
        self.anomaly_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents)
        self.anomaly_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        self.anomaly_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents)
        self.anomaly_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch)
        self.anomaly_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.anomaly_table.setAlternatingRowColors(True)
        vl.addWidget(self.anomaly_table, 1)

        self.anomaly_count_lbl = QLabel("")
        self.anomaly_count_lbl.setStyleSheet("color:#94a3b8; font-size:11px;")
        vl.addWidget(self.anomaly_count_lbl)

        self._load_anomalies()
        return w

    def _load_anomalies(self):
        rows = parse_anomaly_logs(self.log_path)
        rows.sort(key=lambda x: x['timestamp'], reverse=True)
        self.anomaly_table.setRowCount(0)
        for r in rows:
            i = self.anomaly_table.rowCount()
            self.anomaly_table.insertRow(i)
            self.anomaly_table.setItem(i, 0, QTableWidgetItem(r['timestamp']))
            self.anomaly_table.setItem(i, 1, QTableWidgetItem(r['name']))
            self.anomaly_table.setItem(i, 2, QTableWidgetItem(r['code']))
            self.anomaly_table.setItem(i, 3, QTableWidgetItem(r['message']))
        self.anomaly_count_lbl.setText(f"Total anomalies: {len(rows)}")

    def _refresh_stats(self):
        records = parse_log_file(self.log_path)
        today   = datetime.date.today().isoformat()

        total_users   = (len([f for f in os.listdir(self.db_dir)
                               if f.endswith('.pickle')])
                         if os.path.exists(self.db_dir) else 0)
        today_records = [r for r in records if r['date'] == today]
        total_hours   = 0.0
        total_salary  = 0.0
        for r in records:
            try:
                total_hours  += float(r['hours'])
                total_salary += float(r['salary'])
            except (ValueError, TypeError):
                pass

        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setSpacing(16)

        # Stat cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)

        def make_card(label: str, value: str, color: str) -> QFrame:
            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{background:#1e293b; border:2px solid {color};"
                f" border-radius:10px; padding:12px;}}")
            c  = QVBoxLayout(card)
            lv = QLabel(value)
            lv.setFont(QFont("Segoe UI Semibold", 26))
            lv.setStyleSheet(
                f"color:{color}; background:transparent; border:none;")
            lt = QLabel(label)
            lt.setStyleSheet(
                "color:#94a3b8; font-size:12px;"
                " background:transparent; border:none;")
            c.addWidget(lv)
            c.addWidget(lt)
            return card

        cards_row.addWidget(make_card(
            "Registered Users",   str(total_users),         "#3b82f6"))
        cards_row.addWidget(make_card(
            "Total Records",      str(len(records)),         "#22c55e"))
        cards_row.addWidget(make_card(
            "Today's Records",    str(len(today_records)),   "#f59e0b"))
        cards_row.addWidget(make_card(
            "Total Hours Worked", f"{total_hours:.1f} h",    "#a78bfa"))
        cards_row.addWidget(make_card(
            "Total Salary",       f"${total_salary:.2f}",    "#f43f5e"))
        cl.addLayout(cards_row)

        lbl = QLabel("Per-User Summary")
        lbl.setFont(QFont("Segoe UI Semibold", 14))
        cl.addWidget(lbl)

        # Aggregate per user
        user_stats: dict = {}
        for r in records:
            n = r['name']
            if n not in user_stats:
                user_stats[n] = {'count': 0, 'hours': 0.0,
                                 'salary': 0.0, 'last_date': ''}
            user_stats[n]['count'] += 1
            try:
                user_stats[n]['hours']  += float(r['hours'])
                user_stats[n]['salary'] += float(r['salary'])
            except (ValueError, TypeError):
                pass
            if r['date'] > user_stats[n]['last_date']:
                user_stats[n]['last_date'] = r['date']

        tbl = QTableWidget()
        tbl.setColumnCount(5)
        tbl.setHorizontalHeaderLabels(
            ["Name", "Records", "Total Hours", "Total Salary ($)", "Last Date"])
        tbl.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 5):
            tbl.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.ResizeToContents)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setAlternatingRowColors(True)

        for name, s in sorted(user_stats.items()):
            row = tbl.rowCount()
            tbl.insertRow(row)
            tbl.setItem(row, 0, QTableWidgetItem(name))
            tbl.setItem(row, 1, QTableWidgetItem(str(s['count'])))
            tbl.setItem(row, 2, QTableWidgetItem(f"{s['hours']:.2f}"))
            tbl.setItem(row, 3, QTableWidgetItem(f"{s['salary']:.2f}"))
            tbl.setItem(row, 4, QTableWidgetItem(s['last_date']))

        cl.addWidget(tbl, 1)
        self._stats_scroll.setWidget(content)


# ── Main window ───────────────────────────────────────────────────────────────
class App(QMainWindow):
    # ---------------------------------------------------------------------
    # Attendance timing config (EDIT THESE VALUES TO CONTROL BEHAVIOR)
    # ---------------------------------------------------------------------
    AUTO_CHECKIN_DWELL_SECONDS   = 2.0    # hold face this long to auto check-in
    AUTO_CHECKOUT_DWELL_SECONDS  = 2.0    # hold face this long to auto check-out
    AUTO_PERSON_COOLDOWN_SECONDS = 30.0   # ignore same person for this duration
    AUTO_RECOG_INTERVAL_MS       = 1000   # recognition loop interval
    LIVE_ANALYSIS_INTERVAL_MS    = 450    # live bbox/name/emotion refresh
    LIVE_RESULT_TTL_SECONDS      = 1.0    # ignore stale overlay results
    EMOTION_MIN_CONFIDENCE       = 0.45   # suppress weak emotion predictions
    MIN_WORK_SESSION_MINUTES     = 1      # abnormal if checkout too soon after checkin
    UNKNOWN_ALERT_COOLDOWN_SEC   = 8.0    # suppress frequent unknown alerts

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Timekeeping - Face Attendance")
        self.resize(1200, 680)
        self.setStyleSheet(STYLE)

        self.cap = cv2.VideoCapture(0)

        self.db_dir   = os.path.join(os.path.dirname(__file__), 'db')
        os.makedirs(self.db_dir, exist_ok=True)
        self.log_path = os.path.join(os.path.dirname(__file__), 'log.txt')

        self.payroll_config = PayrollConfig(
            regular_hourly_rate=20.0,
            overtime_multiplier=1.5,
            overtime_threshold=40.0,
            lunch_break_hours=0.5,
            pay_period_days=14
        )
        self.payroll_calculator = PayrollCalculator(
            self.log_path, self.payroll_config)
        self.emotion_recognizer = EmotionRecognizer(os.path.dirname(__file__))

        # ── Auto check-in state ──────────────────────────────────────────────
        self.latest_frame:    object = None
        self._auto_mode       = True          # auto check-in/out enabled by default
        self._auto_state      = "idle"        # "idle" | "countdown" | "acting"
        self._auto_name:      object = None
        self._auto_action_at: float  = 0.0   # UNIX timestamp when to fire
        self._cooldown_map:   dict   = {}     # name → expiry UNIX timestamp
        self._last_unknown_alert_at: float = 0.0
        self._recog_worker           = None
        self._recog_busy             = False
        self._live_face_worker       = None
        self._live_analysis_enabled  = True
        self._live_face_busy         = False
        self._last_live_analysis_at  = 0.0
        self._live_face_result       = None
        self._emotion_worker         = None
        self._emotion_busy           = False
        self._pending_emotion_context = None
        self._checked_in:     set    = set()  # currently checked-in users
        self._latest_emotion_label   = "N/A"
        self._latest_emotion_conf    = 0.0

        # Notification overlay on camera
        self._notif_text:   str   = ""
        self._notif_expiry: float = 0.0
        self._notif_color         = (0, 200, 0)  # BGR

        self._load_checkin_status()
        self._build_ui()

        # Camera timer (20 ms ≈ 50 fps)
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._process_frame)
        self._cam_timer.start(20)

        # Clock
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start(1000)
        self._tick_clock()

        # Auto-recognition trigger
        self._auto_timer = QTimer(self)
        self._auto_timer.timeout.connect(self._trigger_auto_recog)
        self._auto_timer.start(self.AUTO_RECOG_INTERVAL_MS)

        self._load_recent_activity()

    def _format_emotion(self, label: str, confidence: float) -> str:
        if not label or label in ("unavailable", "no_face", "error", "N/A"):
            return "N/A"
        pretty = label.replace("_", " ").title()
        if confidence > 0:
            return f"{pretty} ({confidence * 100:.0f}%)"
        return pretty

    def _normalize_emotion_result(self, label: str,
                                  confidence: float) -> Tuple[str, float]:
        if not label or label in ("unavailable", "no_face", "error", "N/A"):
            return "N/A", 0.0
        if confidence < self.EMOTION_MIN_CONFIDENCE:
            return "uncertain", confidence
        return label, confidence

    def _emotion_tag(self, label: str, confidence: float) -> str:
        display_label, _ = self._normalize_emotion_result(label, confidence)
        if display_label == "N/A":
            return ""
        return display_label.replace("_", " ").title()

    def _set_latest_emotion(self, label: str, confidence: float):
        self._latest_emotion_label = label
        self._latest_emotion_conf = confidence
        self.emotion_live_lbl.setText(
            f"Last emotion: {self._format_emotion(label, confidence)}"
        )

    def _get_live_face_snapshot(self, expected_name: str = None):
        result = self._live_face_result
        if not isinstance(result, dict):
            return None
        if time.time() - result.get("timestamp", 0) > self.LIVE_RESULT_TTL_SECONDS:
            return None
        if expected_name and result.get("name") != expected_name:
            return None
        return result

    def _resolve_current_name(self) -> str:
        snapshot = self._get_live_face_snapshot()
        if snapshot:
            name = snapshot.get("name")
            if name:
                return name
        rgb_frame = prepare_face_image(self.latest_frame)
        return util.recognize(rgb_frame, self.db_dir, tolerance=0.5)

    def _log_emotion_event(self, name: str, action: str,
                           label: str, confidence: float):
        if label in ("unavailable", "no_face", "error", "N/A"):
            return
        stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(
                f"EMOTION: {stamp},{name},{action},{label},{confidence:.4f}\n"
            )

    def _start_emotion_capture(self, name: str, action: str):
        snapshot = self._get_live_face_snapshot(expected_name=name)
        if snapshot:
            raw_label = snapshot.get("emotion_label", "N/A")
            raw_conf = float(snapshot.get("emotion_conf", 0.0))
            display_label, display_conf = self._normalize_emotion_result(
                raw_label, raw_conf)
            self._set_latest_emotion(display_label, display_conf)
            self._log_emotion_event(name, action, raw_label, raw_conf)
            self.statusBar().showMessage(
                f"{action.upper()} {name} | Emotion: "
                f"{self._format_emotion(display_label, display_conf)}",
                5000
            )
            return

        if self.latest_frame is None:
            self._set_latest_emotion("N/A", 0.0)
            return
        if not self.emotion_recognizer.is_available:
            self._set_latest_emotion("unavailable", 0.0)
            return
        if self._emotion_busy:
            return

        self._emotion_busy = True
        self._pending_emotion_context = (name, action)
        worker = EmotionWorker(self.emotion_recognizer, self.latest_frame.copy())
        worker.done.connect(self._on_emotion_ready)
        self._emotion_worker = worker
        worker.start()

    def _on_emotion_ready(self, label: str, confidence: float):
        self._emotion_busy = False
        context = self._pending_emotion_context
        self._pending_emotion_context = None

        display_label, display_conf = self._normalize_emotion_result(
            label, confidence)

        self._set_latest_emotion(display_label, display_conf)

        if context and label not in ("unavailable", "no_face", "error"):
            name, action = context
            self._log_emotion_event(name, action, label, confidence)
            self.statusBar().showMessage(
                f"{action.upper()} {name} | Emotion: "
                f"{self._format_emotion(display_label, display_conf)}",
                5000
            )

    def _maybe_start_live_face_analysis(self):
        if (self.latest_frame is None or self._live_face_busy
                or not self._live_analysis_enabled):
            return
        now = time.time()
        if (now - self._last_live_analysis_at) * 1000 < self.LIVE_ANALYSIS_INTERVAL_MS:
            return

        self._live_face_busy = True
        self._last_live_analysis_at = now
        worker = LiveFaceAnalysisWorker(
            self.latest_frame.copy(),
            self.db_dir,
            self.emotion_recognizer,
            tolerance=0.5,
        )
        worker.analyzed.connect(self._on_live_face_analyzed)
        self._live_face_worker = worker
        worker.start()

    def _on_live_face_analyzed(self, result: object):
        self._live_face_busy = False
        if not isinstance(result, dict):
            return

        self._live_face_result = result
        if result.get("boxes"):
            display_label, display_conf = self._normalize_emotion_result(
                result.get("emotion_label", "N/A"),
                float(result.get("emotion_conf", 0.0)),
            )
            self._set_latest_emotion(display_label, display_conf)
        else:
            self._set_latest_emotion("N/A", 0.0)

    def _draw_face_box(self, frame: np.ndarray, box: tuple,
                       label: str, color: tuple, thickness: int = 2):
        top, right, bottom, left = box
        h, w = frame.shape[:2]
        top = max(0, min(h - 1, top))
        bottom = max(0, min(h - 1, bottom))
        left = max(0, min(w - 1, left))
        right = max(0, min(w - 1, right))
        if right <= left or bottom <= top:
            return

        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
        if not label:
            return

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.58
        text_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            label, font, font_scale, text_thickness)
        text_x = left
        label_top = top - text_h - baseline - 8
        if label_top < 0:
            label_top = top + 4
        label_bottom = label_top + text_h + baseline + 8
        label_right = min(w - 1, text_x + text_w + 12)

        cv2.rectangle(
            frame,
            (text_x, label_top),
            (label_right, label_bottom),
            color,
            -1,
        )
        text_y = label_bottom - baseline - 4
        cv2.putText(
            frame, label, (text_x + 6, text_y), font, font_scale,
            (255, 255, 255), text_thickness, cv2.LINE_AA
        )

    def _draw_live_face_overlay(self, frame: np.ndarray):
        result = self._get_live_face_snapshot()
        if not result:
            return

        boxes = result.get("boxes") or []
        primary_box = result.get("primary_box")
        name = result.get("name", "")
        emotion_label = result.get("emotion_label", "N/A")
        emotion_conf = float(result.get("emotion_conf", 0.0))
        has_multiple_faces = len(boxes) > 1

        for box in boxes:
            label = "Face"
            color = (120, 120, 120)
            thickness = 2

            if box == primary_box:
                display_name = "Unknown"
                if name and name not in ("unknown_person", "no_persons_found"):
                    display_name = name

                label = display_name
                emotion_tag = self._emotion_tag(emotion_label, emotion_conf)
                if emotion_tag:
                    label = f"{label} | {emotion_tag}"
                if has_multiple_faces:
                    label = f"{label} | Multi"

                if has_multiple_faces:
                    color = (0, 165, 255)
                elif display_name == "Unknown":
                    color = (0, 165, 255)
                else:
                    color = (0, 190, 0)
                thickness = 3

            self._draw_face_box(frame, box, label, color, thickness)

    # ── Persisted check-in status ─────────────────────────────────────────────
    def _checkin_status_path(self) -> str:
        return os.path.join(self.db_dir, 'checkin_status.json')

    def _load_checkin_status(self):
        path  = self._checkin_status_path()
        today = datetime.date.today().isoformat()
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for name, info in data.items():
                    if (info.get('date') == today
                            and info.get('action') == 'in'):
                        self._checked_in.add(name)
            except Exception:
                pass

    def _save_checkin_status(self, name: str, action: str):
        path  = self._checkin_status_path()
        today = datetime.date.today().isoformat()
        data  = {}
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception:
                pass
        data[name] = {
            'action':    action,
            'date':      today,
            'timestamp': datetime.datetime.now().isoformat(),
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 8)
        root.setSpacing(10)

        # Header
        header = QHBoxLayout()
        title  = QLabel("Face Attendance")
        title.setFont(QFont("Segoe UI Semibold", 20))
        self.clock_label = QLabel("--:--:--")
        self.clock_label.setFont(QFont("Segoe UI Semibold", 16))
        self.clock_label.setStyleSheet("color:#94a3b8;")
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.clock_label)
        root.addLayout(header)

        # Body
        body = QHBoxLayout()
        body.setSpacing(16)

        # Webcam column
        cam_col = QVBoxLayout()
        cam_col.setSpacing(6)
        cam_title = QLabel("Live Camera")
        cam_title.setFont(QFont("Segoe UI Semibold", 14))
        cam_col.addWidget(cam_title)

        self.webcam_label = QLabel()
        self.webcam_label.setFixedSize(640, 480)
        self.webcam_label.setStyleSheet(
            "background:#000; border:2px solid #334155;")
        self.webcam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cam_col.addWidget(self.webcam_label)
        cam_col.addStretch()
        body.addLayout(cam_col, 3)

        # Sidebar
        sidebar = QVBoxLayout()
        sidebar.setSpacing(6)

        # ── Auto mode toggle ──────────────────────────────────────────────────
        self.btn_auto_toggle = QPushButton("Auto Mode: ON")
        self.btn_auto_toggle.setObjectName("btn_auto_on")
        self.btn_auto_toggle.setMinimumHeight(44)
        self.btn_auto_toggle.clicked.connect(self._toggle_auto_mode)
        sidebar.addWidget(self.btn_auto_toggle)

        self.auto_status_lbl = QLabel(
            "Auto check-in/out active - look at camera")
        self.auto_status_lbl.setStyleSheet(
            "color:#22c55e; font-size:11px; padding:2px;")
        self.auto_status_lbl.setWordWrap(True)
        sidebar.addWidget(self.auto_status_lbl)

        self.auto_cfg_lbl = QLabel(
            f"Config: IN {self.AUTO_CHECKIN_DWELL_SECONDS}s | "
            f"OUT {self.AUTO_CHECKOUT_DWELL_SECONDS}s | "
            f"Cooldown {self.AUTO_PERSON_COOLDOWN_SECONDS}s")
        self.auto_cfg_lbl.setStyleSheet("color:#94a3b8; font-size:10px;")
        self.auto_cfg_lbl.setWordWrap(True)
        sidebar.addWidget(self.auto_cfg_lbl)

        emotion_status = (
            "Ready"
            if self.emotion_recognizer.is_available
            else self.emotion_recognizer.error_message
        )
        self.emotion_model_lbl = QLabel(f"Emotion model: {emotion_status}")
        self.emotion_model_lbl.setStyleSheet("color:#94a3b8; font-size:10px;")
        self.emotion_model_lbl.setWordWrap(True)
        sidebar.addWidget(self.emotion_model_lbl)

        self.emotion_live_lbl = QLabel("Last emotion: N/A")
        self.emotion_live_lbl.setStyleSheet("color:#cbd5e1; font-size:11px;")
        self.emotion_live_lbl.setWordWrap(True)
        sidebar.addWidget(self.emotion_live_lbl)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color:#334155;")
        sidebar.addWidget(sep)

        # Manual fallback
        manual_lbl = QLabel("Manual Actions")
        manual_lbl.setFont(QFont("Segoe UI Semibold", 12))
        sidebar.addWidget(manual_lbl)

        self.btn_checkin = QPushButton("Check In")
        self.btn_checkin.setObjectName("btn_checkin")
        self.btn_checkin.setMinimumHeight(40)
        self.btn_checkin.clicked.connect(self.login)
        sidebar.addWidget(self.btn_checkin)

        self.btn_checkout = QPushButton("Check Out")
        self.btn_checkout.setObjectName("btn_checkout")
        self.btn_checkout.setMinimumHeight(40)
        self.btn_checkout.clicked.connect(self.logout)
        sidebar.addWidget(self.btn_checkout)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.HLine)
        sep2.setStyleSheet("color:#334155;")
        sidebar.addWidget(sep2)

        util_lbl = QLabel("Utilities")
        util_lbl.setFont(QFont("Segoe UI Semibold", 12))
        sidebar.addWidget(util_lbl)

        self.btn_register = QPushButton("Register New User")
        self.btn_register.setMinimumHeight(40)
        self.btn_register.clicked.connect(self.register_new_user)
        sidebar.addWidget(self.btn_register)

        self.btn_history = QPushButton("My Attendance History")
        self.btn_history.setMinimumHeight(40)
        self.btn_history.clicked.connect(self.open_user_history)
        sidebar.addWidget(self.btn_history)

        self.btn_upload = QPushButton("Upload Face Data")
        self.btn_upload.setObjectName("btn_upload")
        self.btn_upload.setMinimumHeight(40)
        self.btn_upload.clicked.connect(self.open_upload_dialog)
        sidebar.addWidget(self.btn_upload)

        self.btn_admin = QPushButton("Admin Panel")
        self.btn_admin.setObjectName("btn_admin")
        self.btn_admin.setMinimumHeight(40)
        self.btn_admin.clicked.connect(self.open_admin_panel)
        sidebar.addWidget(self.btn_admin)

        # Recent activity
        recent_title = QLabel("Recent Activity")
        recent_title.setFont(QFont("Segoe UI Semibold", 12))
        recent_title.setContentsMargins(0, 8, 0, 2)
        sidebar.addWidget(recent_title)

        self.recent_list = QListWidget()
        self.recent_list.setFont(QFont("Segoe UI", 10))
        sidebar.addWidget(self.recent_list, 1)

        body.addLayout(sidebar, 2)
        root.addLayout(body, 1)

        self.statusBar().showMessage("Ready  |  Auto Mode: ON")

    # ── Camera ────────────────────────────────────────────────────────────────
    def _process_frame(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return
        frame = cv2.flip(frame, 1)
        self.latest_frame = frame.copy()   # unmodified, used for recognition

        display = frame.copy()
        now     = time.time()
        h, w    = display.shape[:2]
        self._maybe_start_live_face_analysis()
        self._draw_live_face_overlay(display)

        # ── Auto-countdown overlay ────────────────────────────────────────────
        if (self._auto_mode
                and self._auto_state == "countdown"
                and self._auto_name):
            remaining    = self._auto_action_at - now
            is_checkin   = self._auto_name not in self._checked_in
            action_label = "CHECK IN" if is_checkin else "CHECK OUT"
            bar_color    = (0, 160, 0) if is_checkin else (0, 0, 200)

            if remaining > 0:
                ov = display.copy()
                cv2.rectangle(ov, (0, 0), (w, 135), (0, 0, 0), -1)
                cv2.addWeighted(ov, 0.65, display, 0.35, 0, display)

                cv2.putText(display,
                            f"{action_label}:  {self._auto_name}",
                            (14, 44), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(display,
                            f"Hold still  {remaining:.1f}s",
                            (14, 82), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, (200, 200, 200), 1, cv2.LINE_AA)

                bar_max = w - 28
                dwell_s = self._current_dwell_seconds()
                fill    = int(bar_max * (1.0 - remaining / dwell_s))
                fill    = max(0, min(fill, bar_max))
                cv2.rectangle(display, (14, 98),  (14 + bar_max, 122),
                              (50, 50, 50), -1)
                cv2.rectangle(display, (14, 98),  (14 + fill, 122),
                              bar_color, -1)
                cv2.rectangle(display, (14, 98),  (14 + bar_max, 122),
                              (100, 100, 100), 1)

            elif self._auto_state == "countdown":
                # Countdown just expired → fire (guard against repeated calls)
                self._auto_state = "acting"
                fired_name       = self._auto_name
                self._auto_name  = None
                QTimer.singleShot(0, lambda n=fired_name:
                                  self._do_auto_action(n))

        # ── Post-action notification overlay ──────────────────────────────────
        if now < self._notif_expiry and self._notif_text:
            nv = display.copy()
            cv2.rectangle(nv, (0, h - 75), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(nv, 0.75, display, 0.25, 0, display)
            cv2.putText(display, self._notif_text,
                        (14, h - 22), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, self._notif_color, 2, cv2.LINE_AA)

        self.webcam_label.setPixmap(frame_to_pixmap(display, 640, 480))

    # ── Clock ─────────────────────────────────────────────────────────────────
    def _tick_clock(self):
        self.clock_label.setText(
            datetime.datetime.now().strftime('%Y-%m-%d  %H:%M:%S'))

    def _load_recent_activity(self):
        try:
            if os.path.exists(self.log_path):
                with open(self.log_path, 'r', encoding='utf-8') as f:
                    lines = [ln.strip() for ln in f if ln.strip()]
                self.recent_list.clear()
                for line in reversed(lines[-20:]):
                    self.recent_list.addItem(line)
        except Exception:
            pass

    # ── Anti-spoof wrapper ────────────────────────────────────────────────────
    def _anti_spoof(self) -> int:
        if self.latest_frame is None:
            return 0
        return test(
            image=self.latest_frame,
            model_dir=os.path.join(
                os.path.dirname(__file__),
                'Silent-Face-Anti-Spoofing', 'resources', 'anti_spoof_models'),
            device_id=0
        )

    # ── Auto mode ─────────────────────────────────────────────────────────────
    def _toggle_auto_mode(self):
        self._auto_mode = not self._auto_mode
        if self._auto_mode:
            self.btn_auto_toggle.setText("Auto Mode: ON")
            self.btn_auto_toggle.setObjectName("btn_auto_on")
            self.auto_status_lbl.setText(
                "Auto check-in/out active - look at camera")
            self.auto_status_lbl.setStyleSheet(
                "color:#22c55e; font-size:11px; padding:2px;")
            self.statusBar().showMessage("Auto Mode: ON")
        else:
            self._auto_state = "idle"
            self._auto_name  = None
            self.btn_auto_toggle.setText("Auto Mode: OFF")
            self.btn_auto_toggle.setObjectName("btn_auto_off")
            self.auto_status_lbl.setText(
                "Auto mode disabled - use manual buttons")
            self.auto_status_lbl.setStyleSheet(
                "color:#94a3b8; font-size:11px; padding:2px;")
            self.statusBar().showMessage("Auto Mode: OFF")
        self.btn_auto_toggle.style().unpolish(self.btn_auto_toggle)
        self.btn_auto_toggle.style().polish(self.btn_auto_toggle)

    def _trigger_auto_recog(self):
        """Fires every AUTO_RECOG_INTERVAL_MS ms. Launches a background recognition."""
        if not self._auto_mode:
            return
        if self.latest_frame is None or self._recog_busy:
            return
        if self._auto_state == "acting":
            return

        # Abnormal case: multiple faces in frame can cause wrong attendance.
        snapshot = self._get_live_face_snapshot()
        if snapshot:
            face_count = len(snapshot.get("boxes") or [])
            if face_count > 1:
                self._record_anomaly(
                    "MULTI_FACE",
                    "MULTI_FACE_FRAME",
                    f"Detected {face_count} faces in one frame")
                return
            if face_count == 1:
                name = snapshot.get("name") or "unknown_person"
                self._on_auto_recognized(name)
                return
            self._on_auto_recognized('no_persons_found')
            return

        try:
            small = cv2.resize(self.latest_frame, (0, 0), fx=0.5, fy=0.5)
            with util.FACE_MODEL_LOCK:
                face_count = len(face_recognition.face_locations(small))
            if face_count > 1:
                self._record_anomaly(
                    "MULTI_FACE",
                    "MULTI_FACE_FRAME",
                    f"Detected {face_count} faces in one frame")
                return
        except Exception:
            pass

        self._recog_busy = True
        worker = AutoRecognizeWorker(
            self.latest_frame.copy(), self.db_dir, tolerance=0.5)
        worker.recognized.connect(self._on_auto_recognized)
        self._recog_worker = worker
        worker.start()

    def _on_auto_recognized(self, name: str):
        """Called on main thread when background recognition completes."""
        self._recog_busy = False
        now = time.time()

        if name == 'no_persons_found':
            # No face in frame → cancel any active countdown
            if self._auto_state == "countdown":
                self._auto_state = "idle"
                self._auto_name  = None
            return

        if name == 'unknown_person':
            # Face present but not in DB → keep current state unchanged
            if now - self._last_unknown_alert_at >= self.UNKNOWN_ALERT_COOLDOWN_SEC:
                self._last_unknown_alert_at = now
                self._show_notification("Unknown person", color=(0, 165, 255), duration=1.8)
            return

        # Known person: respect cooldown
        if self._cooldown_map.get(name, 0) > now:
            return

        # Start or update countdown
        if self._auto_state == "idle":
            self._auto_state     = "countdown"
            self._auto_name      = name
            self._auto_action_at = now + self._current_dwell_seconds(name)
        elif self._auto_state == "countdown" and self._auto_name != name:
            # Different person appeared — restart countdown for new person
            self._auto_name      = name
            self._auto_action_at = now + self._current_dwell_seconds(name)
        # If same person continues: timer keeps counting unchanged

    def _current_dwell_seconds(self, name: str = None) -> float:
        if name and name in self._checked_in:
            return self.AUTO_CHECKOUT_DWELL_SECONDS
        return self.AUTO_CHECKIN_DWELL_SECONDS

    def _last_checkin_minutes(self, name: str) -> float:
        path = self._checkin_status_path()
        if not os.path.exists(path):
            return -1.0
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            info = data.get(name, {})
            if info.get('action') != 'in':
                return -1.0
            ts = info.get('timestamp')
            if not ts:
                return -1.0
            t0 = datetime.datetime.fromisoformat(ts)
            return (datetime.datetime.now() - t0).total_seconds() / 60.0
        except Exception:
            return -1.0

    def _record_anomaly(self, name: str, code: str, message: str):
        stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"ANOMALY: {stamp},{name},{code},{message}\n")
        self._show_notification(f"Anomaly: {message}", color=(0, 80, 220), duration=2.5)
        self.statusBar().showMessage(f"Anomaly [{code}] {name}: {message}")
        self._load_recent_activity()

    def _do_auto_action(self, name: str):
        """Perform check-in or check-out for `name` after dwell timer fires."""
        now = time.time()
        self._auto_state = "idle"
        self._auto_name  = None
        self._cooldown_map[name] = now + self.AUTO_PERSON_COOLDOWN_SECONDS

        if self._anti_spoof() != 1:
            self._record_anomaly(name, "SPOOF_BLOCKED", "Spoofing detected")
            self._show_notification("Spoofing detected", color=(0, 60, 220))
            self.statusBar().showMessage("Spoofing detected - action blocked")
            return

        if name in self._checked_in:
            mins = self._last_checkin_minutes(name)
            if 0 <= mins < self.MIN_WORK_SESSION_MINUTES:
                self._record_anomaly(
                    name,
                    "TOO_FAST_CHECKOUT",
                    f"Checkout too soon ({mins:.1f} min < {self.MIN_WORK_SESSION_MINUTES} min)")
                return
            self.payroll_calculator.process_attendance(
                name, 'out', datetime.datetime.now())
            self._start_emotion_capture(name, 'out')
            self._checked_in.discard(name)
            self._save_checkin_status(name, 'out')
            self._show_notification(f"Checked OUT: {name}",
                                    color=(68, 68, 220))
            self.statusBar().showMessage(f"Auto checked OUT: {name}")
        else:
            self.payroll_calculator.process_attendance(
                name, 'in', datetime.datetime.now())
            self._start_emotion_capture(name, 'in')
            self._checked_in.add(name)
            self._save_checkin_status(name, 'in')
            self._show_notification(f"Checked IN: {name}",
                                    color=(0, 160, 0))
            self.statusBar().showMessage(f"Auto checked IN: {name}")

        self._load_recent_activity()

    def _show_notification(self, text: str,
                           color: tuple = (0, 200, 0),
                           duration: float = 3.0):
        """Display `text` as camera overlay for `duration` seconds."""
        self._notif_text   = text
        self._notif_color  = color
        self._notif_expiry = time.time() + duration

    # ── Manual actions ────────────────────────────────────────────────────────
    def login(self):
        if self.latest_frame is None:
            return
        if self._anti_spoof() == 1:
            name = self._resolve_current_name()
            if name in ('unknown_person', 'no_persons_found'):
                QMessageBox.warning(self, "Unknown User",
                                    "Unknown user. Please register or try again.")
            else:
                if name in self._checked_in:
                    self._record_anomaly(name, "DUPLICATE_CHECKIN", "Already checked in")
                    QMessageBox.warning(self, "Already Checked In",
                                        f"{name} is already checked in.")
                    return
                QMessageBox.information(self, "Welcome!", f"Welcome, {name}!")
                self.payroll_calculator.process_attendance(
                    name, 'in', datetime.datetime.now())
                self._start_emotion_capture(name, 'in')
                self._checked_in.add(name)
                self._save_checkin_status(name, 'in')
                self._cooldown_map[name] = time.time() + self.AUTO_PERSON_COOLDOWN_SECONDS
                self.statusBar().showMessage(f"Checked in: {name}")
                self._load_recent_activity()
        else:
            self._record_anomaly("UNKNOWN", "SPOOF_BLOCKED", "Manual check-in spoof blocked")
            QMessageBox.warning(self, "Spoofing Detected", "You are fake!")

    def logout(self):
        if self.latest_frame is None:
            return
        if self._anti_spoof() == 1:
            name = self._resolve_current_name()
            if name in ('unknown_person', 'no_persons_found'):
                QMessageBox.warning(self, "Unknown User",
                                    "Unknown user. Please register or try again.")
            else:
                if name not in self._checked_in:
                    self._record_anomaly(name, "CHECKOUT_WITHOUT_CHECKIN",
                                         "Checkout requested without active checkin")
                    QMessageBox.warning(self, "No Active Check-in",
                                        f"{name} does not have an active check-in.")
                    return
                mins = self._last_checkin_minutes(name)
                if 0 <= mins < self.MIN_WORK_SESSION_MINUTES:
                    self._record_anomaly(
                        name,
                        "TOO_FAST_CHECKOUT",
                        f"Checkout too soon ({mins:.1f} min < {self.MIN_WORK_SESSION_MINUTES} min)")
                    QMessageBox.warning(
                        self,
                        "Abnormal Checkout",
                        f"Checkout too soon: {mins:.1f} minutes since check-in.")
                    return
                QMessageBox.information(self, "Goodbye!", f"Goodbye, {name}!")
                self.payroll_calculator.process_attendance(
                    name, 'out', datetime.datetime.now())
                self._start_emotion_capture(name, 'out')
                self._checked_in.discard(name)
                self._save_checkin_status(name, 'out')
                self._cooldown_map[name] = time.time() + self.AUTO_PERSON_COOLDOWN_SECONDS
                self.statusBar().showMessage(f"Checked out: {name}")
                self._load_recent_activity()
        else:
            self._record_anomaly("UNKNOWN", "SPOOF_BLOCKED", "Manual check-out spoof blocked")
            QMessageBox.warning(self, "Spoofing Detected", "You are fake!")

    def register_new_user(self):
        self._cam_timer.stop()
        self._auto_timer.stop()
        dialog = RegisterDialog(self, self.cap, self.db_dir)
        dialog.exec()
        self._cam_timer.start(20)
        self._auto_timer.start(self.AUTO_RECOG_INTERVAL_MS)

    def open_upload_dialog(self):
        # Pause auto-recognition during upload to avoid concurrent heavy
        # face processing (camera loop + upload worker) on the same models.
        was_auto_mode = self._auto_mode
        was_live_analysis_enabled = self._live_analysis_enabled
        self._auto_mode = False
        self._auto_state = "idle"
        self._auto_name = None
        self._live_analysis_enabled = False
        self._auto_timer.stop()
        self.statusBar().showMessage(
            "Upload mode: auto-recognition and live analysis paused")

        try:
            dlg = UploadDataDialog(self, self.db_dir)
            dlg.exec()
        finally:
            self._auto_mode = was_auto_mode
            self._live_analysis_enabled = was_live_analysis_enabled
            self._auto_timer.start(self.AUTO_RECOG_INTERVAL_MS)
            if self._auto_mode:
                self.statusBar().showMessage("Auto Mode: ON")
            else:
                self.statusBar().showMessage("Auto Mode: OFF")

    def open_admin_panel(self):
        dlg = AdminDialog(
            self,
            self.db_dir,
            self.log_path,
            on_open_upload=self.open_upload_dialog,
            on_open_camera_register=self.register_new_user,
        )
        dlg.exec()
        self._load_recent_activity()

    def open_user_history(self):
        dlg = UserHistoryDialog(self, self.log_path)
        dlg.exec()

    def closeEvent(self, event):
        self._cam_timer.stop()
        self._auto_timer.stop()
        self.cap.release()
        super().closeEvent(event)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = App()
    window.show()
    sys.exit(app.exec())
