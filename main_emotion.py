import os
import datetime
import sys
import time
import json
import re
import csv as csv_mod
import pickle
import numpy as np
import pandas as pd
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
# Giả sử bạn có file util.py và Silent-Face-Anti-Spoofing như code gốc

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
except Exception as e:
    torch = None
    print(f"Warning: PyTorch unavailable: {e}")

# ── Student Attendance Manager (Thay thế Payroll) ───────────────────────────
class StudentAttendanceManager:
    def __init__(self, log_path: str):
        self.log_path = log_path
        self.attendance_data: list = []  # Dùng để xuất Excel nhanh

    def record_attendance(self, student_id: str, full_name: str, class_name: str,
                          action: str, emotion: str = "N/A", confidence: float = 0.0):
        now = datetime.datetime.now()
        record = {
            "Date": now.strftime("%Y-%m-%d"),
            "Time": now.strftime("%H:%M:%S"),
            "Student_ID": student_id,
            "Full_Name": full_name,
            "Class": class_name,
            "Action": "Check In" if action == "in" else "Check Out",
            "Emotion": emotion,
            "Confidence (%)": round(confidence * 100, 2),
        }
        self.attendance_data.append(record)

        # Ghi log.txt để tương thích với code cũ
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"{record['Date']},{student_id},{full_name},{class_name},"
                    f"{action},{emotion},{confidence:.4f}\n")

    def export_to_excel(self, output_path: Optional[str] = None) -> str:
        if not self.attendance_data:
            return "Không có dữ liệu để xuất!"

        df = pd.DataFrame(self.attendance_data)

        if output_path is None:
            date_str = datetime.date.today().strftime("%Y-%m-%d")
            output_path = f"DIEM_DANH_HOC_SINH_{date_str}.xlsx"

        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name="DiemDanh")
            wb = writer.book
            ws = writer.sheets["DiemDanh"]

            # Format header
            header_font = Font(bold=True, color="FFFFFF")
            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            for cell in ws[1]:
                cell.font = header_font
                cell.fill = header_fill

        return output_path

    def clear_today_data(self):
        today = datetime.date.today().isoformat()
        self.attendance_data = [r for r in self.attendance_data if r["Date"] != today]


# ── EmotionRecognizer (giữ nguyên từ code gốc) ─────────────────────────────
class EmotionRecognizer:
    DEFAULT_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.model = None
        self.device = None
        self.labels = list(self.DEFAULT_LABELS)
        self.model_path = os.path.join(base_dir, "models", "emotion_mobilenetv2.pth")
        # ... (giữ nguyên toàn bộ code EmotionRecognizer từ code gốc bạn đưa)
        # Tôi rút gọn để code ngắn, bạn copy phần đầy đủ từ code cũ vào đây

    def predict(self, frame: np.ndarray) -> Tuple[str, float]:
        # ... (giữ nguyên logic predict)
        if not self.is_available:
            return "unavailable", 0.0
        # ... return label, confidence


# ── Các Worker (EmbeddingWorker, AutoRecognizeWorker, EmotionWorker, UploadWorker)
# Giữ nguyên như code gốc của bạn (EmbeddingWorker, AutoRecognizeWorker, EmotionWorker, UploadWorker)
# Tôi không copy lại toàn bộ để tránh dài, bạn copy nguyên từ code bạn gửi.

# ── Main Application ────────────────────────────────────────────────────────
class App(QMainWindow):
    AUTO_CHECKIN_DWELL_SECONDS = 2.0
    AUTO_CHECKOUT_DWELL_SECONDS = 2.0
    AUTO_PERSON_COOLDOWN_SECONDS = 30.0
    AUTO_RECOG_INTERVAL_MS = 1000
    EMOTION_MIN_CONFIDENCE = 0.45

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hệ Thống Điểm Danh Học Sinh - Nhận Diện Khuôn Mặt & Cảm Xúc")
        self.resize(1250, 720)
        self.setStyleSheet(STYLE)  # Giữ STYLE từ code gốc

        self.cap = cv2.VideoCapture(0)
        self.db_dir = os.path.join(os.path.dirname(__file__), 'db_students')
        os.makedirs(self.db_dir, exist_ok=True)
        self.log_path = os.path.join(os.path.dirname(__file__), 'attendance_log.txt')

        self.attendance_manager = StudentAttendanceManager(self.log_path)
        self.emotion_recognizer = EmotionRecognizer(os.path.dirname(__file__))

        # State
        self.latest_frame = None
        self._auto_mode = True
        self._checked_in = set()
        self._latest_emotion_label = "N/A"
        self._latest_emotion_conf = 0.0

        self._build_ui()
        self._cam_timer = QTimer(self)
        self._cam_timer.timeout.connect(self._process_frame)
        self._cam_timer.start(20)

        self._auto_timer = QTimer(self)
        self._auto_timer.timeout.connect(self._trigger_auto_recog)
        self._auto_timer.start(self.AUTO_RECOG_INTERVAL_MS)

    def _build_ui(self):
        # ... (giữ nguyên phần build UI chính từ code gốc, chỉ sửa text cho phù hợp học sinh)
        # Ví dụ:
        self.btn_checkin.setText("Điểm Danh Vào Lớp")
        self.btn_checkout.setText("Ra Về / Check Out")
        self.btn_register.setText("Đăng Ký Học Sinh Mới")
        # Thêm nút Export
        self.btn_export = QPushButton("Xuất Excel Hôm Nay")
        self.btn_export.clicked.connect(self.export_excel)
        # Thêm vào sidebar...

    def _start_emotion_capture(self, student_id: str, full_name: str, class_name: str, action: str):
        if self.latest_frame is None or not self.emotion_recognizer.is_available:
            return
        worker = EmotionWorker(self.emotion_recognizer, self.latest_frame.copy())
        worker.done.connect(lambda label, conf: self._on_emotion_ready(student_id, full_name, class_name, action, label, conf))
        worker.start()

    def _on_emotion_ready(self, student_id, full_name, class_name, action, label, confidence):
        display_label = label if confidence >= self.EMOTION_MIN_CONFIDENCE else "uncertain"
        self._latest_emotion_label = display_label
        self._latest_emotion_conf = confidence

        self.attendance_manager.record_attendance(
            student_id=student_id,
            full_name=full_name,
            class_name=class_name,
            action=action,
            emotion=display_label,
            confidence=confidence
        )
        self.statusBar().showMessage(f"{action.upper()} {full_name} | Cảm xúc: {display_label} ({confidence*100:.1f}%)")

    # Các hàm login, logout, _do_auto_action cần sửa để nhận thêm student_id, class_name
    # (Bạn cần mở rộng util.recognize() trả về dict info thay vì chỉ name)

    def export_excel(self):
        path = self.attendance_manager.export_to_excel()
        QMessageBox.information(self, "Xuất thành công", f"Đã xuất file Excel:\n{path}")

    def closeEvent(self, event):
        self._cam_timer.stop()
        self.cap.release()
        super().closeEvent(event)


# ── Dark Style (giữ nguyên từ code gốc) ─────────────────────────────────────
STYLE = """ ... """  # Copy toàn bộ STYLE từ code bạn đưa

# ── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = App()
    window.show()
    sys.exit(app.exec())