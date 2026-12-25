"""
Air Canvas v1.0 — Modern Light-Theme PyQt6 + OpenCV + MediaPipe Hand-Tracking App.

Gesture States (debounced over 3 frames, vector math MCP->PIP vs PIP->TIP < 45 deg):
  - DRAW   : Index finger extended only                    -> Draw with active tool
  - SELECT : Index + middle fingers extended               -> Hover / lift pen
  - CLICK  : Thumb + index pinch (< 35 px normalized)      -> Activate action (toggle / swatch)
  - ZOOM   : Index + middle + ring fingers extended        -> Adjust zoom (0.6x-2.5x)
  - PAUSE  : All 5 fingers extended (open palm)            -> Lift pen, pause drawing
  - IDLE   : Fist (all fingers down) or other posture      -> Pen lifted

Keyboard Shortcuts:
  - D          : Draw tool          - E        : Eraser tool
  - S          : Spray tool         - C        : Crayon tool
  - B          : Cycle color        - + / -    : Brush size (2-40 px)
  - Z / X      : Zoom in / out      - P        : Save PNG (aircanvas_<n>.png)
  - 3          : Export points.json & open 3D viewer (http://localhost:8000/viewer.html)
  - U / Ctrl+Z : Undo               - Y / Ctrl+Y: Redo
  - M          : Toggle Mouse Mode  - H        : Help dialog
  - Q / ESC    : Quit
"""

import collections
import functools
import json
import math
import os
import random
import sys
import threading
import time
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except Exception as exc:
    print("MediaPipe failed to load (Windows Smart App Control?). Run: pip install mediapipe==0.10.21")
    print(f"Details: {exc}")
    sys.exit(1)

try:
    from PyQt6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, QThread, pyqtSignal
    from PyQt6.QtGui import (
        QAction,
        QColor,
        QFont,
        QIcon,
        QImage,
        QKeySequence,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
        QShortcut,
    )
    from PyQt6.QtSvg import QSvgRenderer
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QColorDialog,
        QComboBox,
        QDialog,
        QFrame,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSizePolicy,
        QSlider,
        QSpacerItem,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )
except Exception as exc:
    print("PyQt6 failed to load. Run: pip install PyQt6")
    print(f"Details: {exc}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constants & Palette
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
HTTP_PORT = 8000
CAM_W, CAM_H = 640, 480
CANVAS_W, CANVAS_H = 960, 640
MAX_FPS = 30.0
MIN_FRAME_DT = 1.0 / MAX_FPS
MAX_UNDO = 30
MAX_LANDMARK_PERSIST_FRAMES = 8
INDEX_EXTEND_MAX_ANGLE_DEG = 35.0
SNAP_DROP_MAX_JUMP_PX = 120.0
SNAP_DROP_MAX_FRAMES = 3
PINCH_CLICK_PX = 35.0
PINCH_RELEASE_PX = 44.0
GESTURE_DEBOUNCE_FRAMES = 3
BRUSH_MIN, BRUSH_MAX = 2, 40

# Color swatches (hex + display name)
PRESET_COLORS = [
    ("#2563EB", "Blue"),
    ("#EF4444", "Red"),
    ("#16A34A", "Green"),
    ("#FACC15", "Yellow"),
    ("#111827", "Black"),
]

# Hand connections
try:
    HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)
except Exception:
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

_http_server = None


# ---------------------------------------------------------------------------
# Inline Crisp SVG Icons
# ---------------------------------------------------------------------------
def _svg_pixmap(svg_body, size=24, color="#111827", viewbox="0 0 24 24"):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" '
        f'width="{size}" height="{size}" fill="none" stroke="{color}" '
        f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f"{svg_body}</svg>"
    )
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    renderer.render(p)
    p.end()
    return pm


def _svg_icon(svg_body, size=24, color="#111827"):
    return QIcon(_svg_pixmap(svg_body, size=size, color=color))


SVG_APP_LOGO = (
    '<path d="M20.24 12.24a6 6 0 0 0-8.49-8.49L5 10.5V19h8.5z" fill="#2563EB" stroke="#2563EB"/>'
    '<path d="M16 8L2 22" stroke="#1D4ED8" stroke-width="2"/>'
    '<path d="M17.5 15H9" stroke="#FFFFFF" stroke-width="1.6"/>'
)
SVG_SELECT = '<path d="M5 3l14 9-6 1.5L10.5 20z" fill="currentColor" stroke="none"/>'.replace("currentColor", "{c}")
SVG_DRAW = '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z"/>'
SVG_SHAPE = '<rect x="4" y="4" width="16" height="16" rx="3"/>'
SVG_TEXT = '<path d="M5 6V4h14v2"/><path d="M12 4v16"/><path d="M9 20h6"/>'
SVG_ERASER = '<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/>'
SVG_CLEAR = '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M10 11v6"/><path d="M14 11v6"/>'
SVG_UNDO = '<path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>'
SVG_REDO = '<path d="M15 14l5-5-5-5"/><path d="M20 9H9.5a5.5 5.5 0 0 0 0 11H13"/>'
SVG_BRUSH = '<path d="m9.06 11.9 8.07-8.06a2.85 2.85 0 1 1 4.03 4.03l-8.06 8.08"/><path d="M7.07 14.94c-1.66 0-3 1.35-3 3.02 0 1.33-2.5 1.52-2 2.02 1.08 1.1 2.49 2.02 4 2.02 2.2 0 4-1.8 4-4.04a3.01 3.01 0 0 0-3-3.02z"/>'
SVG_MONITOR = '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8"/><path d="M12 17v4"/>'
SVG_HAND_HERO = (
    '<path d="M18 11V6a2 2 0 0 0-4 0v5"/>'
    '<path d="M14 10V4a2 2 0 0 0-4 0v6"/>'
    '<path d="M10 10.5V6a2 2 0 0 0-4 0v8"/>'
    '<path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>'
    '<path d="M2 5.5c1.8-1.4 3.8-2.2 5.8-2.4" stroke="#6B7280" stroke-width="1.4"/>'
    '<path d="M1.2 9c2.1-1.6 4.4-2.5 6.8-2.6" stroke="#6B7280" stroke-width="1.4"/>'
)


def hex_to_bgr(hex_color):
    c = QColor(hex_color)
    return (c.blue(), c.green(), c.red())


# ---------------------------------------------------------------------------
# Smoothing (One-Euro Filter + 5-Point Weighted History)
# ---------------------------------------------------------------------------
class OneEuro1D:
    def __init__(self, min_cutoff=1.2, beta=0.03, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, x, t):
        if self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        edx = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = edx
        cutoff = self.min_cutoff + self.beta * abs(edx)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None


class CursorSmoother:
    """One-Euro / double-EMA smoother with 5-point weighted history and snap-drop."""
    def __init__(self, history_len=5, alpha_normal=0.35, alpha_still=0.15, still_px=5.0,
                 snap_jump_px=SNAP_DROP_MAX_JUMP_PX, snap_max_frames=SNAP_DROP_MAX_FRAMES):
        self.fx = OneEuro1D(min_cutoff=1.2, beta=0.03, d_cutoff=1.0)
        self.fy = OneEuro1D(min_cutoff=1.2, beta=0.03, d_cutoff=1.0)
        self.history = collections.deque(maxlen=history_len)
        self.alpha_normal = alpha_normal
        self.alpha_still = alpha_still
        self.still_px = still_px
        self.snap_jump_px = snap_jump_px
        self.snap_max_frames = snap_max_frames
        self.snap_skip_count = 0
        self.initialized = False
        self.last_x = 0.0
        self.last_y = 0.0

    def update(self, raw_x, raw_y, t):
        rx, ry = float(raw_x), float(raw_y)

        # Snap-drop: ignore sudden >120 px glitch jumps for up to 3 consecutive frames
        if self.initialized:
            jump = math.hypot(rx - self.last_x, ry - self.last_y)
            if jump > self.snap_jump_px and self.snap_skip_count < self.snap_max_frames:
                self.snap_skip_count += 1
                return int(round(self.last_x)), int(round(self.last_y))
            self.snap_skip_count = 0

        self.history.append((rx, ry))
        weights = list(range(1, len(self.history) + 1))
        w_sum = sum(weights)
        wx = sum(p[0] * w for p, w in zip(self.history, weights)) / w_sum
        wy = sum(p[1] * w for p, w in zip(self.history, weights)) / w_sum

        ex = self.fx.filter(wx, t)
        ey = self.fy.filter(wy, t)

        if not self.initialized:
            self.last_x, self.last_y = ex, ey
            self.initialized = True
        else:
            move_dist = math.hypot(ex - self.last_x, ey - self.last_y)
            alpha_pos = self.alpha_still if move_dist < self.still_px else self.alpha_normal
            self.last_x += alpha_pos * (ex - self.last_x)
            self.last_y += alpha_pos * (ey - self.last_y)
        return int(round(self.last_x)), int(round(self.last_y))

    def reset(self):
        self.fx.reset()
        self.fy.reset()
        self.history.clear()
        self.snap_skip_count = 0
        self.initialized = False


# ---------------------------------------------------------------------------
# Multi-Finger Vector Gesture Detection
# ---------------------------------------------------------------------------
def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _segment_angle_deg(p1, p2, p3):
    """Angle (degrees) between directed vectors (p1->p2) and (p2->p3). Straight = 0."""
    v1x, v1y = p2[0] - p1[0], p2[1] - p1[1]
    v2x, v2y = p3[0] - p2[0], p3[1] - p2[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def is_index_extended(lm_px):
    """Confirm index finger is extended via angle(MCP->PIP, PIP->TIP) < 35 deg and tip.y < pip.y."""
    ang = _segment_angle_deg(lm_px[5], lm_px[6], lm_px[8])
    return ang < INDEX_EXTEND_MAX_ANGLE_DEG and lm_px[8][1] < lm_px[6][1]


def detect_fingers(lm_px):
    """Detect (thumb, index, middle, ring, pinky) using MCP->PIP vs PIP->TIP vector angles."""
    def finger_up(mcp_i, pip_i, tip_i):
        ang = _segment_angle_deg(lm_px[mcp_i], lm_px[pip_i], lm_px[tip_i])
        return ang < 45.0 and lm_px[tip_i][1] < lm_px[pip_i][1]

    thumb_ang = _segment_angle_deg(lm_px[2], lm_px[3], lm_px[4])
    thumb_away = _dist(lm_px[17], lm_px[4]) > _dist(lm_px[17], lm_px[2]) * 1.15
    thumb_up = thumb_ang < 45.0 and thumb_away
    return (
        thumb_up,
        is_index_extended(lm_px),
        finger_up(9, 10, 12),
        finger_up(13, 14, 16),
        finger_up(17, 18, 20),
    )


def classify_gesture(lm_px):
    """Return (raw_state, normalized_pinch_dist_px) from 21 pixel landmarks."""
    thumb_up, index_up, middle_up, ring_up, pinky_up = detect_fingers(lm_px)
    palm_scale = max(40.0, _dist(lm_px[5], lm_px[17]))
    pinch_dist = _dist(lm_px[4], lm_px[8]) * (80.0 / palm_scale)

    if thumb_up and index_up and middle_up and ring_up and pinky_up:
        return "PAUSE", pinch_dist
    if not (thumb_up or index_up or middle_up or ring_up or pinky_up):
        return "IDLE", pinch_dist
    if index_up and middle_up and ring_up and not pinky_up:
        return "ZOOM", pinch_dist
    if index_up and middle_up and not ring_up and not pinky_up:
        return "SELECT", pinch_dist
    if middle_up and not ring_up and not pinky_up and pinch_dist < PINCH_CLICK_PX:
        return "SELECT", pinch_dist
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "DRAW", pinch_dist
    return "IDLE", pinch_dist


class GestureDebouncer:
    def __init__(self, required_frames=GESTURE_DEBOUNCE_FRAMES):
        self.required_frames = required_frames
        self.current = "IDLE"
        self.candidate = "IDLE"
        self.count = 0

    def update(self, raw_state):
        if raw_state == self.current:
            self.candidate = raw_state
            self.count = 0
            return self.current
        if raw_state == self.candidate:
            self.count += 1
        else:
            self.candidate = raw_state
            self.count = 1
        if self.count >= self.required_frames:
            self.current = raw_state
            self.count = 0
        return self.current


# ---------------------------------------------------------------------------
# 3D Export Pipeline (viewer.html / points.json unchanged)
# ---------------------------------------------------------------------------
def start_http_server():
    global _http_server
    if _http_server is not None:
        return
    handler = functools.partial(SimpleHTTPRequestHandler, directory=BASE_DIR)
    _http_server = HTTPServer(("localhost", HTTP_PORT), handler)
    threading.Thread(target=_http_server.serve_forever, daemon=True).start()
    print(f"Serving 3D viewer at http://localhost:{HTTP_PORT}/")


def extract_contour_points(image_bgra):
    alpha = image_bgra[:, :, 3]
    _, thresh = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No visible drawing found.")
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.002 * cv2.arcLength(contour, True)
    contour = cv2.approxPolyDP(contour, epsilon, True)
    points = [(int(pt[0][0]), int(pt[0][1])) for pt in contour]
    print(f"Extracted {len(points)} final visible contour points.")
    return points


def export_points_to_json(points, filename=None):
    if points is None or len(points) < 3:
        print("Not enough points to convert to 3D.")
        return False
    if filename is None:
        filename = os.path.join(BASE_DIR, "points.json")
    data = [{"x": int(x), "y": int(y)} for x, y in points]
    with open(filename, "w") as f:
        json.dump(data, f)
    print(f"Saved {len(points)} points to {filename}")
    return True


def open_3d_viewer():
    start_http_server()
    webbrowser.open(f"http://localhost:{HTTP_PORT}/viewer.html")


# ---------------------------------------------------------------------------
# Background Camera + MediaPipe Worker Thread (Never Freezes UI!)
# ---------------------------------------------------------------------------
class HandCameraWorker(QThread):
    frame_ready = pyqtSignal(object, object, float)   # (bgr_cam_preview, lm_norm_or_None, fps)
    camera_status = pyqtSignal(bool, str)

    def __init__(self, model_path, parent=None):
        super().__init__(parent)
        self.model_path = model_path
        self._running = True
        self._paused = False
        self._last_ts_ms = 0

    def set_paused(self, paused: bool):
        self._paused = paused

    def stop(self):
        self._running = False
        self.wait(1500)

    def run(self):
        hands = None
        cap = None
        try:
            if not os.path.exists(self.model_path):
                self.camera_status.emit(False, "hand_landmarker.task missing")
                return
            try:
                base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.65,
                    min_hand_presence_confidence=0.65,
                    min_tracking_confidence=0.65,
                )
                hands = mp_vision.HandLandmarker.create_from_options(options)
            except Exception as exc:
                self.camera_status.emit(False, "MediaPipe blocked — pip install mediapipe==0.10.21")
                print(f"MediaPipe failed to load (Windows Smart App Control?). Run: pip install mediapipe==0.10.21\n{exc}")
                return

            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                self.camera_status.emit(False, "Camera Not Connected")
                return
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            self.camera_status.emit(True, "Camera Connected")

            prev_tick = cv2.getTickCount()
            tick_freq = cv2.getTickFrequency()
            fps = 0.0

            while self._running:
                t0 = time.perf_counter()
                if self._paused:
                    time.sleep(0.05)
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue

                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (CAM_W, CAM_H))

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                ts_ms = int(time.time() * 1000)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms

                lm_norm = None
                try:
                    res = hands.detect_for_video(mp_image, ts_ms)
                    if res.hand_landmarks:
                        lm_norm = [(lm.x, lm.y) for lm in res.hand_landmarks[0]]
                except Exception as exc:
                    print(f"[Tracking warning] {exc}")

                cur_tick = cv2.getTickCount()
                dt = (cur_tick - prev_tick) / tick_freq
                prev_tick = cur_tick
                if dt > 0:
                    inst = 1.0 / dt
                    fps = inst if fps == 0.0 else (0.85 * fps + 0.15 * inst)

                self.frame_ready.emit(frame, lm_norm, fps)

                elapsed = time.perf_counter() - t0
                rem = MIN_FRAME_DT - elapsed
                if rem > 0:
                    time.sleep(rem)
        finally:
            if cap is not None:
                cap.release()
            if hands is not None:
                hands.close()


# ---------------------------------------------------------------------------
# Color Swatch Circular Button
# ---------------------------------------------------------------------------
class ColorSwatch(QPushButton):
    def __init__(self, hex_color, name="", parent=None):
        super().__init__(parent)
        self.hex_color = hex_color
        self.selected = False
        self.setFixedSize(38, 38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(name or hex_color)
        self.setFlat(True)

    def set_selected(self, selected: bool):
        self.selected = selected
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        if self.selected:
            p.setPen(QPen(QColor("#2563EB"), 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), 17.0, 17.0)
        p.setPen(QPen(QColor("#E5E7EB"), 1.0))
        p.setBrush(QColor(self.hex_color))
        p.drawEllipse(QPointF(cx, cy), 13.0 if self.selected else 14.0, 13.0 if self.selected else 14.0)


# ---------------------------------------------------------------------------
# Left Tool Rail Button (Icon + Label Stacked)
# ---------------------------------------------------------------------------
class RailToolButton(QPushButton):
    def __init__(self, tool_id, label, svg_body, parent=None):
        super().__init__(parent)
        self.tool_id = tool_id
        self.label_text = label
        self.svg_body = svg_body
        self.setCheckable(True)
        self.setFixedSize(74, 62)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setObjectName("railBtn")

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        active = self.isChecked()
        hovered = self.underMouse()

        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        if active:
            p.setBrush(QColor("#DBEAFE"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect, 11, 11)
        elif hovered:
            p.setBrush(QColor("#F1F5F9"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect, 11, 11)

        fg = "#1E3A8A" if active else "#111827"
        body = self.svg_body.format(c=fg) if "{c}" in self.svg_body else self.svg_body
        pm = _svg_pixmap(body, size=24, color=fg)
        p.drawPixmap(int((self.width() - 24) / 2), 9, pm)

        font = QFont("Segoe UI", 9)
        font.setWeight(QFont.Weight.DemiBold if active else QFont.Weight.Medium)
        p.setFont(font)
        p.setPen(QColor(fg))
        p.drawText(QRectF(0, 36, self.width(), 22), Qt.AlignmentFlag.AlignCenter, self.label_text)


# ---------------------------------------------------------------------------
# Center Drawing Canvas Widget (Clean White/Dark Card + PiP Camera)
# ---------------------------------------------------------------------------
class CanvasWidget(QWidget):
    request_text_input = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        # Transparent BGRA drawing layer (allows crisp compositing & undo/redo)
        self.layer = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
        self.undo_stack = collections.deque(maxlen=MAX_UNDO)
        self.redo_stack = collections.deque(maxlen=MAX_UNDO)

        self.bg_mode = "White"   # "White" or "Dark"
        self.show_grid = False
        self.tool = "draw"       # select, draw, shape, text, eraser, spray, crayon
        self.shape_kind = "rect" # rect, circle, line
        self.color_hex = "#2563EB"
        self.brush_size = 5
        self.zoom = 1.0
        self.mouse_mode = True
        self.drawing_enabled = False
        self.has_drawn = False

        # Camera preview & hand skeleton
        self.cam_frame_bgr = None
        self.lm_norm = None
        self.hand_active = False
        self.cursor_canvas = None   # (cx, cy) in canvas coords
        self.thumb_canvas = None
        self.index_extended = False
        self.is_pinching = False
        self.gesture_state = "IDLE"

        # Stroke tracking
        self.prev_f = None
        self.prev_m = None
        self.shape_start = None
        self.shape_preview_end = None
        self.mouse_down = False
        self.hand_hero_pm = _svg_pixmap(SVG_HAND_HERO, size=92, color="#111827")
        self.hand_hero_pm_dark = _svg_pixmap(SVG_HAND_HERO, size=92, color="#E2E8F0")

    def push_undo(self):
        self.undo_stack.append(self.layer.copy())
        self.redo_stack.clear()

    def undo(self):
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.layer.copy())
        self.layer = self.undo_stack.pop()
        self.has_drawn = bool(np.any(self.layer[:, :, 3] > 0))
        self.update()
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.layer.copy())
        self.layer = self.redo_stack.pop()
        self.has_drawn = bool(np.any(self.layer[:, :, 3] > 0))
        self.update()
        return True

    def clear_canvas(self):
        self.push_undo()
        self.layer[:] = 0
        self.has_drawn = False
        self.update()

    def _canvas_rect_in_widget(self):
        pad = 2
        return QRectF(pad, pad, max(10, self.width() - 2 * pad), max(10, self.height() - 2 * pad))

    def _widget_to_canvas(self, wx, wy):
        r = self._canvas_rect_in_widget()
        nx = max(0.0, min(1.0, (wx - r.x()) / max(1.0, r.width())))
        ny = max(0.0, min(1.0, (wy - r.y()) / max(1.0, r.height())))
        # Map through current zoom centered view
        zw = CANVAS_W / self.zoom
        zh = CANVAS_H / self.zoom
        ox = (CANVAS_W - zw) / 2.0
        oy = (CANVAS_H - zh) / 2.0
        cx = int(round(max(0, min(CANVAS_W - 1, ox + nx * zw))))
        cy = int(round(max(0, min(CANVAS_H - 1, oy + ny * zh))))
        return cx, cy

    def _color_bgra(self, alpha=255):
        b, g, r = hex_to_bgr(self.color_hex)
        return (b, g, r, alpha)

    def apply_stroke(self, x, y, prev_pt, active_tool=None):
        t = active_tool or self.tool
        if t in ("select", "shape", "text"):
            return None
        if t == "eraser":
            if prev_pt is None:
                prev_pt = (x, y)
            cv2.line(self.layer, prev_pt, (x, y), (0, 0, 0, 0), max(12, self.brush_size * 4))
            self.update()
            return (x, y)

        col = self._color_bgra(255)
        self.has_drawn = True
        if t == "draw":
            if prev_pt is None:
                prev_pt = (x, y)
            dist = math.hypot(x - prev_pt[0], y - prev_pt[1])
            steps = max(1, int(dist / 2.5))
            rad = max(1, self.brush_size // 2 + 1)
            for i in range(steps + 1):
                xi = int(prev_pt[0] + (x - prev_pt[0]) * i / steps)
                yi = int(prev_pt[1] + (y - prev_pt[1]) * i / steps)
                cv2.circle(self.layer, (xi, yi), rad, col, -1, cv2.LINE_AA)
            self.update()
            return (x, y)
        elif t == "spray":
            r = max(4, self.brush_size * 2)
            for _ in range(30):
                ox = random.randint(-r, r)
                oy = random.randint(-r, r)
                if ox * ox + oy * oy <= r * r:
                    sx, sy = x + ox, y + oy
                    if 0 <= sx < CANVAS_W and 0 <= sy < CANVAS_H:
                        cv2.circle(self.layer, (sx, sy), 1, col, -1)
            self.update()
            return (x, y)
        elif t == "crayon":
            if prev_pt is None:
                prev_pt = (x, y)
            sw = max(1, self.brush_size // 2)
            for _ in range(5):
                jx1 = prev_pt[0] + random.randint(-3, 3)
                jy1 = prev_pt[1] + random.randint(-3, 3)
                jx2 = x + random.randint(-3, 3)
                jy2 = y + random.randint(-3, 3)
                cv2.line(self.layer, (jx1, jy1), (jx2, jy2), col, sw, cv2.LINE_AA)
            self.update()
            return (x, y)
        return None

    def draw_text_at(self, cx, cy, text):
        if not text.strip():
            return
        self.push_undo()
        self.has_drawn = True
        font_scale = max(0.7, self.brush_size / 8.0)
        thickness = max(2, int(round(font_scale * 2)))
        cv2.putText(self.layer, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, font_scale, self._color_bgra(255), thickness, cv2.LINE_AA)
        self.update()

    def render_export_bgr(self):
        bg_hex = "#FFFFFF" if self.bg_mode == "White" else "#0F172A"
        bgr = hex_to_bgr(bg_hex)
        out = np.full((CANVAS_H, CANVAS_W, 3), bgr, dtype=np.uint8)
        if self.show_grid:
            grid_col = (232, 235, 240) if self.bg_mode == "White" else (48, 36, 26)
            for gx in range(0, CANVAS_W, 40):
                cv2.line(out, (gx, 0), (gx, CANVAS_H), grid_col, 1)
            for gy in range(0, CANVAS_H, 40):
                cv2.line(out, (0, gy), (CANVAS_W, gy), grid_col, 1)
        alpha = (self.layer[:, :, 3:4].astype(np.float32)) / 255.0
        rgb = self.layer[:, :, :3].astype(np.float32)
        out = (rgb * alpha + out.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
        return out

    # Mouse events
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if not self.mouse_mode and self.hand_active:
            return
        cx, cy = self._widget_to_canvas(event.position().x(), event.position().y())
        if self.tool == "text":
            self.request_text_input.emit(cx, cy)
            return
        if self.tool == "shape":
            self.mouse_down = True
            self.shape_start = (cx, cy)
            self.shape_preview_end = (cx, cy)
            self.update()
            return
        if self.tool in ("draw", "eraser", "spray", "crayon"):
            self.push_undo()
            self.mouse_down = True
            self.prev_m = self.apply_stroke(cx, cy, None)

    def mouseMoveEvent(self, event):
        if not self.mouse_down:
            return
        cx, cy = self._widget_to_canvas(event.position().x(), event.position().y())
        if self.tool == "shape" and self.shape_start is not None:
            self.shape_preview_end = (cx, cy)
            self.update()
            return
        self.prev_m = self.apply_stroke(cx, cy, self.prev_m)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self.tool == "shape" and self.shape_start is not None and self.shape_preview_end is not None:
            self.push_undo()
            self.has_drawn = True
            col = self._color_bgra(255)
            th = max(2, self.brush_size // 2 + 1)
            x1, y1 = self.shape_start
            x2, y2 = self.shape_preview_end
            if self.shape_kind == "rect":
                cv2.rectangle(self.layer, (x1, y1), (x2, y2), col, th, cv2.LINE_AA)
            elif self.shape_kind == "circle":
                rad = int(math.hypot(x2 - x1, y2 - y1))
                cv2.circle(self.layer, (x1, y1), rad, col, th, cv2.LINE_AA)
            else:
                cv2.line(self.layer, (x1, y1), (x2, y2), col, th, cv2.LINE_AA)
            self.shape_start = None
            self.shape_preview_end = None
            self.update()
        self.mouse_down = False
        self.prev_m = None

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._canvas_rect_in_widget()
        dark = self.bg_mode == "Dark"
        bg = QColor("#0F172A") if dark else QColor("#FFFFFF")

        # Clip to rounded white/dark card
        clip = QPainterPath()
        clip.addRoundedRect(r, 12, 12)
        p.save()
        p.setClipPath(clip)
        p.fillRect(r, bg)

        # Optional subtle grid
        if self.show_grid:
            p.setPen(QPen(QColor("#1E293B") if dark else QColor("#E5E7EB"), 1))
            step = 36
            x = int(r.x()) + step
            while x < r.right():
                p.drawLine(x, int(r.top()), x, int(r.bottom()))
                x += step
            y = int(r.y()) + step
            while y < r.bottom():
                p.drawLine(int(r.left()), y, int(r.right()), y)
                y += step

        # Drawing layer (zoomed center crop)
        zw = max(1, int(CANVAS_W / self.zoom))
        zh = max(1, int(CANVAS_H / self.zoom))
        ox = max(0, (CANVAS_W - zw) // 2)
        oy = max(0, (CANVAS_H - zh) // 2)
        crop = np.ascontiguousarray(self.layer[oy:oy + zh, ox:ox + zw])
        rgba = cv2.cvtColor(crop, cv2.COLOR_BGRA2RGBA)
        qimg = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888)
        p.drawImage(r, qimg)

        # Placeholder when empty and not actively drawing with hand
        if not self.has_drawn and not self.hand_active and not self.mouse_down and self.shape_start is None:
            cx, cy = r.center().x(), r.center().y()
            pm = self.hand_hero_pm_dark if dark else self.hand_hero_pm
            p.drawPixmap(int(cx - pm.width() / 2), int(cy - 106), pm)
            title_font = QFont("Segoe UI", 22, QFont.Weight.Bold)
            p.setFont(title_font)
            p.setPen(QColor("#F8FAFC") if dark else QColor("#111827"))
            p.drawText(QRectF(r.x(), cy - 6, r.width(), 38), Qt.AlignmentFlag.AlignCenter, "Draw in the Air")
            sub_font = QFont("Segoe UI", 13)
            p.setFont(sub_font)
            p.setPen(QColor("#94A3B8") if dark else QColor("#6B7280"))
            p.drawText(QRectF(r.x(), cy + 32, r.width(), 28), Qt.AlignmentFlag.AlignCenter, "Move your hand to start drawing...")

        # Live shape drag preview
        if self.shape_start is not None and self.shape_preview_end is not None:
            def to_w(pt):
                nx = (pt[0] - ox) / max(1.0, zw)
                ny = (pt[1] - oy) / max(1.0, zh)
                return QPointF(r.x() + nx * r.width(), r.y() + ny * r.height())

            p.setPen(QPen(QColor(self.color_hex), max(2, self.brush_size // 2 + 1)))
            p.setBrush(Qt.BrushStyle.NoBrush)
            w1, w2 = to_w(self.shape_start), to_w(self.shape_preview_end)
            if self.shape_kind == "rect":
                p.drawRect(QRectF(w1, w2).normalized())
            elif self.shape_kind == "circle":
                p.drawEllipse(w1, math.hypot(w2.x() - w1.x(), w2.y() - w1.y()), math.hypot(w2.x() - w1.x(), w2.y() - w1.y()))
            else:
                p.drawLine(w1, w2)

        # Index-finger cursor ring (green when extended/drawing, gray when idle)
        if self.cursor_canvas is not None and self.drawing_enabled:
            nx = (self.cursor_canvas[0] - ox) / max(1.0, zw)
            ny = (self.cursor_canvas[1] - oy) / max(1.0, zh)
            cpos = QPointF(r.x() + nx * r.width(), r.y() + ny * r.height())
            ring_col = QColor("#22C55E") if self.index_extended else QColor("#9CA3AF")
            rad = self.brush_size + 6
            p.setPen(QPen(ring_col, 2.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(cpos, rad, rad)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(ring_col)
            p.drawEllipse(cpos, 3, 3)

        # Subtle PiP webcam preview in bottom-right corner when active
        if self.cam_frame_bgr is not None and self.drawing_enabled:
            pw, ph = 188, 141
            pr = QRectF(r.right() - pw - 14, r.bottom() - ph - 14, pw, ph)
            pip_clip = QPainterPath()
            pip_clip.addRoundedRect(pr, 10, 10)
            preview = self.cam_frame_bgr.copy()
            if self.lm_norm is not None:
                pts = [(int(lx * CAM_W), int(ly * CAM_H)) for lx, ly in self.lm_norm]
                line_col = (94, 197, 34) if self.index_extended else (175, 163, 156)
                cv2.line(preview, pts[5], pts[6], line_col, 2, cv2.LINE_AA)
                cv2.line(preview, pts[6], pts[8], line_col, 2, cv2.LINE_AA)
                cv2.circle(preview, pts[6], 4, line_col, -1, cv2.LINE_AA)
                cv2.circle(preview, pts[8], 5, line_col, -1, cv2.LINE_AA)
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            cam_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
            p.save()
            p.setClipPath(pip_clip)
            p.drawImage(pr, cam_img)
            p.restore()
            p.setPen(QPen(QColor("#CBD5E1"), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(pr, 10, 10)

        p.restore()
        # Subtle card border
        p.setPen(QPen(QColor("#334155") if dark else QColor("#E5E7EB"), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 12, 12)


# ---------------------------------------------------------------------------
# Main Window (Modern Light Desktop Widget Shell)
# ---------------------------------------------------------------------------
QSS = """
QMainWindow, QWidget#root {
    background-color: #F8FAFC;
    font-family: 'Segoe UI', Arial, sans-serif;
    color: #111827;
}
QFrame#headerBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #E5E7EB;
}
QFrame#leftRail {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
}
QFrame#card {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
}
QFrame#statusBar {
    background-color: #FFFFFF;
    border-top: 1px solid #E5E7EB;
}
QLabel#appTitle {
    font-size: 19px;
    font-weight: 700;
    color: #111827;
}
QLabel#cardTitle {
    font-size: 15px;
    font-weight: 700;
    color: #111827;
}
QLabel#fieldLabel {
    font-size: 13px;
    font-weight: 500;
    color: #374151;
}
QLabel#sizeBadge {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
    color: #111827;
}
QPushButton#headerChip {
    background-color: #F8FAFC;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 500;
    color: #374151;
}
QPushButton#headerChip:hover {
    background-color: #EFF6FF;
    border-color: #BFDBFE;
    color: #1D4ED8;
}
QPushButton#headerChip:checked {
    background-color: #DBEAFE;
    border-color: #93C5FD;
    color: #1E3A8A;
}
QPushButton#miniRailBtn {
    background-color: transparent;
    border: none;
    border-radius: 8px;
    padding: 5px 2px;
    font-size: 10px;
    font-weight: 500;
    color: #374151;
}
QPushButton#miniRailBtn:hover {
    background-color: #F1F5F9;
    color: #111827;
}
QPushButton#ctaBtn {
    background-color: #2563EB;
    border: none;
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 15px;
    font-weight: 600;
    color: #FFFFFF;
}
QPushButton#ctaBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#ctaBtn[active="true"] {
    background-color: #0F172A;
}
QPushButton#ctaBtn[active="true"]:hover {
    background-color: #1E293B;
}
QComboBox#bgCombo {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 5px 12px;
    min-width: 104px;
    font-size: 13px;
    color: #111827;
}
QComboBox#bgCombo QAbstractItemView {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    selection-background-color: #DBEAFE;
    selection-color: #1E3A8A;
}
QSlider::groove:horizontal {
    background: #E2E8F0;
    height: 6px;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 2.5px solid #2563EB;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
}
QCheckBox::indicator {
    width: 20px;
    height: 20px;
    border-radius: 5px;
    border: 1.5px solid #CBD5E1;
    background: #FFFFFF;
}
QCheckBox::indicator:checked {
    background: #2563EB;
    border-color: #2563EB;
}
QPushButton#customColorBtn {
    background: #F8FAFC;
    border: 1px dashed #CBD5E1;
    border-radius: 14px;
    color: #6B7280;
    font-size: 16px;
    font-weight: 600;
}
QPushButton#customColorBtn:hover {
    border-color: #2563EB;
    color: #2563EB;
}
"""


class AirCanvasWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Air Canvas")
        self.resize(1280, 740)
        self.setMinimumSize(1020, 620)
        self.setWindowIcon(QIcon(_svg_pixmap(SVG_APP_LOGO, 32)))

        self.save_count = 0
        self.cam_connected = False
        self.cam_status_text = "Connecting camera..."
        self.fps = 0.0
        self.color_idx = 0
        self.drawing_active = False
        self.last_lm_norm = None
        self.missing_frames = 0
        self.prev_zoom_dist = 0.0
        self.pinch_latched = False
        self.hand_stroke_started = False

        self.smoother = CursorSmoother(history_len=5, alpha_normal=0.35, alpha_still=0.15, still_px=5.0)
        self.debouncer = GestureDebouncer(required_frames=GESTURE_DEBOUNCE_FRAMES)

        self._build_ui()
        self._setup_shortcuts()
        self.setStyleSheet(QSS)
        self._update_status_bar()

        # Background camera + MediaPipe worker thread
        self.worker = HandCameraWorker(MODEL_PATH, self)
        self.worker.frame_ready.connect(self._on_camera_frame)
        self.worker.camera_status.connect(self._on_camera_status)
        self.worker.start()

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Top Header Bar ----
        header = QFrame()
        header.setObjectName("headerBar")
        header.setFixedHeight(56)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 0, 18, 0)
        hl.setSpacing(10)

        logo_lbl = QLabel()
        logo_lbl.setPixmap(_svg_pixmap(SVG_APP_LOGO, 28))
        hl.addWidget(logo_lbl)
        title_lbl = QLabel("Air Canvas")
        title_lbl.setObjectName("appTitle")
        hl.addWidget(title_lbl)
        hl.addStretch()

        self.btn_mouse_mode = QPushButton("Mouse Mode: ON")
        self.btn_mouse_mode.setObjectName("headerChip")
        self.btn_mouse_mode.setCheckable(True)
        self.btn_mouse_mode.setChecked(True)
        self.btn_mouse_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mouse_mode.clicked.connect(self._toggle_mouse_mode)
        hl.addWidget(self.btn_mouse_mode)

        btn_save = QPushButton("Save PNG")
        btn_save.setObjectName("headerChip")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._save_png)
        hl.addWidget(btn_save)

        btn_3d = QPushButton("3D View")
        btn_3d.setObjectName("headerChip")
        btn_3d.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_3d.clicked.connect(self._convert_to_3d)
        hl.addWidget(btn_3d)

        btn_help = QPushButton("Help (H)")
        btn_help.setObjectName("headerChip")
        btn_help.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_help.clicked.connect(self._show_help)
        hl.addWidget(btn_help)

        outer.addWidget(header)

        # ---- Main Workspace (Left Rail + Center Canvas + Right Panel) ----
        body = QWidget()
        bl = QHBoxLayout(body)
        bl.setContentsMargins(16, 16, 16, 14)
        bl.setSpacing(14)

        # Left Tool Rail (~92px)
        rail = QFrame()
        rail.setObjectName("leftRail")
        rail.setFixedWidth(92)
        rl = QVBoxLayout(rail)
        rl.setContentsMargins(8, 10, 8, 10)
        rl.setSpacing(4)

        self.rail_buttons = {}
        for tid, label, body_svg in [
            ("select", "Select", SVG_SELECT),
            ("draw", "Draw", SVG_DRAW),
            ("shape", "Shape", SVG_SHAPE),
            ("text", "Text", SVG_TEXT),
            ("eraser", "Eraser", SVG_ERASER),
        ]:
            btn = RailToolButton(tid, label, body_svg)
            btn.clicked.connect(lambda _checked, t=tid: self._select_tool(t))
            rl.addWidget(btn, alignment=Qt.AlignmentFlag.AlignHCenter)
            self.rail_buttons[tid] = btn

        btn_clear = RailToolButton("clear", "Clear", SVG_CLEAR)
        btn_clear.setCheckable(False)
        btn_clear.clicked.connect(self._clear_canvas)
        rl.addWidget(btn_clear, alignment=Qt.AlignmentFlag.AlignHCenter)

        rl.addStretch()

        # Undo / Redo side-by-side at bottom of left rail
        ur_row = QHBoxLayout()
        ur_row.setSpacing(2)
        btn_undo = QPushButton("Undo")
        btn_undo.setObjectName("miniRailBtn")
        btn_undo.setIcon(_svg_icon(SVG_UNDO, 18, "#374151"))
        btn_undo.setIconSize(QSize(18, 18))
        btn_undo.setToolTip("Undo (U / Ctrl+Z)")
        btn_undo.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_undo.clicked.connect(self._undo)

        btn_redo = QPushButton("Redo")
        btn_redo.setObjectName("miniRailBtn")
        btn_redo.setIcon(_svg_icon(SVG_REDO, 18, "#374151"))
        btn_redo.setIconSize(QSize(18, 18))
        btn_redo.setToolTip("Redo (Y / Ctrl+Y)")
        btn_redo.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_redo.clicked.connect(self._redo)

        # Stack icon above text via vertical mini buttons
        for b, svg, txt in ((btn_undo, SVG_UNDO, "Undo"), (btn_redo, SVG_REDO, "Redo")):
            b.setText("")
            b.setIcon(QIcon())
            b.setFixedSize(36, 46)
            vb = QVBoxLayout(b)
            vb.setContentsMargins(0, 4, 0, 2)
            vb.setSpacing(1)
            il = QLabel()
            il.setPixmap(_svg_pixmap(svg, 18, "#374151"))
            il.setAlignment(Qt.AlignmentFlag.AlignCenter)
            il.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            tl = QLabel(txt)
            tl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tl.setStyleSheet("font-size: 9px; color: #374151;")
            tl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            vb.addWidget(il)
            vb.addWidget(tl)
            ur_row.addWidget(b)
        rl.addLayout(ur_row)
        bl.addWidget(rail)

        # Center Drawing Canvas
        self.canvas = CanvasWidget()
        self.canvas.request_text_input.connect(self._prompt_text)
        bl.addWidget(self.canvas, stretch=1)

        # Right Settings Panel (~308px)
        right = QWidget()
        right.setFixedWidth(308)
        rpl = QVBoxLayout(right)
        rpl.setContentsMargins(0, 0, 0, 0)
        rpl.setSpacing(14)

        # Card 1: Brush Settings
        brush_card = QFrame()
        brush_card.setObjectName("card")
        bcl = QVBoxLayout(brush_card)
        bcl.setContentsMargins(18, 16, 18, 18)
        bcl.setSpacing(12)

        bh = QHBoxLayout()
        bh.setSpacing(8)
        bi = QLabel()
        bi.setPixmap(_svg_pixmap(SVG_BRUSH, 20, "#111827"))
        bh.addWidget(bi)
        bt = QLabel("Brush Settings")
        bt.setObjectName("cardTitle")
        bh.addWidget(bt)
        bh.addStretch()
        bcl.addLayout(bh)

        col_lbl = QLabel("Color")
        col_lbl.setObjectName("fieldLabel")
        bcl.addWidget(col_lbl)

        swatch_row = QHBoxLayout()
        swatch_row.setSpacing(6)
        self.swatches = []
        for idx, (hex_c, name) in enumerate(PRESET_COLORS):
            sw = ColorSwatch(hex_c, name)
            sw.set_selected(idx == 0)
            sw.clicked.connect(lambda _checked, i=idx, c=hex_c: self._set_color(c, i))
            swatch_row.addWidget(sw)
            self.swatches.append(sw)

        btn_custom = QPushButton("+")
        btn_custom.setObjectName("customColorBtn")
        btn_custom.setFixedSize(28, 28)
        btn_custom.setToolTip("Custom color")
        btn_custom.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_custom.clicked.connect(self._pick_custom_color)
        swatch_row.addWidget(btn_custom, alignment=Qt.AlignmentFlag.AlignVCenter)
        swatch_row.addStretch()
        bcl.addLayout(swatch_row)

        sz_lbl = QLabel("Size")
        sz_lbl.setObjectName("fieldLabel")
        bcl.addWidget(sz_lbl)

        sz_row = QHBoxLayout()
        sz_row.setSpacing(12)
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(BRUSH_MIN, BRUSH_MAX)
        self.size_slider.setValue(5)
        self.size_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.size_slider.valueChanged.connect(self._on_size_changed)
        sz_row.addWidget(self.size_slider, stretch=1)

        self.size_badge = QLabel("5 px")
        self.size_badge.setObjectName("sizeBadge")
        self.size_badge.setFixedWidth(60)
        self.size_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sz_row.addWidget(self.size_badge)
        bcl.addLayout(sz_row)
        rpl.addWidget(brush_card)

        # Card 2: Canvas Settings
        canvas_card = QFrame()
        canvas_card.setObjectName("card")
        ccl = QVBoxLayout(canvas_card)
        ccl.setContentsMargins(18, 16, 18, 18)
        ccl.setSpacing(14)

        ch = QHBoxLayout()
        ch.setSpacing(8)
        ci = QLabel()
        ci.setPixmap(_svg_pixmap(SVG_MONITOR, 20, "#111827"))
        ch.addWidget(ci)
        ct = QLabel("Canvas")
        ct.setObjectName("cardTitle")
        ch.addWidget(ct)
        ch.addStretch()
        ccl.addLayout(ch)

        bg_row = QHBoxLayout()
        bg_lbl = QLabel("Background")
        bg_lbl.setObjectName("fieldLabel")
        bg_row.addWidget(bg_lbl)
        bg_row.addStretch()
        self.bg_combo = QComboBox()
        self.bg_combo.setObjectName("bgCombo")
        self.bg_combo.addItems(["White", "Dark"])
        self.bg_combo.currentTextChanged.connect(self._on_bg_changed)
        bg_row.addWidget(self.bg_combo)
        ccl.addLayout(bg_row)

        grid_row = QHBoxLayout()
        grid_lbl = QLabel("Grid")
        grid_lbl.setObjectName("fieldLabel")
        grid_row.addWidget(grid_lbl)
        grid_row.addStretch()
        self.grid_check = QCheckBox()
        self.grid_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self.grid_check.toggled.connect(self._on_grid_toggled)
        grid_row.addWidget(self.grid_check)
        ccl.addLayout(grid_row)
        rpl.addWidget(canvas_card)

        # Primary CTA button
        self.cta_btn = QPushButton("▶  Start Drawing")
        self.cta_btn.setObjectName("ctaBtn")
        self.cta_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cta_btn.clicked.connect(self._toggle_drawing)
        rpl.addWidget(self.cta_btn)

        rpl.addStretch()
        bl.addWidget(right)
        outer.addWidget(body, stretch=1)

        # ---- Bottom Status Bar ----
        status = QFrame()
        status.setObjectName("statusBar")
        status.setFixedHeight(36)
        sl = QHBoxLayout(status)
        sl.setContentsMargins(18, 0, 18, 0)
        sl.setSpacing(8)

        self.cam_dot = QLabel("●")
        self.cam_dot.setStyleSheet("color: #EF4444; font-size: 13px;")
        sl.addWidget(self.cam_dot)
        self.cam_lbl = QLabel(self.cam_status_text)
        self.cam_lbl.setStyleSheet("color: #EF4444; font-size: 12px; font-weight: 500;")
        sl.addWidget(self.cam_lbl)

        self.meta_lbl = QLabel("")
        self.meta_lbl.setStyleSheet("color: #6B7280; font-size: 12px; margin-left: 14px;")
        sl.addWidget(self.meta_lbl)

        sl.addStretch()
        ver_lbl = QLabel("Air Canvas v1.0")
        ver_lbl.setStyleSheet("color: #6B7280; font-size: 12px;")
        sl.addWidget(ver_lbl)
        outer.addWidget(status)

        # Default tool highlight matches mockup ("Select")
        self._select_tool("select")

    def _setup_shortcuts(self):
        bindings = [
            ("D", lambda: self._select_tool("draw")),
            ("E", lambda: self._select_tool("eraser")),
            ("S", lambda: self._select_tool("spray")),
            ("C", lambda: self._select_tool("crayon")),
            ("B", self._cycle_color),
            ("+", lambda: self._adjust_size(2)),
            ("=", lambda: self._adjust_size(2)),
            ("-", lambda: self._adjust_size(-2)),
            ("Z", lambda: self._adjust_zoom(0.1)),
            ("X", lambda: self._adjust_zoom(-0.1)),
            ("P", self._save_png),
            ("3", self._convert_to_3d),
            ("H", self._show_help),
            ("M", self._toggle_mouse_mode),
            ("U", self._undo),
            ("Ctrl+Z", self._undo),
            ("Y", self._redo),
            ("Ctrl+Y", self._redo),
            ("Q", self.close),
            ("Escape", self.close),
        ]
        for key, fn in bindings:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(fn)

    # ---- Actions ----
    def _select_tool(self, tool_id):
        if tool_id == "shape" and self.canvas.tool == "shape":
            order = ["rect", "circle", "line"]
            self.canvas.shape_kind = order[(order.index(self.canvas.shape_kind) + 1) % len(order)]
        self.canvas.tool = tool_id
        for tid, btn in self.rail_buttons.items():
            btn.setChecked(tid == tool_id)
        self._update_status_bar()

    def _set_color(self, hex_color, idx=None):
        self.canvas.color_hex = hex_color
        if idx is not None:
            self.color_idx = idx
        for i, sw in enumerate(self.swatches):
            sw.set_selected(sw.hex_color.lower() == hex_color.lower())
        if self.canvas.tool == "eraser":
            self._select_tool("draw")
        self._update_status_bar()

    def _pick_custom_color(self):
        c = QColorDialog.getColor(QColor(self.canvas.color_hex), self, "Pick Brush Color")
        if c.isValid():
            self._set_color(c.name())

    def _cycle_color(self):
        self.color_idx = (self.color_idx + 1) % len(PRESET_COLORS)
        self._set_color(PRESET_COLORS[self.color_idx][0], self.color_idx)

    def _on_size_changed(self, value):
        self.canvas.brush_size = value
        self.size_badge.setText(f"{value} px")
        self._update_status_bar()

    def _adjust_size(self, delta):
        self.size_slider.setValue(max(BRUSH_MIN, min(BRUSH_MAX, self.size_slider.value() + delta)))

    def _adjust_zoom(self, delta):
        self.canvas.zoom = max(0.6, min(2.5, round(self.canvas.zoom + delta, 2)))
        self.canvas.update()
        self._update_status_bar()

    def _on_bg_changed(self, text):
        self.canvas.bg_mode = text
        self.canvas.update()

    def _on_grid_toggled(self, checked):
        self.canvas.show_grid = checked
        self.canvas.update()

    def _toggle_mouse_mode(self):
        self.canvas.mouse_mode = not self.canvas.mouse_mode
        self.btn_mouse_mode.setChecked(self.canvas.mouse_mode)
        self.btn_mouse_mode.setText(f"Mouse Mode: {'ON' if self.canvas.mouse_mode else 'OFF'}")
        self._update_status_bar()

    def _toggle_drawing(self):
        self.drawing_active = not self.drawing_active
        self.canvas.drawing_enabled = self.drawing_active
        if self.drawing_active:
            self.cta_btn.setText("⏸  Stop Drawing")
            self.cta_btn.setProperty("active", True)
            if self.canvas.tool == "select":
                self._select_tool("draw")
        else:
            self.cta_btn.setText("▶  Start Drawing")
            self.cta_btn.setProperty("active", False)
            self.canvas.prev_f = None
            self.hand_stroke_started = False
            self.canvas.cursor_canvas = None
            self.canvas.thumb_canvas = None
        self.cta_btn.style().unpolish(self.cta_btn)
        self.cta_btn.style().polish(self.cta_btn)
        self.canvas.update()
        self._update_status_bar()

    def _clear_canvas(self):
        self.canvas.clear_canvas()

    def _undo(self):
        self.canvas.undo()

    def _redo(self):
        self.canvas.redo()

    def _prompt_text(self, cx, cy):
        text, ok = QInputDialog.getText(self, "Add Text", "Enter text to place on canvas:")
        if ok and text:
            self.canvas.draw_text_at(cx, cy, text)

    def _save_png(self):
        filename = os.path.join(BASE_DIR, f"aircanvas_{self.save_count}.png")
        img = self.canvas.render_export_bgr()
        cv2.imwrite(filename, img)
        print(f"Saved: {filename}")
        self.save_count += 1
        box = QMessageBox(self)
        box.setWindowTitle("Image Saved")
        box.setText(f"Saved {os.path.basename(filename)}")
        btn_3d = box.addButton("Convert to 3D", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Keep Drawing", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() == btn_3d:
            self._convert_to_3d()

    def _convert_to_3d(self):
        pts = extract_contour_points(self.canvas.layer)
        if pts is not None and export_points_to_json(pts):
            open_3d_viewer()
        else:
            QMessageBox.information(self, "3D Viewer", "Draw a shape on the canvas first before converting to 3D.")

    def _show_help(self):
        msg = (
            "<b>Keyboard Shortcuts</b><br>"
            "D / E / S / C : Draw / Eraser / Spray / Crayon<br>"
            "B : Cycle color &nbsp;|&nbsp; + / - : Brush size<br>"
            "Z / X : Zoom in / out &nbsp;|&nbsp; M : Toggle Mouse Mode<br>"
            "U / Ctrl+Z : Undo &nbsp;|&nbsp; Y / Ctrl+Y : Redo<br>"
            "P : Save PNG &nbsp;|&nbsp; 3 : Convert to 3D viewer<br>"
            "H : Help &nbsp;|&nbsp; Q / Esc : Quit<br><br>"
            "<b>Finger Gestures</b> (click <i>Start Drawing</i>)<br>"
            "Index up only : Draw<br>"
            "Index + Middle up : Select / hover (pen lifted)<br>"
            "Thumb + Index pinch (&lt;35px norm) : Click / pause toggle<br>"
            "3 fingers up : Pinch to zoom<br>"
            "Open palm (5) : Pause &nbsp;|&nbsp; Fist : Idle"
        )
        QMessageBox.information(self, "Air Canvas — Controls & Gestures", msg)

    def _on_camera_status(self, connected: bool, message: str):
        self.cam_connected = connected
        self.cam_status_text = message
        col = "#16A34A" if connected else "#EF4444"
        self.cam_dot.setStyleSheet(f"color: {col}; font-size: 13px;")
        self.cam_lbl.setStyleSheet(f"color: {col}; font-size: 12px; font-weight: 500;")
        self.cam_lbl.setText(message)

    def _update_status_bar(self):
        mode = "Finger" if (self.drawing_active and self.canvas.hand_active) else "Mouse"
        tool_disp = self.canvas.tool.capitalize()
        if self.canvas.tool == "shape":
            tool_disp += f" ({self.canvas.shape_kind})"
        self.meta_lbl.setText(f"{tool_disp}  ·  Mode: {mode}  ·  Zoom: {self.canvas.zoom:.1f}x  ·  {int(self.fps)} FPS")

    # ---- Camera / Hand Tracking Slot ----
    def _on_camera_frame(self, frame_bgr, lm_norm, fps):
        # Skip heavy canvas updates when minimized
        if self.isMinimized():
            return
        self.fps = fps
        self.canvas.cam_frame_bgr = frame_bgr

        if lm_norm is not None:
            self.last_lm_norm = lm_norm
            self.missing_frames = 0
        else:
            self.missing_frames += 1
            if self.missing_frames > MAX_LANDMARK_PERSIST_FRAMES:
                self.last_lm_norm = None
                self.smoother.reset()
                self.debouncer.update("IDLE")

        self.canvas.lm_norm = self.last_lm_norm
        self.canvas.hand_active = self.last_lm_norm is not None

        if self.drawing_active and self.last_lm_norm is not None:
            lm_px = [(int(round(lx * CAM_W)), int(round(ly * CAM_H))) for lx, ly in self.last_lm_norm]
            idx_extended = is_index_extended(lm_px)
            self.canvas.index_extended = idx_extended

            raw_state, pinch_dist = classify_gesture(lm_px)
            state = self.debouncer.update(raw_state)
            self.canvas.gesture_state = state
            is_pinch = pinch_dist < PINCH_CLICK_PX
            self.canvas.is_pinching = is_pinch
            if pinch_dist > PINCH_RELEASE_PX:
                self.pinch_latched = False

            # Map landmark 8 (index tip) from camera space to zoomed canvas space BEFORE smoothing
            index_x = self.last_lm_norm[8][0] * CAM_W
            index_y = self.last_lm_norm[8][1] * CAM_H
            crop_w = CANVAS_W / self.canvas.zoom
            crop_h = CANVAS_H / self.canvas.zoom
            crop_x = (CANVAS_W - crop_w) / 2.0
            crop_y = (CANVAS_H - crop_h) / 2.0
            canvas_x = int(crop_x + (index_x / CAM_W) * crop_w)
            canvas_y = int(crop_y + (index_y / CAM_H) * crop_h)
            canvas_x = max(0, min(CANVAS_W - 1, canvas_x))
            canvas_y = max(0, min(CANVAS_H - 1, canvas_y))

            # Only update cursor position when index finger is actually extended
            if idx_extended:
                sx, sy = self.smoother.update(canvas_x, canvas_y, time.monotonic())
                self.canvas.cursor_canvas = (sx, sy)
            elif self.canvas.cursor_canvas is not None:
                sx, sy = self.canvas.cursor_canvas
            else:
                sx, sy = canvas_x, canvas_y

            if state == "ZOOM":
                self.canvas.prev_f = None
                self.hand_stroke_started = False
                if self.prev_zoom_dist > 0:
                    delta = pinch_dist - self.prev_zoom_dist
                    if abs(delta) > 3.5:
                        self.canvas.zoom = max(0.6, min(2.5, self.canvas.zoom + delta * 0.003))
                self.prev_zoom_dist = pinch_dist
            else:
                self.prev_zoom_dist = 0.0

            if idx_extended and state == "DRAW" and self.canvas.tool in ("draw", "eraser", "spray", "crayon"):
                if not self.hand_stroke_started:
                    self.canvas.push_undo()
                    self.hand_stroke_started = True
                self.canvas.prev_f = self.canvas.apply_stroke(sx, sy, self.canvas.prev_f)
            else:
                self.canvas.prev_f = None
                self.hand_stroke_started = False
                if state == "SELECT" and is_pinch and not self.pinch_latched:
                    self.pinch_latched = True
        else:
            self.canvas.index_extended = False
            self.canvas.cursor_canvas = None
            self.canvas.thumb_canvas = None
            self.canvas.prev_f = None
            self.hand_stroke_started = False
            self.prev_zoom_dist = 0.0

        self.canvas.update()
        self._update_status_bar()

    def changeEvent(self, event):
        if event.type() == event.Type.WindowStateChange and hasattr(self, "worker"):
            self.worker.set_paused(self.isMinimized())
        super().changeEvent(event)

    def closeEvent(self, event):
        if hasattr(self, "worker"):
            self.worker.stop()
        if _http_server is not None:
            _http_server.shutdown()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Air Canvas")
    win = AirCanvasWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
