"""
Air Canvas — Modern OpenCV + MediaPipe Hand-Tracking Drawing App.

Gesture States (debounced over 3 consecutive frames):
  - DRAW   : Index finger extended only               -> Draw with active tool / drag size slider
  - SELECT : Index + middle fingers extended          -> Hover toolbar & color swatches (pen lifted)
  - CLICK  : Thumb + index pinch (< 30 px) in SELECT  -> Activate hovered toolbar pill or color swatch
  - ZOOM   : Index + middle + ring fingers extended   -> Adjust zoom (0.6x-2.5x) via thumb-index distance
  - PAUSE  : All 5 fingers extended (open palm)       -> Lift pen, pause drawing
  - IDLE   : Any other posture                        -> Pen lifted

Keyboard Shortcuts:
  - R : Reset canvas, zoom, and active tool
  - 3 : Extract drawing contour to points.json and open 3D viewer (http://localhost:8000/viewer.html)
  - Q : Quit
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
    print(f"MediaPipe failed to load (Windows Smart App Control?). Run: pip install mediapipe==0.10.21")
    print(f"Details: {exc}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
HTTP_PORT = 8000
FRAME_W, FRAME_H = 640, 480

# Theme palette (BGR for OpenCV)
COL_BG_SLATE = (42, 23, 15)        # #0F172A
COL_GLASS = (39, 24, 17)           # #111827
COL_BORDER = (81, 55, 55)          # #374151
COL_ACCENT = (238, 211, 34)        # #22D3EE (cyan/teal)
COL_ACCENT_DARK = (110, 96, 18)
COL_PILL_IDLE = (59, 41, 30)       # #1E293B
COL_PILL_HOVER = (86, 62, 42)
COL_TEXT_WHITE = (252, 250, 248)   # #F8FAFC
COL_TEXT_MUTED = (184, 163, 148)   # #94A3B8
COL_TEXT_DARK = (24, 18, 12)
COL_SKELETON = (210, 195, 160)

# 8 modern drawing colors (BGR)
PALETTE_COLORS = [
    (238, 211, 34),   # Cyan    #22D3EE
    (153, 211, 52),   # Emerald #34D399
    (36, 191, 251),   # Amber   #FBBF24
    (133, 113, 251),  # Coral   #FB7185
    (250, 139, 167),  # Violet  #A78BFA
    (248, 189, 56),   # Sky     #38BDF8
    (53, 230, 163),   # Lime    #A3E635
    (249, 245, 241),  # White   #F1F5F9
]

# Toolbar layout: 520x70 floating widget centered below title bar
TOOLBAR_W, TOOLBAR_H = 520, 70
TOOLBAR_X = (FRAME_W - TOOLBAR_W) // 2  # 60
TOOLBAR_Y = 48
TOOL_LABELS = [
    ("draw", "DRAW"),
    ("eraser", "ERASE"),
    ("spray", "SPRAY"),
    ("crayon", "CRAYON"),
    ("color", "COLOR"),
    ("size", "SIZE"),
    ("save", "SAVE"),
]
PILL_W, PILL_H, PILL_RADIUS = 60, 50, 8
PILL_GAP = 12
PILL_PAD_X = 14
PILL_PAD_Y = (TOOLBAR_H - PILL_H) // 2  # 10

# Horizontal size slider popover (shown below toolbar when SIZE is active)
SLIDER_X1, SLIDER_Y1 = 160, 126
SLIDER_X2, SLIDER_Y2 = 480, 164
SLIDER_TRACK_X1, SLIDER_TRACK_X2 = SLIDER_X1 + 22, SLIDER_X2 - 74
SLIDER_TRACK_Y = (SLIDER_Y1 + SLIDER_Y2) // 2
BRUSH_MIN, BRUSH_MAX = 2, 40

# Bottom-left status HUD pill & bottom-right color swatch pill
HUD_RECT = (12, 438, 344, 468)
SWATCH_PANEL_RECT = (356, 438, 628, 468)
SWATCH_RADIUS = 8
SWATCH_SPACING = 31
SWATCH_START_X = SWATCH_PANEL_RECT[0] + 27
SWATCH_CY = (SWATCH_PANEL_RECT[1] + SWATCH_PANEL_RECT[3]) // 2

# Pinch click threshold (px) & debounce frame count
PINCH_CLICK_PX = 30.0
PINCH_RELEASE_PX = 38.0
GESTURE_DEBOUNCE_FRAMES = 3

# Hand connections (prefer mp.solutions.hands.HAND_CONNECTIONS, fallback static)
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
# Precomputed Visual Assets & Rounded Drawing Helpers
# ---------------------------------------------------------------------------
def build_vignette_mask(width=FRAME_W, height=FRAME_H, strength=0.38):
    """Subtle radial vignette alpha mask (0 at center, strength at corners)."""
    y, x = np.ogrid[:height, :width]
    cx, cy = width / 2.0, height / 2.0
    rx = (x - cx) / cx
    ry = (y - cy) / cy
    dist = np.sqrt(rx * rx + ry * ry)
    alpha = np.clip((dist - 0.55) / 0.85, 0.0, 1.0) ** 1.6 * strength
    return alpha[:, :, np.newaxis].astype(np.float32)


def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=-1, line_type=cv2.LINE_AA):
    """Draw a filled or stroked rounded rectangle."""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, line_type)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, line_type)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, line_type)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, line_type)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, line_type)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, line_type)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, line_type)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, line_type)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, line_type)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, line_type)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, line_type)


def blend_glass_panel(img, x1, y1, x2, y2, bg_color=COL_GLASS, alpha=0.80, radius=12, border_color=COL_BORDER):
    """Draw a dark translucent rounded glass panel with a subtle 1px border."""
    h, w = img.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = img[cy1:cy2, cx1:cx2]
    overlay = roi.copy()
    mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
    draw_rounded_rect(mask, (0, 0), (cx2 - cx1 - 1, cy2 - cy1 - 1), 255, radius=radius, thickness=-1)
    overlay[mask > 0] = bg_color
    blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]
    if border_color is not None:
        draw_rounded_rect(img, (x1, y1), (x2, y2), border_color, radius=radius, thickness=1)


def draw_spaced_text(img, text, center_x, y, font, scale, color, thickness=1, spacing=3):
    """Draw horizontally centered letter-spaced text."""
    widths = [cv2.getTextSize(ch, font, scale, thickness)[0][0] for ch in text]
    total_w = sum(widths) + spacing * max(0, len(text) - 1)
    cur_x = int(center_x - total_w / 2)
    for ch, cw in zip(text, widths):
        cv2.putText(img, ch, (cur_x, y), font, scale, color, thickness, cv2.LINE_AA)
        cur_x += cw + spacing


def draw_tool_icon(img, tool_id, cx, cy, color):
    """Draw a minimal crisp geometric icon inside a toolbar pill."""
    if tool_id == "draw":
        pts = np.array([[cx - 6, cy + 5], [cx - 4, cy + 1], [cx + 4, cy - 7], [cx + 7, cy - 4], [cx - 1, cy + 4]], np.int32)
        cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)
    elif tool_id == "eraser":
        pts = np.array([[cx - 7, cy + 2], [cx - 1, cy - 5], [cx + 7, cy + 1], [cx + 1, cy + 6]], np.int32)
        cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)
        cv2.line(img, (cx - 4, cy + 6), (cx + 7, cy + 6), color, 1, cv2.LINE_AA)
    elif tool_id == "spray":
        for dx, dy in [(-5, -3), (-1, -5), (3, -3), (5, 0), (-3, 1), (1, 0), (4, 4), (-2, 5), (1, 4)]:
            cv2.circle(img, (cx + dx, cy + dy), 1, color, -1, cv2.LINE_AA)
    elif tool_id == "crayon":
        cv2.line(img, (cx - 6, cy + 4), (cx + 5, cy - 5), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx - 5, cy + 6), (cx + 6, cy - 3), color, 1, cv2.LINE_AA)
    elif tool_id == "color":
        cv2.circle(img, (cx, cy), 6, color, 1, cv2.LINE_AA)
        cv2.circle(img, (cx - 2, cy - 1), 2, color, -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 3, cy - 1), 1, color, -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 1, cy + 3), 1, color, -1, cv2.LINE_AA)
    elif tool_id == "size":
        cv2.circle(img, (cx - 5, cy + 1), 2, color, -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 3, cy), 5, color, 1, cv2.LINE_AA)
    elif tool_id == "save":
        cv2.rectangle(img, (cx - 6, cy - 6), (cx + 6, cy + 6), color, 1, cv2.LINE_AA)
        cv2.rectangle(img, (cx - 3, cy - 6), (cx + 3, cy - 2), color, 1, cv2.LINE_AA)
        cv2.rectangle(img, (cx - 3, cy + 1), (cx + 3, cy + 6), color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# UI Layout Hitboxes & Renderers
# ---------------------------------------------------------------------------
def get_pill_rects():
    """Return list of (tool_id, label, (x1, y1, x2, y2)) for toolbar pills."""
    rects = []
    for i, (tid, label) in enumerate(TOOL_LABELS):
        px1 = TOOLBAR_X + PILL_PAD_X + i * (PILL_W + PILL_GAP)
        py1 = TOOLBAR_Y + PILL_PAD_Y
        rects.append((tid, label, (px1, py1, px1 + PILL_W, py1 + PILL_H)))
    return rects


def get_swatch_centers():
    """Return list of (index, color_bgr, (cx, cy)) for color swatches."""
    return [
        (i, col, (SWATCH_START_X + i * SWATCH_SPACING, SWATCH_CY))
        for i, col in enumerate(PALETTE_COLORS)
    ]


PILL_RECTS = get_pill_rects()
SWATCH_CENTERS = get_swatch_centers()


def hit_test_pills(x, y):
    for tid, _, (x1, y1, x2, y2) in PILL_RECTS:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return tid
    return None


def hit_test_swatches(x, y, pad=6):
    r_hit = SWATCH_RADIUS + pad
    for idx, col, (cx, cy) in SWATCH_CENTERS:
        if (x - cx) ** 2 + (y - cy) ** 2 <= r_hit * r_hit:
            return idx, col
    return None


def draw_title_bar(img):
    """Top-center sleek title bar."""
    blend_glass_panel(img, 175, 8, 465, 42, bg_color=COL_GLASS, alpha=0.72, radius=10)
    draw_spaced_text(img, "AIR CANVAS", FRAME_W // 2, 23, cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_TEXT_WHITE, 1, spacing=3)
    subtitle = "OpenCV + MediaPipe  |  Hand Tracking"
    sw = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)[0][0]
    cv2.putText(img, subtitle, ((FRAME_W - sw) // 2, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.30, COL_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_toolbar(img, active_tool, hover_tool, show_size_slider):
    """Compact 520x70 rounded dark-glass floating toolbar."""
    blend_glass_panel(
        img,
        TOOLBAR_X,
        TOOLBAR_Y,
        TOOLBAR_X + TOOLBAR_W,
        TOOLBAR_Y + TOOLBAR_H,
        bg_color=COL_GLASS,
        alpha=0.82,
        radius=12,
        border_color=COL_BORDER,
    )
    for tid, label, (x1, y1, x2, y2) in PILL_RECTS:
        is_active = (tid == active_tool) or (tid == "size" and show_size_slider)
        is_hover = (tid == hover_tool)

        if is_active:
            draw_rounded_rect(img, (x1, y1), (x2, y2), COL_ACCENT, radius=PILL_RADIUS, thickness=-1)
            fg_icon = COL_TEXT_DARK
            fg_text = COL_TEXT_DARK
        elif is_hover:
            draw_rounded_rect(img, (x1, y1), (x2, y2), COL_PILL_HOVER, radius=PILL_RADIUS, thickness=-1)
            draw_rounded_rect(img, (x1, y1), (x2, y2), COL_ACCENT, radius=PILL_RADIUS, thickness=1)
            fg_icon = COL_TEXT_WHITE
            fg_text = COL_TEXT_WHITE
        else:
            draw_rounded_rect(img, (x1, y1), (x2, y2), COL_PILL_IDLE, radius=PILL_RADIUS, thickness=-1)
            draw_rounded_rect(img, (x1, y1), (x2, y2), COL_BORDER, radius=PILL_RADIUS, thickness=1)
            fg_icon = COL_TEXT_MUTED
            fg_text = COL_TEXT_MUTED

        cx = (x1 + x2) // 2
        draw_tool_icon(img, tid, cx, y1 + 19, fg_icon)
        ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)[0]
        cv2.putText(img, label, (cx - ts[0] // 2, y2 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.34, fg_text, 1, cv2.LINE_AA)


def draw_size_slider(img, brush_thickness):
    """Horizontal floating brush-size slider (2-40 px)."""
    blend_glass_panel(img, SLIDER_X1, SLIDER_Y1, SLIDER_X2, SLIDER_Y2, bg_color=COL_GLASS, alpha=0.86, radius=10)
    # Track background
    cv2.line(img, (SLIDER_TRACK_X1, SLIDER_TRACK_Y), (SLIDER_TRACK_X2, SLIDER_TRACK_Y), COL_BORDER, 4, cv2.LINE_AA)
    t = (brush_thickness - BRUSH_MIN) / float(BRUSH_MAX - BRUSH_MIN)
    knob_x = int(SLIDER_TRACK_X1 + t * (SLIDER_TRACK_X2 - SLIDER_TRACK_X1))
    # Filled track & knob
    cv2.line(img, (SLIDER_TRACK_X1, SLIDER_TRACK_Y), (knob_x, SLIDER_TRACK_Y), COL_ACCENT, 4, cv2.LINE_AA)
    cv2.circle(img, (knob_x, SLIDER_TRACK_Y), 10, COL_ACCENT, -1, cv2.LINE_AA)
    cv2.circle(img, (knob_x, SLIDER_TRACK_Y), 10, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    label = f"{brush_thickness}px"
    cv2.putText(img, label, (SLIDER_TRACK_X2 + 14, SLIDER_TRACK_Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT_WHITE, 1, cv2.LINE_AA)


def draw_color_swatches(img, selected_color, hover_idx):
    """Floating bottom-right color swatch row with 8 selectable circles."""
    x1, y1, x2, y2 = SWATCH_PANEL_RECT
    blend_glass_panel(img, x1, y1, x2, y2, bg_color=COL_GLASS, alpha=0.82, radius=10)
    for idx, col, (cx, cy) in SWATCH_CENTERS:
        cv2.circle(img, (cx, cy), SWATCH_RADIUS, col, -1, cv2.LINE_AA)
        if col == selected_color:
            cv2.circle(img, (cx, cy), SWATCH_RADIUS + 3, COL_TEXT_WHITE, 2, cv2.LINE_AA)
        elif idx == hover_idx:
            cv2.circle(img, (cx, cy), SWATCH_RADIUS + 3, COL_ACCENT, 1, cv2.LINE_AA)


def draw_status_hud(img, active_tool, gesture_state, brush_thickness, draw_color, zoom, fps):
    """Compact bottom-left status HUD pill."""
    x1, y1, x2, y2 = HUD_RECT
    blend_glass_panel(img, x1, y1, x2, y2, bg_color=COL_GLASS, alpha=0.82, radius=10)
    ty = y2 - 10
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.36
    cv2.putText(img, f"{active_tool.upper()}", (x1 + 12, ty), font, scale, COL_ACCENT, 1, cv2.LINE_AA)
    cv2.putText(img, f"{gesture_state}", (x1 + 68, ty), font, scale, COL_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, f"SZ:{brush_thickness}", (x1 + 128, ty), font, scale, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 185, (y1 + y2) // 2), 6, draw_color, -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 185, (y1 + y2) // 2), 6, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{zoom:.1f}x", (x1 + 204, ty), font, scale, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{int(fps):2d} FPS", (x1 + 252, ty), font, scale, COL_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_hand_skeleton(img, lm_px, alpha=0.35):
    """Draw translucent hand skeleton (21 landmarks + HAND_CONNECTIONS)."""
    overlay = img.copy()
    for a, b in HAND_CONNECTIONS:
        if a < len(lm_px) and b < len(lm_px):
            cv2.line(overlay, lm_px[a], lm_px[b], COL_SKELETON, 1, cv2.LINE_AA)
    for idx, pt in enumerate(lm_px):
        r = 3 if idx in (4, 8, 12, 16, 20) else 2
        col = COL_ACCENT if idx == 8 else COL_TEXT_WHITE
        cv2.circle(overlay, pt, r, col, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


# ---------------------------------------------------------------------------
# Smoothing (One-Euro Filter + 5-Point Weighted History)
# ---------------------------------------------------------------------------
class OneEuro1D:
    def __init__(self, min_cutoff=1.2, beta=0.025, d_cutoff=1.0):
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
        edx = self._alpha(self.d_cutoff, dt) * dx + (1.0 - self._alpha(self.d_cutoff, dt)) * self.dx_prev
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
    """One-Euro filter blended with a 5-point weighted moving average."""
    def __init__(self, history_len=5, ema_alpha=0.25):
        self.fx = OneEuro1D(min_cutoff=1.2, beta=0.03, d_cutoff=1.0)
        self.fy = OneEuro1D(min_cutoff=1.2, beta=0.03, d_cutoff=1.0)
        self.history = collections.deque(maxlen=history_len)
        self.ema_alpha = ema_alpha
        self.initialized = False
        self.last_x = 0.0
        self.last_y = 0.0

    def update(self, raw_x, raw_y, t):
        ex = self.fx.filter(float(raw_x), t)
        ey = self.fy.filter(float(raw_y), t)
        self.history.append((ex, ey))
        # Weighted average across recent samples (newer points weigh more)
        weights = list(range(1, len(self.history) + 1))
        w_sum = sum(weights)
        wx = sum(p[0] * w for p, w in zip(self.history, weights)) / w_sum
        wy = sum(p[1] * w for p, w in zip(self.history, weights)) / w_sum
        if not self.initialized:
            self.last_x, self.last_y = wx, wy
            self.initialized = True
        else:
            # Blend One-Euro output with weighted history for jitter-free curves
            tx = 0.55 * ex + 0.45 * wx
            ty = 0.55 * ey + 0.45 * wy
            # Snap faster on big intentional moves, smooth gently on small ones
            dist = math.hypot(tx - self.last_x, ty - self.last_y)
            alpha = min(0.85, self.ema_alpha + dist * 0.015)
            self.last_x = self.last_x + alpha * (tx - self.last_x)
            self.last_y = self.last_y + alpha * (ty - self.last_y)
        return int(round(self.last_x)), int(round(self.last_y))

    def reset(self):
        self.fx.reset()
        self.fy.reset()
        self.history.clear()
        self.initialized = False


# ---------------------------------------------------------------------------
# Rotation-Invariant Vector-Angle Gesture Detection
# ---------------------------------------------------------------------------
def _vec_angle_deg(a, b, c):
    """Return angle ABC (in degrees, 0-180) using wrist-relative coordinates."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def detect_fingers(lm_px):
    """
    Detect [thumb, index, middle, ring, pinky] extension state using
    wrist-relative vector angles (MCP-PIP-TIP) rather than raw Y comparisons.
    """
    wx, wy = lm_px[0]
    rel = [(p[0] - wx, p[1] - wy) for p in lm_px]
    origin = (0, 0)

    def finger_up(mcp_i, pip_i, dip_i, tip_i):
        pip_angle = _vec_angle_deg(rel[mcp_i], rel[pip_i], rel[tip_i])
        dip_angle = _vec_angle_deg(rel[pip_i], rel[dip_i], rel[tip_i])
        tip_far = _dist(origin, rel[tip_i]) > _dist(origin, rel[pip_i]) * 1.08
        return pip_angle > 145.0 and dip_angle > 140.0 and tip_far

    # Thumb: extended if IP/MCP joints straight and tip is further from pinky MCP
    thumb_angle = _vec_angle_deg(rel[2], rel[3], rel[4])
    thumb_far = _dist(rel[17], rel[4]) > _dist(rel[17], rel[2]) * 1.15
    thumb_up = thumb_angle > 145.0 and thumb_far

    index_up = finger_up(5, 6, 7, 8)
    middle_up = finger_up(9, 10, 11, 12)
    ring_up = finger_up(13, 14, 15, 16)
    pinky_up = finger_up(17, 18, 19, 20)
    return thumb_up, index_up, middle_up, ring_up, pinky_up


def classify_gesture(lm_px):
    """Classify raw gesture state and pinch distance from 21 pixel landmarks."""
    thumb_up, index_up, middle_up, ring_up, pinky_up = detect_fingers(lm_px)
    pinch_dist = _dist(lm_px[4], lm_px[8])

    # Open palm: all 5 fingers extended -> PAUSE
    if thumb_up and index_up and middle_up and ring_up and pinky_up:
        return "PAUSE", pinch_dist
    # Index + middle + ring up -> ZOOM
    if index_up and middle_up and ring_up and not pinky_up:
        return "ZOOM", pinch_dist
    # Index + middle up -> SELECT (hover; pinch triggers CLICK)
    if index_up and middle_up and not ring_up and not pinky_up:
        return "SELECT", pinch_dist
    # Allow pinching cleanly while middle is up even if index bends slightly
    if middle_up and not ring_up and not pinky_up and pinch_dist < PINCH_CLICK_PX:
        return "SELECT", pinch_dist
    # Index up only -> DRAW
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "DRAW", pinch_dist
    return "IDLE", pinch_dist


class GestureDebouncer:
    """Requires N consecutive frames of a candidate state before switching."""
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
# Zoom, Save Card & 3D Export Pipeline (unchanged viewer.html / points.json)
# ---------------------------------------------------------------------------
def get_zoom_view(layer, zoom_value):
    h, w = layer.shape[:2]
    new_w = max(1, int(w / zoom_value))
    new_h = max(1, int(h / zoom_value))
    cx, cy = w // 2, h // 2
    x_start = max(0, cx - new_w // 2)
    y_start = max(0, cy - new_h // 2)
    x_end = min(w, x_start + new_w)
    y_end = min(h, y_start + new_h)
    cropped = layer[y_start:y_end, x_start:x_end]
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return zoomed, x_start, y_start, new_w, new_h


def start_http_server():
    global _http_server
    if _http_server is not None:
        return
    handler = functools.partial(SimpleHTTPRequestHandler, directory=BASE_DIR)
    _http_server = HTTPServer(("localhost", HTTP_PORT), handler)
    threading.Thread(target=_http_server.serve_forever, daemon=True).start()
    print(f"Serving 3D viewer at http://localhost:{HTTP_PORT}/")


def extract_contour_points(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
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


def show_save_popup(filename, preview_img):
    """Modern dark rounded card modal with [Convert to 3D] and [Quit] pills."""
    popup = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, np.uint8)
    vignette = build_vignette_mask(FRAME_W, FRAME_H, strength=0.45)
    bg_arr = np.full_like(popup, COL_BG_SLATE, dtype=np.float32)
    popup = (popup.astype(np.float32) * (1.0 - vignette) + bg_arr * vignette).astype(np.uint8)

    card = (110, 72, 530, 408)
    btn_3d = (145, 336, 325, 380)
    btn_quit = (345, 336, 495, 380)
    clicked = {"action": None}

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if btn_3d[0] <= mx <= btn_3d[2] and btn_3d[1] <= my <= btn_3d[3]:
                clicked["action"] = "convert_3d"
            elif btn_quit[0] <= mx <= btn_quit[2] and btn_quit[1] <= my <= btn_quit[3]:
                clicked["action"] = "quit"

    win_name = "Saved"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    thumb = cv2.resize(preview_img, (240, 150), interpolation=cv2.INTER_AREA)

    while True:
        frame = popup.copy()
        blend_glass_panel(frame, *card, bg_color=COL_GLASS, alpha=0.95, radius=16, border_color=COL_BORDER)

        # Header accent bar
        cv2.line(frame, (card[0] + 30, card[1] + 2), (card[2] - 30, card[1] + 2), COL_ACCENT, 2, cv2.LINE_AA)
        draw_spaced_text(frame, "IMAGE SAVED", FRAME_W // 2, 114, cv2.FONT_HERSHEY_SIMPLEX, 0.72, COL_ACCENT, 2, spacing=3)

        short_name = os.path.basename(filename)
        nw = cv2.getTextSize(short_name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        cv2.putText(frame, short_name, ((FRAME_W - nw) // 2, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_TEXT_MUTED, 1, cv2.LINE_AA)

        # Thumbnail preview
        tx1, ty1 = (FRAME_W - 240) // 2, 158
        frame[ty1:ty1 + 150, tx1:tx1 + 240] = thumb
        draw_rounded_rect(frame, (tx1, ty1), (tx1 + 240, ty1 + 150), COL_BORDER, radius=6, thickness=1)

        # Pill buttons: [Convert to 3D] [Quit]
        draw_rounded_rect(frame, (btn_3d[0], btn_3d[1]), (btn_3d[2], btn_3d[3]), COL_ACCENT, radius=10, thickness=-1)
        l3 = "Convert to 3D (3)"
        s3 = cv2.getTextSize(l3, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0]
        cv2.putText(frame, l3, ((btn_3d[0] + btn_3d[2] - s3[0]) // 2, (btn_3d[1] + btn_3d[3] + s3[1]) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_TEXT_DARK, 1, cv2.LINE_AA)

        draw_rounded_rect(frame, (btn_quit[0], btn_quit[1]), (btn_quit[2], btn_quit[3]), COL_PILL_IDLE, radius=10, thickness=-1)
        draw_rounded_rect(frame, (btn_quit[0], btn_quit[1]), (btn_quit[2], btn_quit[3]), COL_BORDER, radius=10, thickness=1)
        lq = "Quit (Q)"
        sq = cv2.getTextSize(lq, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0]
        cv2.putText(frame, lq, ((btn_quit[0] + btn_quit[2] - sq[0]) // 2, (btn_quit[1] + btn_quit[3] + sq[1]) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_TEXT_WHITE, 1, cv2.LINE_AA)

        hint = "Press Esc or C to keep drawing"
        hw = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)[0][0]
        cv2.putText(frame, hint, ((FRAME_W - hw) // 2, 397), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_TEXT_MUTED, 1, cv2.LINE_AA)

        cv2.imshow(win_name, frame)
        key = cv2.waitKey(16) & 0xFF
        if clicked["action"] == "convert_3d" or key == ord("3"):
            cv2.destroyWindow(win_name)
            return "convert_3d"
        if clicked["action"] == "quit" or key == ord("q"):
            cv2.destroyWindow(win_name)
            return "quit"
        if key in (27, ord("c")):
            cv2.destroyWindow(win_name)
            return "continue"


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: hand_landmarker.task not found at {MODEL_PATH}")
        sys.exit(1)

    try:
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        hands = mp_vision.HandLandmarker.create_from_options(options)
    except Exception as exc:
        print("MediaPipe failed to load (Windows Smart App Control?). Run: pip install mediapipe==0.10.21")
        print(f"Details: {exc}")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (VideoCapture(0)). Check camera permissions or close other apps using it.")
        hands.close()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    drawing_layer = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    vignette_mask = build_vignette_mask(FRAME_W, FRAME_H, strength=0.36)
    vignette_bg = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, dtype=np.float32)

    smoother = CursorSmoother(history_len=5, ema_alpha=0.25)
    debouncer = GestureDebouncer(required_frames=GESTURE_DEBOUNCE_FRAMES)

    tool = "draw"
    draw_color = PALETTE_COLORS[0]  # Cyan accent default
    brush_thickness = 8
    eraser_thickness = 34
    xp, yp = 0, 0
    save_count = 0
    zoom = 1.0
    zoom_min, zoom_max = 0.6, 2.5
    prev_zoom_dist = 0.0
    show_size_slider = False
    pinch_latched = False
    last_ts_ms = 0
    failed_reads = 0

    prev_tick = cv2.getTickCount()
    tick_freq = cv2.getTickFrequency()
    fps = 0.0
    running = True

    def composite_drawing(base, layer):
        """Overlay non-zero drawing pixels cleanly without tinting the camera feed."""
        mask = np.any(layer > 0, axis=2)
        base[mask] = layer[mask]

    def trigger_save():
        nonlocal save_count, running, tool, show_size_slider
        filename = os.path.join(BASE_DIR, f"aircanvas_{save_count}.png")
        save_img = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, np.uint8)
        composite_drawing(save_img, drawing_layer)
        cv2.imwrite(filename, save_img)
        print(f"Saved: {filename}")
        save_count += 1
        result = show_save_popup(filename, save_img)
        if result == "convert_3d":
            contour_points = extract_contour_points(drawing_layer)
            if contour_points is not None and export_points_to_json(contour_points):
                open_3d_viewer()
        elif result == "quit":
            running = False
        if tool == "save":
            tool = "draw"
        show_size_slider = False

    try:
        while running:
            try:
                success, frame = cap.read()
                if not success:
                    failed_reads += 1
                    if failed_reads >= 15:
                        print("Error: Lost webcam stream. Exiting.")
                        break
                    continue
                failed_reads = 0

                # FPS via cv2.getTickCount
                cur_tick = cv2.getTickCount()
                dt = (cur_tick - prev_tick) / tick_freq
                prev_tick = cur_tick
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

                # Consistent mirror flip, 640x480, BGR -> RGB
                img = cv2.flip(frame, 1)
                img = cv2.resize(img, (FRAME_W, FRAME_H))
                img_display = img.copy()

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

                ts_ms = int(time.time() * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                detection_result = hands.detect_for_video(mp_image, ts_ms)

                lm_px = []
                if detection_result.hand_landmarks:
                    hand_landmarks = detection_result.hand_landmarks[0]
                    for lm in hand_landmarks:
                        cx = int(round(lm.x * FRAME_W))
                        cy = int(round(lm.y * FRAME_H))
                        lm_px.append((cx, cy))

                zoomed_layer, crop_x, crop_y, crop_w, crop_h = get_zoom_view(drawing_layer, zoom)

                # Subtle dark slate vignette around edges (center face stays natural)
                img_display = (
                    img_display.astype(np.float32) * (1.0 - vignette_mask) + vignette_bg * vignette_mask
                ).astype(np.uint8)

                # Composite drawing cleanly onto camera feed (no color tint)
                composite_drawing(img_display, zoomed_layer)

                hover_tool = None
                hover_swatch_idx = None
                gesture_state = "IDLE"
                cursor_pt = None
                is_pinch_active = False

                if lm_px:
                    draw_hand_skeleton(img_display, lm_px, alpha=0.35)

                    raw_state, pinch_dist = classify_gesture(lm_px)
                    gesture_state = debouncer.update(raw_state)

                    # Release pinch latch with hysteresis
                    if pinch_dist > PINCH_RELEASE_PX:
                        pinch_latched = False

                    x1, y1 = smoother.update(lm_px[8][0], lm_px[8][1], time.monotonic())
                    cursor_pt = (x1, y1)
                    canvas_x = int(crop_x + (x1 / FRAME_W) * crop_w)
                    canvas_y = int(crop_y + (y1 / FRAME_H) * crop_h)

                    hover_tool = hit_test_pills(x1, y1)
                    swatch_hit = hit_test_swatches(x1, y1, pad=6)
                    if swatch_hit is not None:
                        hover_swatch_idx = swatch_hit[0]

                    in_slider = (
                        show_size_slider
                        and (SLIDER_X1 <= x1 <= SLIDER_X2)
                        and (SLIDER_Y1 - 6 <= y1 <= SLIDER_Y2 + 6)
                    )

                    if gesture_state == "ZOOM":
                        xp, yp = 0, 0
                        if prev_zoom_dist > 0:
                            delta = pinch_dist - prev_zoom_dist
                            if abs(delta) > 3.5:
                                zoom = max(zoom_min, min(zoom_max, zoom + delta * 0.003))
                        prev_zoom_dist = pinch_dist
                    else:
                        prev_zoom_dist = 0.0

                    if gesture_state == "SELECT":
                        xp, yp = 0, 0
                        if pinch_dist < PINCH_CLICK_PX:
                            is_pinch_active = True
                            if not pinch_latched:
                                pinch_latched = True
                                if hover_tool is not None:
                                    if hover_tool == "save":
                                        trigger_save()
                                        continue
                                    elif hover_tool == "size":
                                        show_size_slider = not show_size_slider
                                    elif hover_tool == "color":
                                        # Focus color swatch row; keep current drawing tool
                                        show_size_slider = False
                                    else:
                                        tool = hover_tool
                                        show_size_slider = False
                                elif swatch_hit is not None:
                                    draw_color = swatch_hit[1]
                                    if tool == "eraser":
                                        tool = "draw"
                                elif in_slider:
                                    brush_thickness = int(
                                        np.clip(
                                            np.interp(x1, [SLIDER_TRACK_X1, SLIDER_TRACK_X2], [BRUSH_MIN, BRUSH_MAX]),
                                            BRUSH_MIN,
                                            BRUSH_MAX,
                                        )
                                    )

                    elif gesture_state == "DRAW":
                        if in_slider:
                            xp, yp = 0, 0
                            brush_thickness = int(
                                np.clip(
                                    np.interp(x1, [SLIDER_TRACK_X1, SLIDER_TRACK_X2], [BRUSH_MIN, BRUSH_MAX]),
                                    BRUSH_MIN,
                                    BRUSH_MAX,
                                )
                            )
                        else:
                            over_ui = (
                                (TOOLBAR_X <= x1 <= TOOLBAR_X + TOOLBAR_W and TOOLBAR_Y <= y1 <= TOOLBAR_Y + TOOLBAR_H)
                                or (y1 >= HUD_RECT[1] - 4)
                                or (y1 <= 46)
                            )
                            if not over_ui:
                                if tool == "draw":
                                    if xp == 0 and yp == 0:
                                        xp, yp = canvas_x, canvas_y
                                    steps = max(1, int(math.hypot(canvas_x - xp, canvas_y - yp) / 3))
                                    radius = max(1, brush_thickness // 2)
                                    for i in range(steps + 1):
                                        xi = int(xp + (canvas_x - xp) * i / steps)
                                        yi = int(yp + (canvas_y - yp) * i / steps)
                                        cv2.circle(drawing_layer, (xi, yi), radius, draw_color, -1, cv2.LINE_AA)
                                    xp, yp = canvas_x, canvas_y
                                elif tool == "eraser":
                                    if xp == 0 and yp == 0:
                                        xp, yp = canvas_x, canvas_y
                                    cv2.line(drawing_layer, (xp, yp), (canvas_x, canvas_y), (0, 0, 0), eraser_thickness)
                                    xp, yp = canvas_x, canvas_y
                                elif tool == "spray":
                                    xp, yp = 0, 0
                                    for _ in range(28):
                                        ox = random.randint(-brush_thickness, brush_thickness)
                                        oy = random.randint(-brush_thickness, brush_thickness)
                                        if ox * ox + oy * oy <= brush_thickness * brush_thickness:
                                            sx, sy = canvas_x + ox, canvas_y + oy
                                            if 0 <= sx < FRAME_W and 0 <= sy < FRAME_H:
                                                cv2.circle(drawing_layer, (sx, sy), 1, draw_color, -1)
                                elif tool == "crayon":
                                    if xp == 0 and yp == 0:
                                        xp, yp = canvas_x, canvas_y
                                    stroke_w = max(1, brush_thickness // 3)
                                    for _ in range(5):
                                        jx1 = xp + random.randint(-3, 3)
                                        jy1 = yp + random.randint(-3, 3)
                                        jx2 = canvas_x + random.randint(-3, 3)
                                        jy2 = canvas_y + random.randint(-3, 3)
                                        cv2.line(drawing_layer, (jx1, jy1), (jx2, jy2), draw_color, stroke_w, cv2.LINE_AA)
                                    xp, yp = canvas_x, canvas_y
                            else:
                                xp, yp = 0, 0
                    else:
                        # PAUSE / IDLE
                        xp, yp = 0, 0
                else:
                    xp, yp = 0, 0
                    prev_zoom_dist = 0.0
                    pinch_latched = False
                    smoother.reset()
                    debouncer.update("IDLE")

                # Render modern floating UI widgets
                draw_title_bar(img_display)
                draw_toolbar(img_display, tool, hover_tool, show_size_slider)
                if show_size_slider:
                    draw_size_slider(img_display, brush_thickness)
                draw_status_hud(img_display, tool, gesture_state, brush_thickness, draw_color, zoom, fps)
                draw_color_swatches(img_display, draw_color, hover_swatch_idx)

                # Fingertip cursor ring (radius = brush_thickness + 6)
                if cursor_pt is not None:
                    cx, cy = cursor_pt
                    ring_r = min(46, brush_thickness + 6)
                    ring_col = COL_ACCENT if is_pinch_active else draw_color
                    cv2.circle(img_display, (cx, cy), ring_r, ring_col, 2, cv2.LINE_AA)
                    cv2.circle(img_display, (cx, cy), 3, COL_TEXT_WHITE, -1, cv2.LINE_AA)

                cv2.imshow("Air Canvas", img_display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    drawing_layer[:] = 0
                    xp, yp = 0, 0
                    zoom = 1.0
                    tool = "draw"
                    show_size_slider = False
                    print("Canvas reset.")
                elif key == ord("3"):
                    contour_points = extract_contour_points(drawing_layer)
                    if contour_points is not None and export_points_to_json(contour_points):
                        open_3d_viewer()
            except Exception as loop_exc:
                print(f"[Loop error] {loop_exc}")
                continue
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        if _http_server is not None:
            _http_server.shutdown()


if __name__ == "__main__":
    main()
