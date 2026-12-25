"""
Air Canvas — Modern OpenCV + MediaPipe Hand-Tracking Drawing App.

Gesture States (debounced over 3 consecutive frames, rotation-aware vector angles):
  - DRAW   : Index finger extended only                    -> Draw with active tool / drag size slider
  - SELECT : Index + middle fingers extended               -> Hover toolbar & color swatches (pen lifted)
  - CLICK  : Thumb + index pinch (< 35 px normalized)      -> Click/activate hovered toolbar pill or swatch
  - ZOOM   : Index + middle + ring fingers extended        -> Adjust zoom (0.6x-2.5x) via thumb-index distance
  - PAUSE  : All 5 fingers extended (open palm)            -> Lift pen, pause drawing
  - IDLE   : Fist (all fingers down) or other posture      -> Pen lifted

Keyboard Shortcuts (always active):
  - D       : Draw tool          - E     : Eraser tool
  - S       : Spray tool         - C     : Crayon tool
  - B       : Cycle color        - +/-   : Increase / decrease brush size (2-40)
  - Z / X   : Zoom in / out      - P     : Save PNG (opens in-window save card)
  - 3       : Convert to 3D      - R     : Reset canvas, zoom, and tool
  - M       : Toggle mouse mode  - H     : Toggle help overlay
  - Q / ESC : Quit

Mouse Controls (active when Mouse Mode is ON or no hand is detected):
  - Left click + drag on canvas      : Draw with active tool / color / size
  - Left click on toolbar pill       : Select tool / toggle size slider / save
  - Left click on color circle       : Pick drawing color
  - Left click + drag on size slider : Change brush size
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

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
HTTP_PORT = 8000
WIN_NAME = "Air Canvas"
FRAME_W, FRAME_H = 640, 480
WIN_INIT_W, WIN_INIT_H = 1280, 720
MAX_FPS = 30.0
MIN_FRAME_DT = 1.0 / MAX_FPS

# Temporal landmark persistence (keeps last hand for up to N missed frames)
MAX_LANDMARK_PERSIST_FRAMES = 10

# Theme palette (BGR for OpenCV)
COL_BG_SLATE = (42, 23, 15)        # #0F172A
COL_GLASS = (39, 24, 17)           # #111827
COL_BORDER = (81, 55, 55)          # #374151
COL_ACCENT = (238, 211, 34)        # #22D3EE (cyan/teal)
COL_PILL_IDLE = (59, 41, 30)       # #1E293B
COL_PILL_HOVER = (86, 62, 42)
COL_TEXT_WHITE = (252, 250, 248)   # #F8FAFC
COL_TEXT_MUTED = (184, 163, 148)   # #94A3B8
COL_TEXT_DARK = (24, 18, 12)
COL_SKELETON = (210, 195, 160)
COL_GREEN = (153, 211, 52)         # #34D399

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

# Top bar widgets (y=8..42)
HELP_BADGE_RECT = (12, 8, 124, 38)
TITLE_RECT = (175, 8, 465, 42)
MOUSE_BADGE_RECT = (496, 8, 628, 38)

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
SLIDER_X2, SLIDER_Y2 = 480, 170   # 44px tall for generous hitbox
SLIDER_TRACK_X1, SLIDER_TRACK_X2 = SLIDER_X1 + 22, SLIDER_X2 - 74
SLIDER_TRACK_Y = (SLIDER_Y1 + SLIDER_Y2) // 2
BRUSH_MIN, BRUSH_MAX = 2, 40

# Bottom-left status HUD pill & bottom-right color swatch pill
HUD_RECT = (12, 434, 358, 470)
SWATCH_PANEL_RECT = (368, 434, 628, 470)
SWATCH_RADIUS = 8
SWATCH_SPACING = 30
SWATCH_START_X = SWATCH_PANEL_RECT[0] + 25
SWATCH_CY = (SWATCH_PANEL_RECT[1] + SWATCH_PANEL_RECT[3]) // 2

# In-window Save Card button rects
SAVE_CARD_RECT = (110, 82, 530, 398)
SAVE_BTN_3D = (145, 330, 325, 376)      # 180x46 (>=44x44)
SAVE_BTN_QUIT = (345, 330, 495, 376)    # 150x46 (>=44x44)

# Pinch thresholds (normalized px) & debounce frame count
PINCH_CLICK_PX = 35.0
PINCH_RELEASE_PX = 44.0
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
def build_vignette_mask(width=FRAME_W, height=FRAME_H, strength=0.36):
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
# UI Layout Hitboxes & Renderers (min 44x44 effective hitboxes)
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


def _in_rect(x, y, rect):
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def hit_test_pills(x, y):
    """Generous 60x50+ pill hitbox (adds 4px vertical tolerance)."""
    for tid, _, (x1, y1, x2, y2) in PILL_RECTS:
        if (x1 - 4) <= x <= (x2 + 4) and (y1 - 6) <= y <= (y2 + 6):
            return tid
    return None


def hit_test_swatches(x, y):
    """44px-tall Voronoi swatch row hitbox so every color circle is easy to hit."""
    px1, py1, px2, py2 = SWATCH_PANEL_RECT
    if (px1 - 4) <= x <= (px2 + 4) and (py1 - 8) <= y <= (py2 + 8):
        nearest = min(SWATCH_CENTERS, key=lambda item: abs(x - item[2][0]))
        return nearest[0], nearest[1]
    return None


def draw_top_bar(img, mouse_mode, help_open):
    """Top bar: [H] Help badge, centered AIR CANVAS title, Mouse Mode badge."""
    # Help badge (left)
    hx1, hy1, hx2, hy2 = HELP_BADGE_RECT
    blend_glass_panel(img, hx1, hy1, hx2, hy2, bg_color=COL_ACCENT if help_open else COL_GLASS, alpha=0.80, radius=8)
    hcol = COL_TEXT_DARK if help_open else COL_TEXT_WHITE
    cv2.putText(img, "H: Help", (hx1 + 26, hy2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, hcol, 1, cv2.LINE_AA)

    # Title bar (center)
    blend_glass_panel(img, *TITLE_RECT, bg_color=COL_GLASS, alpha=0.74, radius=10)
    draw_spaced_text(img, "AIR CANVAS", FRAME_W // 2, 23, cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_TEXT_WHITE, 1, spacing=3)
    subtitle = "OpenCV + MediaPipe  |  Hand Tracking"
    sw = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)[0][0]
    cv2.putText(img, subtitle, ((FRAME_W - sw) // 2, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.30, COL_TEXT_MUTED, 1, cv2.LINE_AA)

    # Mouse mode badge (right)
    mx1, my1, mx2, my2 = MOUSE_BADGE_RECT
    blend_glass_panel(img, mx1, my1, mx2, my2, bg_color=COL_GLASS, alpha=0.80, radius=8)
    dot_col = COL_GREEN if mouse_mode else COL_TEXT_MUTED
    cv2.circle(img, (mx1 + 14, (my1 + my2) // 2), 4, dot_col, -1, cv2.LINE_AA)
    label = "Mouse Mode: ON" if mouse_mode else "Mouse Mode: OFF"
    cv2.putText(img, label, (mx1 + 24, my2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_TEXT_WHITE, 1, cv2.LINE_AA)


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
            if is_hover:
                draw_rounded_rect(img, (x1, y1), (x2, y2), COL_TEXT_WHITE, radius=PILL_RADIUS, thickness=1)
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
    blend_glass_panel(img, SLIDER_X1, SLIDER_Y1, SLIDER_X2, SLIDER_Y2, bg_color=COL_GLASS, alpha=0.88, radius=10)
    cv2.line(img, (SLIDER_TRACK_X1, SLIDER_TRACK_Y), (SLIDER_TRACK_X2, SLIDER_TRACK_Y), COL_BORDER, 4, cv2.LINE_AA)
    t = (brush_thickness - BRUSH_MIN) / float(BRUSH_MAX - BRUSH_MIN)
    knob_x = int(SLIDER_TRACK_X1 + t * (SLIDER_TRACK_X2 - SLIDER_TRACK_X1))
    cv2.line(img, (SLIDER_TRACK_X1, SLIDER_TRACK_Y), (knob_x, SLIDER_TRACK_Y), COL_ACCENT, 4, cv2.LINE_AA)
    cv2.circle(img, (knob_x, SLIDER_TRACK_Y), 11, COL_ACCENT, -1, cv2.LINE_AA)
    cv2.circle(img, (knob_x, SLIDER_TRACK_Y), 11, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{brush_thickness}px", (SLIDER_TRACK_X2 + 14, SLIDER_TRACK_Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT_WHITE, 1, cv2.LINE_AA)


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


def draw_status_hud(img, active_tool, brush_thickness, draw_color, zoom, fps, active_mode_label):
    """Compact bottom-left status HUD pill."""
    x1, y1, x2, y2 = HUD_RECT
    blend_glass_panel(img, x1, y1, x2, y2, bg_color=COL_GLASS, alpha=0.82, radius=10)
    ty = y2 - 13
    cy = (y1 + y2) // 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.35
    cv2.putText(img, active_tool.upper(), (x1 + 10, ty), font, scale, COL_ACCENT, 1, cv2.LINE_AA)
    cv2.putText(img, f"SZ:{brush_thickness}", (x1 + 68, ty), font, scale, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 124, cy), 6, draw_color, -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + 124, cy), 6, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{zoom:.1f}x", (x1 + 140, ty), font, scale, COL_TEXT_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"{int(fps):2d}FPS", (x1 + 182, ty), font, scale, COL_TEXT_MUTED, 1, cv2.LINE_AA)
    mode_col = COL_ACCENT if active_mode_label == "Finger" else COL_GREEN
    cv2.putText(img, f"Mode:{active_mode_label}", (x1 + 236, ty), font, scale, mode_col, 1, cv2.LINE_AA)


def draw_help_overlay(img):
    """Translucent help overlay card listing keyboard shortcuts and gestures."""
    card = (80, 128, 560, 416)
    blend_glass_panel(img, *card, bg_color=COL_GLASS, alpha=0.92, radius=14, border_color=COL_ACCENT)
    draw_spaced_text(img, "CONTROLS & GESTURES", FRAME_W // 2, 158, cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_ACCENT, 1, spacing=2)
    cv2.line(img, (card[0] + 24, 170), (card[2] - 24, 170), COL_BORDER, 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    left_lines = [
        ("KEYBOARD SHORTCUTS", COL_TEXT_WHITE),
        ("D / E / S / C : Draw / Erase / Spray / Crayon", COL_TEXT_MUTED),
        ("B             : Cycle drawing color", COL_TEXT_MUTED),
        ("+ / -         : Brush size up / down (2-40)", COL_TEXT_MUTED),
        ("Z / X         : Zoom in / out", COL_TEXT_MUTED),
        ("P             : Save PNG (in-window card)", COL_TEXT_MUTED),
        ("3             : Export & open 3D viewer", COL_TEXT_MUTED),
        ("M             : Toggle Mouse Mode", COL_TEXT_MUTED),
        ("R             : Reset canvas & zoom", COL_TEXT_MUTED),
        ("H             : Toggle this help overlay", COL_TEXT_MUTED),
        ("Q / ESC       : Quit", COL_TEXT_MUTED),
    ]
    y = 194
    for text, col in left_lines:
        cv2.putText(img, text, (card[0] + 22, y), font, 0.34, col, 1, cv2.LINE_AA)
        y += 19

    right_x = card[0] + 278
    right_lines = [
        ("FINGER GESTURES", COL_TEXT_WHITE),
        ("Index only     : Draw", COL_TEXT_MUTED),
        ("Index + Middle : Select / Hover", COL_TEXT_MUTED),
        ("Thumb+Idx pinch: Click UI", COL_TEXT_MUTED),
        ("3 fingers up   : Pinch to Zoom", COL_TEXT_MUTED),
        ("Open palm (5)  : Pause drawing", COL_TEXT_MUTED),
        ("Fist           : Idle", COL_TEXT_MUTED),
        ("", COL_TEXT_MUTED),
        ("MOUSE MODE", COL_TEXT_WHITE),
        ("Drag canvas    : Draw", COL_TEXT_MUTED),
        ("Click pills    : Switch tools", COL_TEXT_MUTED),
    ]
    y = 194
    for text, col in right_lines:
        if text:
            cv2.putText(img, text, (right_x, y), font, 0.34, col, 1, cv2.LINE_AA)
        y += 19


def draw_save_card_overlay(img, filename, preview_img):
    """In-window rounded dark save card (never creates/destroys a second window)."""
    blend_glass_panel(img, *SAVE_CARD_RECT, bg_color=COL_GLASS, alpha=0.95, radius=16, border_color=COL_BORDER)
    cv2.line(img, (SAVE_CARD_RECT[0] + 30, SAVE_CARD_RECT[1] + 2), (SAVE_CARD_RECT[2] - 30, SAVE_CARD_RECT[1] + 2), COL_ACCENT, 2, cv2.LINE_AA)
    draw_spaced_text(img, "IMAGE SAVED", FRAME_W // 2, 118, cv2.FONT_HERSHEY_SIMPLEX, 0.68, COL_ACCENT, 2, spacing=3)

    short_name = os.path.basename(filename)
    nw = cv2.getTextSize(short_name, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
    cv2.putText(img, short_name, ((FRAME_W - nw) // 2, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT_MUTED, 1, cv2.LINE_AA)

    thumb = cv2.resize(preview_img, (240, 150), interpolation=cv2.INTER_AREA)
    tx1, ty1 = (FRAME_W - 240) // 2, 158
    img[ty1:ty1 + 150, tx1:tx1 + 240] = thumb
    draw_rounded_rect(img, (tx1, ty1), (tx1 + 240, ty1 + 150), COL_BORDER, radius=6, thickness=1)

    draw_rounded_rect(img, SAVE_BTN_3D[:2], SAVE_BTN_3D[2:], COL_ACCENT, radius=10, thickness=-1)
    l3 = "Convert to 3D (3)"
    s3 = cv2.getTextSize(l3, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
    cv2.putText(img, l3, ((SAVE_BTN_3D[0] + SAVE_BTN_3D[2] - s3[0]) // 2, (SAVE_BTN_3D[1] + SAVE_BTN_3D[3] + s3[1]) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_TEXT_DARK, 1, cv2.LINE_AA)

    draw_rounded_rect(img, SAVE_BTN_QUIT[:2], SAVE_BTN_QUIT[2:], COL_PILL_IDLE, radius=10, thickness=-1)
    draw_rounded_rect(img, SAVE_BTN_QUIT[:2], SAVE_BTN_QUIT[2:], COL_BORDER, radius=10, thickness=1)
    lq = "Quit (Q)"
    sq = cv2.getTextSize(lq, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
    cv2.putText(img, lq, ((SAVE_BTN_QUIT[0] + SAVE_BTN_QUIT[2] - sq[0]) // 2, (SAVE_BTN_QUIT[1] + SAVE_BTN_QUIT[3] + sq[1]) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_TEXT_WHITE, 1, cv2.LINE_AA)

    hint = "Press C to continue drawing"
    hw = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.33, 1)[0][0]
    cv2.putText(img, hint, ((FRAME_W - hw) // 2, 391), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COL_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_hand_skeleton(img, lm_px, is_pinching=False, alpha=0.35):
    """Draw translucent 21-landmark skeleton + highlighted thumb-index pinch zone."""
    overlay = img.copy()
    for a, b in HAND_CONNECTIONS:
        if a < len(lm_px) and b < len(lm_px):
            cv2.line(overlay, lm_px[a], lm_px[b], COL_SKELETON, 1, cv2.LINE_AA)
    for idx, pt in enumerate(lm_px):
        r = 3 if idx in (4, 8, 12, 16, 20) else 2
        col = COL_ACCENT if idx in (4, 8) else COL_TEXT_WHITE
        cv2.circle(overlay, pt, r, col, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)

    # Pinch zone highlight between thumb tip (4) and index tip (8)
    thumb_pt, index_pt = lm_px[4], lm_px[8]
    line_col = COL_ACCENT if is_pinching else COL_TEXT_MUTED
    cv2.line(img, thumb_pt, index_pt, line_col, 2 if is_pinching else 1, cv2.LINE_AA)
    cv2.circle(img, thumb_pt, 5, COL_ACCENT if is_pinching else COL_TEXT_WHITE, -1, cv2.LINE_AA)
    if is_pinching:
        mid = ((thumb_pt[0] + index_pt[0]) // 2, (thumb_pt[1] + index_pt[1]) // 2)
        cv2.circle(img, mid, 12, COL_ACCENT, 2, cv2.LINE_AA)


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
        weights = list(range(1, len(self.history) + 1))
        w_sum = sum(weights)
        wx = sum(p[0] * w for p, w in zip(self.history, weights)) / w_sum
        wy = sum(p[1] * w for p, w in zip(self.history, weights)) / w_sum
        if not self.initialized:
            self.last_x, self.last_y = wx, wy
            self.initialized = True
        else:
            tx = 0.55 * ex + 0.45 * wx
            ty = 0.55 * ey + 0.45 * wy
            dist = math.hypot(tx - self.last_x, ty - self.last_y)
            alpha = min(0.85, self.ema_alpha + dist * 0.015)
            self.last_x += alpha * (tx - self.last_x)
            self.last_y += alpha * (ty - self.last_y)
        return int(round(self.last_x)), int(round(self.last_y))

    def reset(self):
        self.fx.reset()
        self.fy.reset()
        self.history.clear()
        self.initialized = False


# ---------------------------------------------------------------------------
# Multi-Finger Vector Gesture Detection (MCP->PIP vs PIP->TIP angle < 45 deg)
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


def detect_fingers(lm_px):
    """
    Detect (thumb, index, middle, ring, pinky) extension using vector angle
    between MCP->PIP and PIP->TIP (< 45 deg) and tip-above-pip check.
    """
    def finger_up(mcp_i, pip_i, tip_i):
        ang = _segment_angle_deg(lm_px[mcp_i], lm_px[pip_i], lm_px[tip_i])
        return ang < 45.0 and lm_px[tip_i][1] < lm_px[pip_i][1]

    # Thumb: vector angle between MCP(2)->IP(3) and IP(3)->TIP(4) + away from pinky MCP(17)
    thumb_ang = _segment_angle_deg(lm_px[2], lm_px[3], lm_px[4])
    thumb_away = _dist(lm_px[17], lm_px[4]) > _dist(lm_px[17], lm_px[2]) * 1.15
    thumb_up = thumb_ang < 45.0 and thumb_away

    index_up = finger_up(5, 6, 8)
    middle_up = finger_up(9, 10, 12)
    ring_up = finger_up(13, 14, 16)
    pinky_up = finger_up(17, 18, 20)
    return thumb_up, index_up, middle_up, ring_up, pinky_up


def classify_gesture(lm_px):
    """Return (raw_state, normalized_pinch_dist_px) from 21 pixel landmarks."""
    thumb_up, index_up, middle_up, ring_up, pinky_up = detect_fingers(lm_px)
    palm_scale = max(40.0, _dist(lm_px[5], lm_px[17]))
    pinch_dist = _dist(lm_px[4], lm_px[8]) * (80.0 / palm_scale)

    # Open palm (all 5 fingers up) -> PAUSE
    if thumb_up and index_up and middle_up and ring_up and pinky_up:
        return "PAUSE", pinch_dist
    # Fist (all fingers down) -> IDLE
    if not (thumb_up or index_up or middle_up or ring_up or pinky_up):
        return "IDLE", pinch_dist
    # Index + middle + ring up -> ZOOM
    if index_up and middle_up and ring_up and not pinky_up:
        return "ZOOM", pinch_dist
    # Index + middle up -> SELECT (hover toolbar; pinch to click)
    if index_up and middle_up and not ring_up and not pinky_up:
        return "SELECT", pinch_dist
    # Keep SELECT active during pinch even if index bends slightly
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
# Zoom, Save & 3D Export Pipeline (viewer.html / points.json unchanged)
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


def is_window_minimized(win_name):
    """Best-effort check for minimized/collapsed OpenCV HighGUI windows on Windows."""
    try:
        rect = cv2.getWindowImageRect(win_name)
        if rect[2] <= 0 or rect[3] <= 0:
            return True
        if rect[0] <= -30000 or rect[1] <= -30000:
            return True
    except Exception:
        return False
    return False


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

    # Create fixed resizable window ONCE at startup (prevents freeze on resize/minimize)
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, WIN_INIT_W, WIN_INIT_H)

    # Mouse state populated by OpenCV callback and consumed on main loop thread
    mouse = {
        "x": FRAME_W // 2,
        "y": FRAME_H // 2,
        "down": False,
        "clicked": False,
        "click_x": 0,
        "click_y": 0,
        "dragging_slider": False,
        "moved": False,
    }

    def mouse_callback(event, mx, my, _flags, _param):
        mx = max(0, min(FRAME_W - 1, mx))
        my = max(0, min(FRAME_H - 1, my))
        mouse["x"] = mx
        mouse["y"] = my
        mouse["moved"] = True
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["down"] = True
            mouse["clicked"] = True
            mouse["click_x"] = mx
            mouse["click_y"] = my
        elif event == cv2.EVENT_LBUTTONUP:
            mouse["down"] = False
            mouse["dragging_slider"] = False

    cv2.setMouseCallback(WIN_NAME, mouse_callback)

    drawing_layer = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    vignette_mask = build_vignette_mask(FRAME_W, FRAME_H, strength=0.36)
    vignette_bg = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, dtype=np.float32)

    smoother = CursorSmoother(history_len=5, ema_alpha=0.25)
    debouncer = GestureDebouncer(required_frames=GESTURE_DEBOUNCE_FRAMES)

    tool = "draw"
    color_idx = 0
    draw_color = PALETTE_COLORS[color_idx]
    brush_thickness = 8
    eraser_thickness = 34
    xp, yp = 0, 0
    mxp, myp = 0, 0
    save_count = 0
    zoom = 1.0
    zoom_min, zoom_max = 0.6, 2.5
    prev_zoom_dist = 0.0
    show_size_slider = False
    show_help = False
    mouse_mode = True
    pinch_latched = False
    last_ts_ms = 0

    # Temporal landmark persistence
    last_lm_px = None
    missing_frames = 0

    # In-window Save Card state
    save_modal = {"active": False, "filename": "", "preview": None}

    prev_tick = cv2.getTickCount()
    tick_freq = cv2.getTickFrequency()
    fps = 0.0
    first_frame_shown = False
    last_frame = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, np.uint8)
    running = True

    def composite_drawing(base, layer):
        """Overlay non-zero drawing pixels cleanly without tinting the camera feed."""
        mask = np.any(layer > 0, axis=2)
        base[mask] = layer[mask]

    def apply_stroke(target_x, target_y, prev_x, prev_y):
        """Draw with current tool onto drawing_layer; returns updated (prev_x, prev_y)."""
        if tool == "draw":
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = target_x, target_y
            steps = max(1, int(math.hypot(target_x - prev_x, target_y - prev_y) / 3))
            radius = max(1, brush_thickness // 2)
            for i in range(steps + 1):
                xi = int(prev_x + (target_x - prev_x) * i / steps)
                yi = int(prev_y + (target_y - prev_y) * i / steps)
                cv2.circle(drawing_layer, (xi, yi), radius, draw_color, -1, cv2.LINE_AA)
            return target_x, target_y
        elif tool == "eraser":
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = target_x, target_y
            cv2.line(drawing_layer, (prev_x, prev_y), (target_x, target_y), (0, 0, 0), eraser_thickness)
            return target_x, target_y
        elif tool == "spray":
            for _ in range(28):
                ox = random.randint(-brush_thickness, brush_thickness)
                oy = random.randint(-brush_thickness, brush_thickness)
                if ox * ox + oy * oy <= brush_thickness * brush_thickness:
                    sx, sy = target_x + ox, target_y + oy
                    if 0 <= sx < FRAME_W and 0 <= sy < FRAME_H:
                        cv2.circle(drawing_layer, (sx, sy), 1, draw_color, -1)
            return 0, 0
        elif tool == "crayon":
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = target_x, target_y
            stroke_w = max(1, brush_thickness // 3)
            for _ in range(5):
                jx1 = prev_x + random.randint(-3, 3)
                jy1 = prev_y + random.randint(-3, 3)
                jx2 = target_x + random.randint(-3, 3)
                jy2 = target_y + random.randint(-3, 3)
                cv2.line(drawing_layer, (jx1, jy1), (jx2, jy2), draw_color, stroke_w, cv2.LINE_AA)
            return target_x, target_y
        return 0, 0

    def trigger_save():
        nonlocal save_count, show_size_slider, show_help
        filename = os.path.join(BASE_DIR, f"aircanvas_{save_count}.png")
        save_img = np.full((FRAME_H, FRAME_W, 3), COL_BG_SLATE, np.uint8)
        composite_drawing(save_img, drawing_layer)
        cv2.imwrite(filename, save_img)
        print(f"Saved: {filename}")
        save_count += 1
        show_size_slider = False
        show_help = False
        save_modal["active"] = True
        save_modal["filename"] = filename
        save_modal["preview"] = save_img

    def set_slider_from_x(x_val):
        nonlocal brush_thickness
        brush_thickness = int(
            np.clip(
                np.interp(x_val, [SLIDER_TRACK_X1, SLIDER_TRACK_X2], [BRUSH_MIN, BRUSH_MAX]),
                BRUSH_MIN,
                BRUSH_MAX,
            )
        )

    def handle_toolbar_action(action_id):
        nonlocal tool, show_size_slider
        if action_id == "save":
            trigger_save()
        elif action_id == "size":
            show_size_slider = not show_size_slider
        elif action_id == "color":
            show_size_slider = False
        else:
            tool = action_id
            show_size_slider = False

    try:
        while running:
            iter_start = time.perf_counter()
            try:
                # Check if user closed the window
                if first_frame_shown:
                    if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    # Skip heavy work while minimized, keep Windows event loop alive
                    if is_window_minimized(WIN_NAME):
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27):
                            break
                        time.sleep(MIN_FRAME_DT)
                        continue

                success, frame = cap.read()
                if success and frame is not None:
                    last_frame = cv2.resize(cv2.flip(frame, 1), (FRAME_W, FRAME_H))
                # Do not break on failed read; keep pumping waitKey(1)
                img = last_frame.copy()

                # FPS via cv2.getTickCount
                cur_tick = cv2.getTickCount()
                dt = (cur_tick - prev_tick) / tick_freq
                prev_tick = cur_tick
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

                # Run MediaPipe VIDEO detection only on new valid frames and not in save modal
                lm_px = None
                hand_detected_fresh = False
                if success and not save_modal["active"]:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                    ts_ms = int(time.time() * 1000)
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                    last_ts_ms = ts_ms
                    detection_result = hands.detect_for_video(mp_image, ts_ms)
                    if detection_result.hand_landmarks:
                        hand_landmarks = detection_result.hand_landmarks[0]
                        lm_px = [(int(round(lm.x * FRAME_W)), int(round(lm.y * FRAME_H))) for lm in hand_landmarks]
                        last_lm_px = lm_px
                        missing_frames = 0
                        hand_detected_fresh = True
                    else:
                        missing_frames += 1
                        if last_lm_px is not None and missing_frames <= MAX_LANDMARK_PERSIST_FRAMES:
                            lm_px = last_lm_px
                        else:
                            last_lm_px = None
                            smoother.reset()
                            debouncer.update("IDLE")
                elif last_lm_px is not None and missing_frames <= MAX_LANDMARK_PERSIST_FRAMES and not save_modal["active"]:
                    lm_px = last_lm_px

                zoomed_layer, crop_x, crop_y, crop_w, crop_h = get_zoom_view(drawing_layer, zoom)

                # Subtle dark slate vignette around edges (center face stays natural)
                img_display = (
                    img.astype(np.float32) * (1.0 - vignette_mask) + vignette_bg * vignette_mask
                ).astype(np.uint8)
                composite_drawing(img_display, zoomed_layer)

                hover_tool = None
                hover_swatch_idx = None
                cursor_pt = None
                is_pinch_active = False
                active_mode_label = "Mouse" if (mouse_mode or not hand_detected_fresh) else "Finger"

                # Consume single-click edge from mouse callback
                m_clicked = mouse["clicked"]
                mouse["clicked"] = False
                mx, my = mouse["x"], mouse["y"]
                mcx, mcy = mouse["click_x"], mouse["click_y"]

                if save_modal["active"]:
                    if m_clicked:
                        if _in_rect(mcx, mcy, SAVE_BTN_3D):
                            save_modal["active"] = False
                            contour_points = extract_contour_points(drawing_layer)
                            if contour_points is not None and export_points_to_json(contour_points):
                                open_3d_viewer()
                        elif _in_rect(mcx, mcy, SAVE_BTN_QUIT):
                            running = False
                else:
                    # Mouse hover & click handling (never blocked by missing hand)
                    m_hover_pill = hit_test_pills(mx, my)
                    m_hover_swatch = hit_test_swatches(mx, my)
                    if m_hover_pill is not None:
                        hover_tool = m_hover_pill
                    if m_hover_swatch is not None:
                        hover_swatch_idx = m_hover_swatch[0]

                    m_in_slider = (
                        show_size_slider
                        and SLIDER_X1 <= mx <= SLIDER_X2
                        and SLIDER_Y1 <= my <= SLIDER_Y2
                    )
                    m_over_ui = (
                        (TOOLBAR_X <= mx <= TOOLBAR_X + TOOLBAR_W and TOOLBAR_Y <= my <= TOOLBAR_Y + TOOLBAR_H)
                        or (my >= HUD_RECT[1] - 4)
                        or (my <= 44)
                        or m_in_slider
                        or (show_help and 80 <= mx <= 560 and 128 <= my <= 416)
                    )

                    if m_clicked:
                        if _in_rect(mcx, mcy, HELP_BADGE_RECT):
                            show_help = not show_help
                        elif _in_rect(mcx, mcy, MOUSE_BADGE_RECT):
                            mouse_mode = not mouse_mode
                        elif m_hover_pill is not None:
                            handle_toolbar_action(m_hover_pill)
                        elif m_hover_swatch is not None:
                            color_idx = m_hover_swatch[0]
                            draw_color = m_hover_swatch[1]
                            if tool == "eraser":
                                tool = "draw"
                        elif m_in_slider:
                            mouse["dragging_slider"] = True
                            set_slider_from_x(mx)

                    if mouse["down"] and mouse["dragging_slider"] and show_size_slider:
                        set_slider_from_x(mx)
                        mxp, myp = 0, 0
                    elif (mouse_mode or not hand_detected_fresh) and mouse["down"] and not m_over_ui:
                        canvas_mx = int(crop_x + (mx / FRAME_W) * crop_w)
                        canvas_my = int(crop_y + (my / FRAME_H) * crop_h)
                        mxp, myp = apply_stroke(canvas_mx, canvas_my, mxp, myp)
                        active_mode_label = "Mouse"
                    else:
                        mxp, myp = 0, 0

                    # Hand tracking handling (works in parallel with mouse)
                    if lm_px is not None:
                        raw_state, pinch_dist = classify_gesture(lm_px)
                        gesture_state = debouncer.update(raw_state)
                        is_pinch_active = pinch_dist < PINCH_CLICK_PX
                        if pinch_dist > PINCH_RELEASE_PX:
                            pinch_latched = False

                        draw_hand_skeleton(img_display, lm_px, is_pinching=is_pinch_active, alpha=0.35)

                        x1, y1 = smoother.update(lm_px[8][0], lm_px[8][1], time.monotonic())
                        cursor_pt = (x1, y1)
                        canvas_x = int(crop_x + (x1 / FRAME_W) * crop_w)
                        canvas_y = int(crop_y + (y1 / FRAME_H) * crop_h)

                        f_hover_pill = hit_test_pills(x1, y1)
                        f_swatch_hit = hit_test_swatches(x1, y1)
                        if f_hover_pill is not None:
                            hover_tool = f_hover_pill
                        if f_swatch_hit is not None:
                            hover_swatch_idx = f_swatch_hit[0]

                        f_in_slider = (
                            show_size_slider
                            and SLIDER_X1 <= x1 <= SLIDER_X2
                            and SLIDER_Y1 <= y1 <= SLIDER_Y2
                        )

                        if gesture_state == "ZOOM":
                            xp, yp = 0, 0
                            if prev_zoom_dist > 0:
                                delta = pinch_dist - prev_zoom_dist
                                if abs(delta) > 3.5:
                                    zoom = max(zoom_min, min(zoom_max, zoom + delta * 0.003))
                            prev_zoom_dist = pinch_dist
                            active_mode_label = "Finger"
                        else:
                            prev_zoom_dist = 0.0

                        if gesture_state == "SELECT":
                            xp, yp = 0, 0
                            active_mode_label = "Finger"
                            if is_pinch_active and not pinch_latched:
                                pinch_latched = True
                                if f_hover_pill is not None:
                                    handle_toolbar_action(f_hover_pill)
                                elif f_swatch_hit is not None:
                                    color_idx = f_swatch_hit[0]
                                    draw_color = f_swatch_hit[1]
                                    if tool == "eraser":
                                        tool = "draw"
                                elif f_in_slider:
                                    set_slider_from_x(x1)
                        elif gesture_state == "DRAW":
                            active_mode_label = "Finger"
                            if f_in_slider:
                                xp, yp = 0, 0
                                set_slider_from_x(x1)
                            else:
                                f_over_ui = (
                                    (TOOLBAR_X <= x1 <= TOOLBAR_X + TOOLBAR_W and TOOLBAR_Y <= y1 <= TOOLBAR_Y + TOOLBAR_H)
                                    or (y1 >= HUD_RECT[1] - 4)
                                    or (y1 <= 44)
                                    or (show_help and 80 <= x1 <= 560 and 128 <= y1 <= 416)
                                )
                                if not f_over_ui:
                                    xp, yp = apply_stroke(canvas_x, canvas_y, xp, yp)
                                else:
                                    xp, yp = 0, 0
                        else:
                            # PAUSE / IDLE
                            xp, yp = 0, 0
                    else:
                        xp, yp = 0, 0
                        prev_zoom_dist = 0.0
                        pinch_latched = False

                # Render UI widgets
                draw_top_bar(img_display, mouse_mode, show_help)
                draw_toolbar(img_display, tool, hover_tool, show_size_slider)
                if show_size_slider and not save_modal["active"]:
                    draw_size_slider(img_display, brush_thickness)
                if show_help and not save_modal["active"]:
                    draw_help_overlay(img_display)
                draw_status_hud(img_display, tool, brush_thickness, draw_color, zoom, fps, active_mode_label)
                draw_color_swatches(img_display, draw_color, hover_swatch_idx)

                if save_modal["active"] and save_modal["preview"] is not None:
                    draw_save_card_overlay(img_display, save_modal["filename"], save_modal["preview"])

                # Finger cursor ring (index tip)
                if cursor_pt is not None and not save_modal["active"]:
                    cx, cy = cursor_pt
                    ring_r = min(46, brush_thickness + 6)
                    ring_col = COL_ACCENT if is_pinch_active else draw_color
                    cv2.circle(img_display, (cx, cy), ring_r, ring_col, 2, cv2.LINE_AA)
                    cv2.circle(img_display, (cx, cy), 3, COL_TEXT_WHITE, -1, cv2.LINE_AA)

                cv2.imshow(WIN_NAME, img_display)
                first_frame_shown = True

                # ALWAYS call waitKey(1) to pump Windows message queue
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif save_modal["active"]:
                    if key == ord("3"):
                        save_modal["active"] = False
                        contour_points = extract_contour_points(drawing_layer)
                        if contour_points is not None and export_points_to_json(contour_points):
                            open_3d_viewer()
                    elif key in (ord("c"), ord("C")):
                        save_modal["active"] = False
                elif key in (ord("d"), ord("D")):
                    tool = "draw"
                    show_size_slider = False
                elif key in (ord("e"), ord("E")):
                    tool = "eraser"
                    show_size_slider = False
                elif key in (ord("s"), ord("S")):
                    tool = "spray"
                    show_size_slider = False
                elif key in (ord("c"), ord("C")):
                    tool = "crayon"
                    show_size_slider = False
                elif key in (ord("b"), ord("B")):
                    color_idx = (color_idx + 1) % len(PALETTE_COLORS)
                    draw_color = PALETTE_COLORS[color_idx]
                    if tool == "eraser":
                        tool = "draw"
                elif key in (ord("+"), ord("=")):
                    brush_thickness = min(BRUSH_MAX, brush_thickness + 2)
                elif key in (ord("-"), ord("_")):
                    brush_thickness = max(BRUSH_MIN, brush_thickness - 2)
                elif key in (ord("z"), ord("Z")):
                    zoom = min(zoom_max, round(zoom + 0.1, 2))
                elif key in (ord("x"), ord("X")):
                    zoom = max(zoom_min, round(zoom - 0.1, 2))
                elif key in (ord("p"), ord("P")):
                    trigger_save()
                elif key in (ord("h"), ord("H")):
                    show_help = not show_help
                elif key in (ord("m"), ord("M")):
                    mouse_mode = not mouse_mode
                    print(f"Mouse mode: {'ON' if mouse_mode else 'OFF'}")
                elif key in (ord("r"), ord("R")):
                    drawing_layer[:] = 0
                    xp = yp = mxp = myp = 0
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
                cv2.waitKey(1)

            # Frame-rate cap (~30 FPS) to avoid pegging CPU
            elapsed = time.perf_counter() - iter_start
            remaining = MIN_FRAME_DT - elapsed
            if remaining > 0:
                time.sleep(remaining)
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        if _http_server is not None:
            _http_server.shutdown()


if __name__ == "__main__":
    main()
