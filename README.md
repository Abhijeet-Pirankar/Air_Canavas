# Air Canvas

Air Canvas is a virtual drawing application built using Python, OpenCV, and MediaPipe.

## Features
- Draw in the air using real-time hand gesture tracking
- Compact dark-glass floating toolbar with hover and pinch-click states
- Multiple drawing tools: Draw, Eraser, Spray, Crayon
- 8-color swatch bar with selectable hitboxes and horizontal brush-size slider (`2–40 px`)
- Pinch-to-zoom canvas (`0.6x`–`2.5x`) and live FPS / status HUD
- Save drawings as PNG images and export contours to a 3D viewer

## Technologies Used
- Python
- OpenCV
- MediaPipe (`0.10.21`)
- NumPy

## Requirements
- Python 3.11 or 3.12 (NOT 3.14 — `mediapipe` is incompatible with Python 3.14)
- Webcam

## Setup (Windows)

Create a virtual environment with Python 3.11 (or 3.12), activate it, and install the dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

With the virtual environment activated:

```powershell
python air_canvas.py
```

Or run directly without activating:

```powershell
.venv\Scripts\python.exe air_canvas.py
```

## UI & Gestures
- **Floating Toolbar**: Compact `520x70` dark-glass pill bar (`DRAW`, `ERASE`, `SPRAY`, `CRAYON`, `COLOR`, `SIZE`, `SAVE`) with hover highlight and cyan active indicator.
- **Color Swatches & Size Slider**: Clickable 8-color swatch strip (bottom-right) and horizontal brush-size bar (`2–40 px`) below the toolbar when `SIZE` is toggled.
- **Status HUD**: Bottom-left pill showing active tool, gesture state, brush size, color dot, zoom level, and FPS (`cv2.getTickCount`).
- **One-Euro Smoothing**: Uses a One-Euro filter blended with a 5-point weighted history plus 3-frame gesture debouncing to eliminate jitter and flicker while keeping strokes responsive.
- **Rotation-Invariant Gestures** (computed via wrist-relative `MCP-PIP-TIP` vector angles in `RunningMode.VIDEO`):
  - **Index finger up only** → `DRAW` with the active tool (or drag the `SIZE` slider when open)
  - **Index + middle fingers up** → `SELECT` (hover toolbar pills & color swatches; drawing paused)
  - **Thumb + index pinch (`< 30 px`) while in `SELECT`** → `CLICK` / activate the hovered pill or color swatch
  - **Index + middle + ring fingers up** → `ZOOM` (pinch thumb-index distance to zoom `0.6x`–`2.5x`)
  - **All 5 fingers up (open palm)** → `PAUSE` (lift pen)

## Keyboard Shortcuts
- `R`: Reset canvas, zoom, and active tool
- `3`: Extract the drawing's contour to `points.json` and open the 3D viewer
- `Q`: Quit

## Save & 3D Viewer
Select **SAVE** in the toolbar to save your drawing as `aircanvas_<n>.png` and open the modern dark save card with clickable pills:
- **Convert to 3D (`3`)**: Extract contour points into `points.json` and open `http://localhost:8000/viewer.html`
- **Quit (`Q`)**: Exit the app
- **`Esc` / `C`**: Close the card and keep drawing

*(The 3D viewer requires internet access to load Three.js from `esm.sh`.)*

## Troubleshooting
- **`OSError: [WinError 4551] An Application Control policy has blocked this file`** (Windows Smart App Control blocking MediaPipe's DLL): downgrade to the pinned compatible release:
  ```powershell
  pip install mediapipe==0.10.21
  ```
- **Webcam fails to open**: verify camera permissions in Windows Settings and close other apps using the camera.

## Author

Abhijeet Pirankar
