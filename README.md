# Air Canvas

Air Canvas is a modern light-theme desktop drawing app built with **PyQt6**, **OpenCV**, and **MediaPipe**. Draw in the air using real-time multi-finger hand tracking, or sketch directly with your mouse and keyboard.

## UI Overview
- **Top header bar**: Feather icon & **Air Canvas** title on the left; quick chips on the right for **Mouse Mode**, **Save PNG**, **3D View**, and **Help (`H`)**.
- **Left vertical tool rail**: Stacked icon + label buttons — **Select**, **Draw**, **Shape** (click again to cycle Rectangle / Circle / Line), **Text**, **Eraser**, **Clear**, plus side-by-side **Undo** and **Redo** at the bottom. Active tool highlights in soft blue (`#DBEAFE`).
- **Center canvas card**: Crisp rounded white canvas (switchable to Dark `#0F172A`) with optional subtle grid, showing the **"Draw in the Air"** hand placeholder when idle, smooth anti-aliased strokes, fingertip cursor ring, and a compact corner webcam preview with translucent 21-landmark hand skeleton while drawing.
- **Right settings panel**:
  - **Brush Settings** card: circular color swatches (Blue, Red, Green, Yellow, Black, plus custom `+` picker) and horizontal size slider (`2–40 px`) with live value badge.
  - **Canvas** card: **Background** selector (`White` / `Dark`) and **Grid** checkbox.
  - Full-width primary blue CTA button (**▶ Start Drawing** / **⏸ Stop Drawing**).
- **Bottom status bar**: Live green/red dot with **Camera Connected / Not Connected**, active tool/mode/zoom/FPS, and **Air Canvas v1.0**.

## Technologies Used
- Python 3.11 / 3.12
- PyQt6
- OpenCV
- MediaPipe (`0.10.21`)
- NumPy

## Requirements
- Python 3.11 or 3.12 (NOT 3.14 — `mediapipe` is incompatible with Python 3.14)
- Webcam (optional for mouse-only drawing)

## Setup (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
.venv\Scripts\python.exe air_canvas.py
```

## Controls

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `D` | Draw tool |
| `E` | Eraser tool |
| `S` | Spray tool |
| `C` | Crayon tool |
| `B` | Cycle preset drawing colors |
| `+` / `-` | Increase / decrease brush size (`2–40 px`) |
| `Z` / `X` | Zoom in / out (`0.6x`–`2.5x`) |
| `U` / `Ctrl+Z` | Undo |
| `Y` / `Ctrl+Y` | Redo |
| `P` | Save PNG (`aircanvas_<n>.png`) |
| `3` | Extract drawing contour to `points.json` and open 3D viewer |
| `M` | Toggle Mouse Mode ON / OFF |
| `H` | Open Help dialog |
| `Q` / `Esc` | Quit |

### Mouse Mode
Enabled by default (toggle with **`M`** or the header chip). Drag on the canvas to draw, click **Shape** to place rectangles/circles/lines (click **Shape** again to cycle), click **Text** then click the canvas to insert text, and use the side-panel widgets to customize color, brush size, background, and grid.

### Finger Gestures
Click **▶ Start Drawing** to activate hand tracking in the background camera thread (`RunningMode.VIDEO`, `0.6` confidence, 10-frame landmark persistence, One-Euro + 5-point weighted smoothing, 3-frame gesture debounce). Finger states use vector math (`MCP→PIP` vs `PIP→TIP` angle `< 45°` and tip above pip):
- **Index finger up only** → `DRAW` with the active tool
- **Index + middle fingers up** → `SELECT` (lift pen / hover)
- **Thumb + index pinch (`< 35 px`, normalized)** → `CLICK` highlight
- **Index + middle + ring fingers up** → `ZOOM` (pinch distance `0.6x`–`2.5x`)
- **Open palm (all 5 fingers up)** → `PAUSE` (lift pen)
- **Fist (all fingers down)** → `IDLE`

## Save & 3D Viewer
Click **Save PNG** (or press **`P`**) to export `aircanvas_<n>.png`. Press **`3`** (or click **3D View**) to export contour points to `points.json` and launch `http://localhost:8000/viewer.html`. *(Requires internet access to load Three.js from `esm.sh`.)*

## Troubleshooting
- **`OSError: [WinError 4551] An Application Control policy has blocked this file`** (Windows Smart App Control blocking MediaPipe's DLL):
  ```powershell
  pip install mediapipe==0.10.21
  ```
- **Window freeze on minimize / maximize / resize**: The PyQt6 shell runs webcam capture and MediaPipe in a dedicated background `QThread` capped at ~30 FPS and automatically pauses updates while minimized.
- **Camera not detected**: Check *Windows Settings → Privacy & security → Camera*, close other apps using the webcam, or continue drawing in **Mouse Mode**.

## Author

Abhijeet Pirankar
