# Air Canvas

Air Canvas is a virtual drawing application built using Python, OpenCV, and MediaPipe.

## Features
- Draw in the air using real-time multi-finger hand tracking **or** draw with mouse + keyboard shortcuts
- Compact dark-glass floating toolbar with hover highlights and `44x44+` hitboxes
- Multiple drawing tools: Draw, Eraser, Spray, Crayon
- 8-color swatch bar with selectable hitboxes and horizontal brush-size slider (`2–40 px`)
- Pinch-to-zoom canvas (`0.6x`–`2.5x`), live FPS / mode HUD, and toggleable help overlay (`H`)
- Non-blocking resizable window (`WINDOW_NORMAL`, capped to 30 FPS) with in-window save card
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

## Controls

### Keyboard Shortcuts (Always Active)

| Key | Action |
| --- | --- |
| `D` | Draw tool |
| `E` | Eraser tool |
| `S` | Spray tool |
| `C` | Crayon tool |
| `B` | Cycle through the 8 drawing colors |
| `+` / `-` | Increase / decrease brush size (`2–40 px`) |
| `Z` / `X` | Zoom in / out (`0.6x`–`2.5x`) |
| `P` | Save PNG (opens in-window save card) |
| `3` | Extract drawing contour to `points.json` and open 3D viewer |
| `R` | Reset canvas, zoom, and active tool |
| `M` | Toggle Mouse Mode ON / OFF |
| `H` | Toggle Help overlay |
| `Q` / `Esc` | Quit |

### Mouse Mode
Press **`M`** to toggle Mouse Mode (shown in the top-right badge and bottom-left HUD). When Mouse Mode is ON — or whenever no hand is detected — you can control the entire app with the mouse:
- **Left click & drag on canvas**: Draw with the active tool, color, and brush size
- **Click any toolbar pill**: Select `DRAW`, `ERASE`, `SPRAY`, `CRAYON`, `COLOR`, toggle `SIZE` slider, or `SAVE`
- **Click a color circle**: Pick the drawing color
- **Click & drag the size slider knob**: Adjust brush size (`2–40 px`)

### Finger Gestures
Tracking runs in MediaPipe `RunningMode.VIDEO` with monotonic timestamps, `0.6` detection/presence/tracking confidence, 10-frame landmark persistence, One-Euro + 5-point weighted smoothing, and 3-frame gesture debouncing. Finger extension uses the vector angle between `MCP→PIP` and `PIP→TIP` (`< 45°` and tip above pip).

- **Index finger up only** → `DRAW` with the active tool (or drag the `SIZE` slider when open)
- **Index + middle fingers up** → `SELECT` (hover toolbar pills & color swatches; drawing paused)
- **Thumb + index pinch (`< 35 px`, normalized)** → `CLICK` / activate the hovered pill or swatch
- **Index + middle + ring fingers up** → `ZOOM` (pinch thumb-index distance to zoom `0.6x`–`2.5x`)
- **All 5 fingers up (open palm)** → `PAUSE` (lift pen)
- **Fist (all fingers down)** → `IDLE`

## Save & 3D Viewer
Select **SAVE** in the toolbar (or press **`P`**) to save `aircanvas_<n>.png` and display the in-window dark save card:
- **Convert to 3D (`3`)**: Extract contour points into `points.json` and open `http://localhost:8000/viewer.html`
- **Quit (`Q`)**: Exit the app
- **`C`**: Dismiss the card and continue drawing

*(The 3D viewer requires internet access to load Three.js from `esm.sh`.)*

## Troubleshooting
- **`OSError: [WinError 4551] An Application Control policy has blocked this file`** (Windows Smart App Control blocking MediaPipe's DLL): downgrade to the pinned compatible release:
  ```powershell
  pip install mediapipe==0.10.21
  ```
- **Window freeze on minimize / maximize / resize**: The app now uses a single persistent `WINDOW_NORMAL` window (`1280×720`), keeps `cv2.waitKey(1)` pumping every iteration, skips processing while minimized, caps the loop to ~30 FPS, and renders the save card inside the main window instead of opening/destroying extra windows. If OpenCV still stalls on a specific GPU/driver, press `Q` or close via the window `X` button.
- **Camera not detected (`VideoCapture(0)` failed)**: Check Windows camera privacy permissions (*Settings → Privacy & security → Camera*), ensure no other app (Zoom/Teams/browser) holds the webcam, and reconnect USB cameras if external.

## Author

Abhijeet Pirankar
