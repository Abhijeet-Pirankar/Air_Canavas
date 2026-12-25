# Air Canvas

Air Canvas is a virtual drawing application built using Python, OpenCV, and MediaPipe.

## Features
- Draw in the air using real-time hand gesture tracking
- Multiple drawing tools: Draw, Eraser, Spray, Crayon
- Color palette and adjustable brush size slider
- Pinch-to-zoom canvas (`0.6x`–`2.5x`)
- Save drawings as PNG images and export contours to a 3D viewer

## Technologies Used
- Python
- OpenCV
- MediaPipe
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
.venv\Scripts\python air_canvas.py
```

## Gestures
- **Index finger up** (middle finger down): Draw with the active tool (`DRAW`, `ERASE`, `SPRAY`, `CRAYON`), or drag the vertical **SIZE** slider on the right edge when `SIZE` is selected
- **Index + middle fingers up** (ring finger down): Selection mode — hover over the top toolbar (`DRAW`, `ERASE`, `SPRAY`, `CRAYON`, `COLOR`, `SIZE`, `SAVE`) to switch tools, pick a color swatch when `COLOR` is active, or save your canvas
- **Index + middle + ring fingers up**: Zoom mode — change thumb-to-index pinch distance below the toolbar to zoom in/out (`0.6x`–`2.5x`)

## Keyboard Shortcuts
- `R`: Reset canvas, zoom, and active tool
- `3`: Extract the drawing's contour to `points.json` and open the 3D viewer
- `Q`: Quit

## Save & 3D Viewer
Select **SAVE** in the toolbar to save your drawing as `aircanvas_<n>.png`. On the save popup:
- Press **`3`** to extract contour points into `points.json` and launch the 3D viewer at `http://localhost:8000/viewer.html`
- Press **`Q`** to quit

*(The 3D viewer requires internet access to load Three.js from `esm.sh`.)*

## Author

Abhijeet Pirankar
