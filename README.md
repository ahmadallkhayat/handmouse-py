# HandMouse.PY — Gesture-Controlled Virtual Mouse

HandMouse.PY is a Python application that uses a webcam to track hand gestures in real-time, mapping them to system mouse movements, clicks, scrolls, and drag-and-drop operations. It is built using MediaPipe Hand Landmarker tracking, OpenCV, PyAutoGUI, and features a local GUI settings panel.

---

## 🛠️ Features

* **Advanced Hand Tracking:** Tracks hand coordinates stably via MediaPipe's hand landmarker model.
* **Complex Gestures & Actions:**
  * **Cursor Movement:** Tracks palm center (more stable than index finger tracking).
  * **Left Click:** Pinch index finger + thumb (with minimum hold timing).
  * **Double Click:** Double pinch in quick succession.
  * **Right Click:** Pinch ring finger + thumb.
  * **Drag & Drop:** Pinch and move.
  * **Scrolling:** Show peace sign (index + middle finger up) and move hand up/down.
* **Tunable Configuration:**
  * Adjust cursor sensitivity and dynamic smoothing (speed-based responsiveness).
  * Custom movement zone scaling (limits the area of the camera frame mapped to the screen edges).
* **Interactive Settings Panel:** Press keys at runtime to toggle settings, view performance, and tweak parameters.
* **Filters & HD Mode:**
  * Image preprocessing filters (CLAHE, Bilateral filtering, Background Subtraction).
  * HD Mode (640x480) for accuracy vs SD Mode (320x240) for speed.

---

## 🎹 Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `M` | Toggle virtual mouse control On/Off |
| `H` | Toggle HD Mode (640x480) vs SD Mode |
| `C` | Toggle runtime settings panel (sliders) |
| `F` | Cycle image preprocessing filter |
| `W` | Cycle OpenCV window size scale |
| `[` / `]` | Adjust cursor movement zone |
| `-` / `+` | Adjust mouse cursor sensitivity |
| `S` | Capture screenshot |

---

## 🚀 Getting Started

### Prerequisites

You need Python 3.9+ and a working webcam.

### Installation

1. Navigate to the project directory:
   ```bash
   cd HandMouse.PY
   ```
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install required packages:
   ```bash
   pip install opencv-python mediapipe pyautogui
   ```

### Running the App

Run the launcher script:
```bash
python run.py
```

---

## 🛡️ License

All rights reserved — HandMouse.PY © 2026.
