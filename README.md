# AIRCTRL — Touchless AI Air Mouse

AIRCTRL is a lightweight, real-time touchless Air Mouse desktop application built with Python, OpenCV, MediaPipe, PyAutoGUI, and CustomTkinter. It is tuned for standard webcams (`640×480`) on Windows laptops with **8 GB RAM**.

## Features
- **Single-hand real-time tracking** via MediaPipe (automatically uses the modern `HandLandmarker` Tasks API on MediaPipe 0.10.30+, with fallback support for legacy `mp.solutions.hands`).
- **Low-jitter cursor control** using an active ROI box, EMA smoothing, and a micro-movement dead zone.
- **Anti-false-positive gestures** with click cooldown timers and pinch release hysteresis.
- **Responsive dark-mode dashboard** with decoupled computer vision threading, live FPS counter, status/gesture badges, and real-time sensitivity/smoothing/scroll sliders.
- **Built-in safety**: `pyautogui.FAILSAFE = True` (slam your real mouse into a screen corner to pause immediately), `pyautogui.PAUSE = 0`, and graceful webcam/thread shutdown on exit.

## Project Structure
```text
AIRCTRL/
├── .venv/               # Local virtual environment
├── .gitignore
├── requirements.txt
├── README.md
├── main.py              # Entry point
├── models/              # MediaPipe hand_landmarker.task (auto-downloaded)
└── src/
    ├── __init__.py
    ├── config.py        # Centralized constants & theme colors
    ├── tracker.py       # HandTracker (MediaPipe wrapper + OpenCV rendering)
    ├── gestures.py      # GestureRecognizer state machine
    ├── controller.py    # MouseController (PyAutoGUI + EMA smoothing)
    └── app.py           # CustomTkinter desktop dashboard
```

## Setup (Windows PowerShell)
If setting up from scratch:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Launch
```powershell
.\.venv\Scripts\python.exe main.py
```

## Gesture Guide
| Gesture | Action | Notes |
| --- | --- | --- |
| **Index finger up only** | Move cursor | Maps your fingertip inside the ROI rectangle to your screen |
| **Thumb + Index pinch** | Left click | Fires once per pinch (release hysteresis + cooldown) |
| **Index + Middle up & pinched** | Right click | Fires once per pinch (release hysteresis + cooldown) |
| **Index + Middle up & apart** | Vertical scroll | Move hand up to scroll up, down to scroll down |
| **Closed fist held ~1 s** | Pause / Resume | Toggles tracking safely without freezing the UI |

## Troubleshooting
- **Webcam unavailable or in use:** Close Zoom, Teams, Camera, or browser tabs using the webcam, then click **Start Air Mouse** again. Check Windows **Settings → Privacy & security → Camera**.
- **Cursor feels too jittery:** Lower the **Smoothing (EMA α)** slider (e.g., `0.15`–`0.22`).
- **Hard to reach screen corners:** Increase the **Sensitivity** slider (e.g., `1.25`–`1.45`) or adjust `ROI_MARGIN_*` in `src/config.py`.
- **Clicks trigger too easily / not easily enough:** Tune `LEFT_PINCH_THRESHOLD` and `RIGHT_PINCH_THRESHOLD` in `src/config.py` (keep release thresholds ~12–14 px higher than pinch thresholds).
- **Emergency stop:** Move your physical mouse rapidly into any screen corner to trigger PyAutoGUI's failsafe, which pauses AIRCTRL immediately.
- **Model file missing offline:** Download `hand_landmarker.task` from Google's MediaPipe storage URL listed in `src/config.py` and place it at `models/hand_landmarker.task`.
