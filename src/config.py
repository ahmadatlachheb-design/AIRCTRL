"""Centralized configuration constants for AIRCTRL."""

from pathlib import Path

# Paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
HAND_MODEL_PATH: Path = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Camera settings (kept at 640x480 for low CPU/RAM usage on 8 GB laptops)
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CAMERA_FPS: int = 30

# Active Region of Interest (ROI) margins in pixels on a 640x480 frame
# Slightly larger bottom margin makes reaching the taskbar comfortable.
ROI_MARGIN_X: int = 90
ROI_MARGIN_TOP: int = 65
ROI_MARGIN_BOTTOM: int = 115

# MediaPipe hand tracking settings
MAX_NUM_HANDS: int = 1
MIN_DETECTION_CONFIDENCE: float = 0.7
MIN_TRACKING_CONFIDENCE: float = 0.6
MIN_PRESENCE_CONFIDENCE: float = 0.6

# Cursor mapping & EMA smoothing
# Lower alpha = smoother (more lag), higher alpha = faster (more jitter).
EMA_ALPHA: float = 0.25
EMA_ALPHA_MIN: float = 0.05
EMA_ALPHA_MAX: float = 0.80

CURSOR_SENSITIVITY: float = 1.15
SENSITIVITY_MIN: float = 0.50
SENSITIVITY_MAX: float = 2.00

DEAD_ZONE_PX: float = 2.0
SCREEN_SAFE_MARGIN_PX: int = 2

# Pinch thresholds (pixels on 640x480 frame) with release hysteresis
LEFT_PINCH_THRESHOLD: float = 34.0
LEFT_PINCH_RELEASE_THRESHOLD: float = 48.0

RIGHT_PINCH_THRESHOLD: float = 32.0
RIGHT_PINCH_RELEASE_THRESHOLD: float = 46.0

# Cooldowns & hold timers (seconds)
CLICK_COOLDOWN_SEC: float = 0.40
RIGHT_CLICK_COOLDOWN_SEC: float = 0.55
PAUSE_HOLD_SEC: float = 1.0
PAUSE_TOGGLE_COOLDOWN_SEC: float = 0.60

# Scroll settings
SCROLL_SENSITIVITY: float = 0.65
SCROLL_SENSITIVITY_MIN: float = 0.20
SCROLL_SENSITIVITY_MAX: float = 2.00
SCROLL_DEAD_ZONE_PX: float = 3.5
SCROLL_COOLDOWN_SEC: float = 0.025
SCROLL_MAX_STEP: int = 12

# UI / Theme settings
APP_TITLE: str = "AIRCTRL — Touchless Air Mouse"
WINDOW_WIDTH: int = 1020
WINDOW_HEIGHT: int = 620
UI_REFRESH_MS: int = 16  # ~60 Hz UI poll cap without blocking CV loop

COLOR_BG: str = "#0d1117"
COLOR_PANEL: str = "#161b22"
COLOR_CARD: str = "#1f2633"
COLOR_BORDER: str = "#30363d"
COLOR_TEXT: str = "#e6edf3"
COLOR_MUTED: str = "#8b949e"
COLOR_ACCENT: str = "#22d3ee"
COLOR_ACTIVE: str = "#10b981"
COLOR_PAUSED: str = "#f59e0b"
COLOR_ERROR: str = "#f43f5e"
COLOR_IDLE: str = "#64748b"
