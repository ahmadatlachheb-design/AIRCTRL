"""PyAutoGUI wrapper with ROI mapping, EMA smoothing, cooldowns, and failsafe."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import pyautogui

from src import config


class MouseController:
    """Thread-safe mouse controller translating ROI coordinates to screen actions."""

    def __init__(
        self,
        smoothing_alpha: float = config.EMA_ALPHA,
        sensitivity: float = config.CURSOR_SENSITIVITY,
        margin_x: int = config.ROI_MARGIN_X,
        margin_top: int = config.ROI_MARGIN_TOP,
        margin_bottom: int = config.ROI_MARGIN_BOTTOM,
        click_cooldown: float = config.CLICK_COOLDOWN_SEC,
        right_click_cooldown: float = config.RIGHT_CLICK_COOLDOWN_SEC,
        dead_zone_px: float = config.DEAD_ZONE_PX,
    ) -> None:
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = True

        self._lock = threading.Lock()
        self.screen_w, self.screen_h = pyautogui.size()

        self._smoothing_alpha = self._clamp(
            smoothing_alpha, config.EMA_ALPHA_MIN, config.EMA_ALPHA_MAX
        )
        self._sensitivity = self._clamp(
            sensitivity, config.SENSITIVITY_MIN, config.SENSITIVITY_MAX
        )
        self._margin_x = margin_x
        self._margin_top = margin_top
        self._margin_bottom = margin_bottom
        self._click_cooldown = click_cooldown
        self._right_click_cooldown = right_click_cooldown
        self._dead_zone_px = dead_zone_px

        self._paused: bool = False
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self._last_left_click: float = 0.0
        self._last_right_click: float = 0.0
        self._last_notice: str = ""

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def smoothing_alpha(self) -> float:
        with self._lock:
            return self._smoothing_alpha

    @property
    def sensitivity(self) -> float:
        with self._lock:
            return self._sensitivity

    def set_smoothing_alpha(self, alpha: float) -> None:
        """Update EMA smoothing alpha live (lower = smoother, higher = snappier)."""
        with self._lock:
            self._smoothing_alpha = self._clamp(
                float(alpha), config.EMA_ALPHA_MIN, config.EMA_ALPHA_MAX
            )

    def set_sensitivity(self, sensitivity: float) -> None:
        """Update ROI-to-screen sensitivity multiplier live."""
        with self._lock:
            self._sensitivity = self._clamp(
                float(sensitivity), config.SENSITIVITY_MIN, config.SENSITIVITY_MAX
            )

    def set_paused(self, paused: bool) -> None:
        """Set pause state explicitly and reset smoothing anchor."""
        with self._lock:
            self._paused = bool(paused)
            if self._paused:
                self._smooth_x = None
                self._smooth_y = None

    def toggle_pause(self) -> bool:
        """Toggle paused state and return the new value."""
        with self._lock:
            self._paused = not self._paused
            self._smooth_x = None
            self._smooth_y = None
            return self._paused

    def reset_smoothing(self) -> None:
        """Reset EMA anchor so the cursor does not streak after hand re-entry."""
        with self._lock:
            self._smooth_x = None
            self._smooth_y = None

    def pop_notice(self) -> str:
        """Consume any one-shot safety notice (e.g. FailSafe triggered)."""
        with self._lock:
            notice = self._last_notice
            self._last_notice = ""
            return notice

    def _handle_failsafe(self) -> None:
        """Pause safely when PyAutoGUI's corner failsafe is triggered."""
        with self._lock:
            self._paused = True
            self._smooth_x = None
            self._smooth_y = None
            self._last_notice = "PyAutoGUI FailSafe triggered — Air Mouse paused."

    def map_to_screen(
        self, x: int, y: int, frame_w: int, frame_h: int
    ) -> Tuple[float, float]:
        """Map a point inside the camera ROI onto safe screen coordinates."""
        roi_left = self._margin_x
        roi_right = max(roi_left + 1, frame_w - self._margin_x)
        roi_top = self._margin_top
        roi_bottom = max(roi_top + 1, frame_h - self._margin_bottom)

        nx = (x - roi_left) / float(roi_right - roi_left)
        ny = (y - roi_top) / float(roi_bottom - roi_top)

        with self._lock:
            sens = self._sensitivity

        # Scale around center so increasing sensitivity expands reachable margin
        nx = 0.5 + (nx - 0.5) * sens
        ny = 0.5 + (ny - 0.5) * sens

        nx = self._clamp(nx, 0.0, 1.0)
        ny = self._clamp(ny, 0.0, 1.0)

        margin = config.SCREEN_SAFE_MARGIN_PX
        sx = self._clamp(nx * self.screen_w, margin, self.screen_w - 1 - margin)
        sy = self._clamp(ny * self.screen_h, margin, self.screen_h - 1 - margin)
        return sx, sy

    def move_cursor(self, x: int, y: int, frame_w: int, frame_h: int) -> None:
        """Move the OS cursor to the smoothed screen coordinate mapped from (x, y)."""
        if self.is_paused:
            return

        target_x, target_y = self.map_to_screen(x, y, frame_w, frame_h)

        with self._lock:
            alpha = self._smoothing_alpha
            if self._smooth_x is None or self._smooth_y is None:
                self._smooth_x = target_x
                self._smooth_y = target_y
            else:
                new_x = alpha * target_x + (1.0 - alpha) * self._smooth_x
                new_y = alpha * target_y + (1.0 - alpha) * self._smooth_y
                dx = abs(new_x - self._smooth_x)
                dy = abs(new_y - self._smooth_y)
                if dx < self._dead_zone_px and dy < self._dead_zone_px:
                    return
                self._smooth_x = new_x
                self._smooth_y = new_y

            move_x = int(round(self._smooth_x))
            move_y = int(round(self._smooth_y))

        try:
            pyautogui.moveTo(move_x, move_y, _pause=False)
        except pyautogui.FailSafeException:
            self._handle_failsafe()

    def left_click(self) -> bool:
        """Perform a left click if active and outside cooldown."""
        now = time.monotonic()
        with self._lock:
            if self._paused or (now - self._last_left_click) < self._click_cooldown:
                return False
            self._last_left_click = now

        try:
            pyautogui.click(button="left", _pause=False)
            return True
        except pyautogui.FailSafeException:
            self._handle_failsafe()
            return False

    def right_click(self) -> bool:
        """Perform a right click if active and outside cooldown."""
        now = time.monotonic()
        with self._lock:
            if self._paused or (now - self._last_right_click) < self._right_click_cooldown:
                return False
            self._last_right_click = now

        try:
            pyautogui.click(button="right", _pause=False)
            return True
        except pyautogui.FailSafeException:
            self._handle_failsafe()
            return False

    def scroll(self, delta: int) -> None:
        """Scroll vertically by ``delta`` ticks (positive = up, negative = down)."""
        if delta == 0 or self.is_paused:
            return

        try:
            pyautogui.scroll(int(delta), _pause=False)
        except pyautogui.FailSafeException:
            self._handle_failsafe()
