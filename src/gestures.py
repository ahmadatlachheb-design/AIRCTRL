"""Gesture recognition engine with click cooldowns and pinch hysteresis."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from src import config

Point = Tuple[int, int]


class GestureState(str, Enum):
    """High-level discrete gesture states reported to the controller and UI."""

    IDLE = "IDLE"
    MOVE = "MOVE"
    LEFT_CLICK = "LEFT_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    SCROLL = "SCROLL"


@dataclass
class GestureResult:
    """Output produced by the gesture engine for a single video frame."""

    state: GestureState
    cursor_pos: Optional[Point] = None
    trigger_left_click: bool = False
    trigger_right_click: bool = False
    scroll_delta: int = 0


class GestureRecognizer:
    """Classifies hand landmarks into air-mouse gestures with anti-jitter guards.

    Gesture mapping:
    - Index finger up only     : MOVE cursor
    - Thumb + Index pinch      : LEFT_CLICK (once per pinch with hysteresis)
    - Index + Middle pinched   : RIGHT_CLICK (once per pinch with hysteresis)
    - Index + Middle up apart  : SCROLL vertically using hand movement
    """

    def __init__(
        self,
        left_pinch_threshold: float = config.LEFT_PINCH_THRESHOLD,
        left_pinch_release: float = config.LEFT_PINCH_RELEASE_THRESHOLD,
        right_pinch_threshold: float = config.RIGHT_PINCH_THRESHOLD,
        right_pinch_release: float = config.RIGHT_PINCH_RELEASE_THRESHOLD,
        click_cooldown: float = config.CLICK_COOLDOWN_SEC,
        right_click_cooldown: float = config.RIGHT_CLICK_COOLDOWN_SEC,
        scroll_sensitivity: float = config.SCROLL_SENSITIVITY,
        scroll_dead_zone: float = config.SCROLL_DEAD_ZONE_PX,
        scroll_cooldown: float = config.SCROLL_COOLDOWN_SEC,
        scroll_max_step: int = config.SCROLL_MAX_STEP,
    ) -> None:
        self.left_pinch_threshold = left_pinch_threshold
        self.left_pinch_release = max(left_pinch_release, left_pinch_threshold + 6.0)
        self.right_pinch_threshold = right_pinch_threshold
        self.right_pinch_release = max(right_pinch_release, right_pinch_threshold + 6.0)

        self.click_cooldown = click_cooldown
        self.right_click_cooldown = right_click_cooldown

        self.scroll_sensitivity = scroll_sensitivity
        self.scroll_dead_zone = scroll_dead_zone
        self.scroll_cooldown = scroll_cooldown
        self.scroll_max_step = scroll_max_step

        self._last_left_click: float = 0.0
        self._last_right_click: float = 0.0
        self._last_scroll_time: float = 0.0

        self._left_pinched: bool = False
        self._right_pinched: bool = False
        self._last_scroll_y: Optional[float] = None

    def reset(self) -> None:
        """Clear transient gesture anchors (call when hand leaves view, pauses, or stops)."""
        self._last_scroll_y = None
        self._left_pinched = False
        self._right_pinched = False

    def set_scroll_sensitivity(self, value: float) -> None:
        """Update scroll sensitivity multiplier live from the UI."""
        self.scroll_sensitivity = max(
            config.SCROLL_SENSITIVITY_MIN,
            min(config.SCROLL_SENSITIVITY_MAX, float(value)),
        )

    def recognize(
        self,
        landmarks: Optional[List[Point]],
        fingers_up: Optional[Dict[str, bool]],
        thumb_index_dist: Optional[float],
        index_middle_dist: Optional[float],
        now: Optional[float] = None,
    ) -> GestureResult:
        """Evaluate the current hand pose and return the resulting gesture action."""
        timestamp = time.monotonic() if now is None else now

        if not landmarks or not fingers_up or len(landmarks) < 21:
            self.reset()
            return GestureResult(state=GestureState.IDLE)

        index_up = fingers_up["index"]
        middle_up = fingers_up["middle"]
        ring_up = fingers_up["ring"]
        pinky_up = fingers_up["pinky"]

        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        # 1. Hysteresis updates for pinch latches
        if thumb_index_dist is not None and thumb_index_dist > self.left_pinch_release:
            self._left_pinched = False
        if index_middle_dist is not None and index_middle_dist > self.right_pinch_release:
            self._right_pinched = False

        # 2. RIGHT_CLICK: Index + Middle up and pinched together (ring & pinky down)
        two_fingers_pose = index_up and middle_up and not ring_up and not pinky_up
        if two_fingers_pose and index_middle_dist is not None:
            is_right_pinch = index_middle_dist < self.right_pinch_threshold
            if is_right_pinch or self._right_pinched:
                self._last_scroll_y = None
                trigger_right = False
                if (
                    is_right_pinch
                    and not self._right_pinched
                    and (timestamp - self._last_right_click) >= self.right_click_cooldown
                ):
                    trigger_right = True
                    self._right_pinched = True
                    self._last_right_click = timestamp

                return GestureResult(
                    state=GestureState.RIGHT_CLICK,
                    trigger_right_click=trigger_right,
                )

            # 3. SCROLL: Index + Middle up and separated
            scroll_anchor_y = (index_tip[1] + middle_tip[1]) / 2.0
            scroll_delta = 0
            if self._last_scroll_y is not None:
                dy = self._last_scroll_y - scroll_anchor_y  # Move hand up => positive scroll
                if (
                    abs(dy) >= self.scroll_dead_zone
                    and (timestamp - self._last_scroll_time) >= self.scroll_cooldown
                ):
                    raw_step = int(round(dy * self.scroll_sensitivity))
                    if raw_step != 0:
                        scroll_delta = max(
                            -self.scroll_max_step,
                            min(self.scroll_max_step, raw_step),
                        )
                        self._last_scroll_time = timestamp
                        self._last_scroll_y = scroll_anchor_y
            else:
                self._last_scroll_y = scroll_anchor_y

            return GestureResult(
                state=GestureState.SCROLL,
                scroll_delta=scroll_delta,
            )

        # Leaving two-finger pose resets scroll anchor
        self._last_scroll_y = None

        # 4. LEFT_CLICK: Thumb tip + Index tip pinch (while not in two-finger right-click pose)
        if thumb_index_dist is not None:
            is_left_pinch = thumb_index_dist < self.left_pinch_threshold
            if is_left_pinch or self._left_pinched:
                trigger_left = False
                if (
                    is_left_pinch
                    and not self._left_pinched
                    and (timestamp - self._last_left_click) >= self.click_cooldown
                ):
                    trigger_left = True
                    self._left_pinched = True
                    self._last_left_click = timestamp

                return GestureResult(
                    state=GestureState.LEFT_CLICK,
                    cursor_pos=index_tip,
                    trigger_left_click=trigger_left,
                )

        # 5. MOVE: Index finger up only (middle, ring, pinky down)
        if index_up and not middle_up and not ring_up and not pinky_up:
            return GestureResult(
                state=GestureState.MOVE,
                cursor_pos=index_tip,
            )

        return GestureResult(state=GestureState.IDLE)
