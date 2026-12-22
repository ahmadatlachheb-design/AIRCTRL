"""MediaPipe hand tracking wrapper with OpenCV visualization helpers."""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from src import config

Point = Tuple[int, int]

# Standard 21-landmark MediaPipe hand skeleton connections
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm
)


@dataclass
class HandDetection:
    """Structured result for a single detected hand."""

    landmarks: List[Point]
    handedness: str
    fingers_up: Dict[str, bool]


def ensure_hand_model(model_path: Path = config.HAND_MODEL_PATH) -> Path:
    """Ensure the MediaPipe HandLandmarker task model exists locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(config.HAND_MODEL_URL, str(model_path))
    except Exception as exc:
        raise FileNotFoundError(
            f"MediaPipe model not found at {model_path} and automatic download failed: {exc}\n"
            f"Download manually from:\n  {config.HAND_MODEL_URL}\n"
            f"and place it at:\n  {model_path}"
        ) from exc
    return model_path


class HandTracker:
    """Single-hand tracker supporting both MediaPipe Tasks API and legacy Solutions API."""

    def __init__(
        self,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        min_presence_confidence: float = config.MIN_PRESENCE_CONFIDENCE,
        model_path: Path = config.HAND_MODEL_PATH,
    ) -> None:
        self._use_tasks_api: bool = False
        self._hands_solution = None
        self._landmarker = None
        self._start_time_ns: int = time.monotonic_ns()
        self._last_timestamp_ms: int = -1

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._hands_solution = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=0,  # Lightweight model for 8 GB laptops
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            resolved_model = ensure_hand_model(model_path)
            base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._use_tasks_api = True

    @staticmethod
    def distance(p1: Point, p2: Point) -> float:
        """Return Euclidean pixel distance between two 2D points."""
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    @staticmethod
    def get_fingers_up(landmarks: List[Point], handedness: str = "Right") -> Dict[str, bool]:
        """Determine which fingers are extended from 21 pixel landmarks.

        The thumb uses a palm-width geometric check (tip farther from pinky MCP
        than IP joint) so it works reliably on mirrored webcam feeds.
        """
        if len(landmarks) < 21:
            return {
                "thumb": False,
                "index": False,
                "middle": False,
                "ring": False,
                "pinky": False,
            }

        pinky_mcp = landmarks[17]
        thumb_tip_dist = HandTracker.distance(landmarks[4], pinky_mcp)
        thumb_ip_dist = HandTracker.distance(landmarks[3], pinky_mcp)
        thumb_up = thumb_tip_dist > (thumb_ip_dist * 1.12)

        # Ignore unused handedness warning while keeping signature explicit
        _ = handedness

        return {
            "thumb": thumb_up,
            "index": landmarks[8][1] < landmarks[6][1],
            "middle": landmarks[12][1] < landmarks[10][1],
            "ring": landmarks[16][1] < landmarks[14][1],
            "pinky": landmarks[20][1] < landmarks[18][1],
        }

    def detect(self, frame_bgr: np.ndarray) -> Optional[HandDetection]:
        """Run single-hand detection on a mirrored BGR OpenCV frame."""
        height, width = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        raw_landmarks = None
        handedness = "Right"

        if self._use_tasks_api:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            elapsed_ms = (time.monotonic_ns() - self._start_time_ns) // 1_000_000
            timestamp_ms = max(self._last_timestamp_ms + 1, int(elapsed_ms))
            self._last_timestamp_ms = timestamp_ms

            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.hand_landmarks:
                raw_landmarks = result.hand_landmarks[0]
                if result.handedness and result.handedness[0]:
                    handedness = result.handedness[0][0].category_name
        else:
            rgb_frame.flags.writeable = False
            result = self._hands_solution.process(rgb_frame)
            if result.multi_hand_landmarks:
                raw_landmarks = result.multi_hand_landmarks[0].landmark
                if result.multi_handedness:
                    handedness = result.multi_handedness[0].classification[0].label

        if not raw_landmarks:
            return None

        pixel_landmarks: List[Point] = [
            (
                max(0, min(width - 1, int(lm.x * width))),
                max(0, min(height - 1, int(lm.y * height))),
            )
            for lm in raw_landmarks
        ]
        fingers_up = self.get_fingers_up(pixel_landmarks, handedness)
        return HandDetection(
            landmarks=pixel_landmarks,
            handedness=handedness,
            fingers_up=fingers_up,
        )

    @staticmethod
    def draw_roi(
        frame_bgr: np.ndarray,
        margin_x: int = config.ROI_MARGIN_X,
        margin_top: int = config.ROI_MARGIN_TOP,
        margin_bottom: int = config.ROI_MARGIN_BOTTOM,
        paused: bool = False,
    ) -> None:
        """Draw the active cursor-mapping ROI box on the frame."""
        h, w = frame_bgr.shape[:2]
        x1, y1 = margin_x, margin_top
        x2, y2 = w - margin_x, h - margin_bottom
        color = (0, 165, 255) if paused else (238, 211, 34)  # BGR: amber or cyan

        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

        # Crisp corner brackets
        corner = 18
        thick = 2
        for (cx, cy, dx, dy) in (
            (x1, y1, corner, corner),
            (x2, y1, -corner, corner),
            (x1, y2, corner, -corner),
            (x2, y2, -corner, -corner),
        ):
            cv2.line(frame_bgr, (cx, cy), (cx + dx, cy), color, thick, cv2.LINE_AA)
            cv2.line(frame_bgr, (cx, cy), (cx, cy + dy), color, thick, cv2.LINE_AA)

    @staticmethod
    def draw_landmarks(
        frame_bgr: np.ndarray,
        detection: HandDetection,
        accent_bgr: Tuple[int, int, int] = (129, 185, 16),
    ) -> None:
        """Draw hand skeleton connections and fingertip highlights using OpenCV."""
        pts = detection.landmarks
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame_bgr,
                pts[start_idx],
                pts[end_idx],
                (210, 220, 230),
                2,
                cv2.LINE_AA,
            )

        for idx, pt in enumerate(pts):
            if idx in (4, 8, 12):  # Thumb, index, middle tips used for gestures
                cv2.circle(frame_bgr, pt, 7, accent_bgr, -1, cv2.LINE_AA)
                cv2.circle(frame_bgr, pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame_bgr, pt, 3, (238, 211, 34), -1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe detector resources safely."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._hands_solution is not None:
            self._hands_solution.close()
            self._hands_solution = None
