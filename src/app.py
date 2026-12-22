"""CustomTkinter dark-themed desktop dashboard for AIRCTRL."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from src import config
from src.controller import MouseController
from src.gestures import GestureRecognizer, GestureResult, GestureState
from src.tracker import HandTracker


@dataclass
class FrameSnapshot:
    """Thread-safe snapshot passed from the CV worker thread to the GUI loop."""

    rgb_frame: Optional[np.ndarray] = None
    frame_seq: int = 0
    fps: float = 0.0
    gesture: GestureState = GestureState.IDLE
    paused: bool = False
    running: bool = False
    notice: str = ""
    error: str = ""


class AirCtrlApp(ctk.CTk):
    """Main desktop GUI coupling live camera preview with decoupled CV tracking."""

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title(config.APP_TITLE)
        self.geometry(f"{config.WINDOW_WIDTH}x{config.WINDOW_HEIGHT}")
        self.minsize(940, 560)
        self.configure(fg_color=config.COLOR_BG)

        self.controller = MouseController()
        self.recognizer = GestureRecognizer()

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._latest = FrameSnapshot()
        self._ui_after_id: Optional[str] = None
        self._is_closing = False

        self._placeholder_img = self._make_placeholder_image(
            "Camera Stopped",
            "Click 'Start Air Mouse' to begin touchless control",
        )
        self._ctk_feed_image = ctk.CTkImage(
            light_image=self._placeholder_img,
            dark_image=self._placeholder_img,
            size=(config.FRAME_WIDTH, config.FRAME_HEIGHT),
        )
        self._last_error_rendered: str = ""
        self._last_frame_seq: int = -1

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._schedule_ui_refresh()

    # ------------------------------------------------------------------ UI setup
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=310)
        self.grid_rowconfigure(0, weight=1)

        # Left column: Live video feed panel
        feed_panel = ctk.CTkFrame(
            self,
            fg_color=config.COLOR_PANEL,
            corner_radius=14,
            border_width=1,
            border_color=config.COLOR_BORDER,
        )
        feed_panel.grid(row=0, column=0, padx=(16, 10), pady=16, sticky="nsew")
        feed_panel.grid_columnconfigure(0, weight=1)
        feed_panel.grid_rowconfigure(1, weight=1)

        top_bar = ctk.CTkFrame(feed_panel, fg_color="transparent")
        top_bar.grid(row=0, column=0, padx=14, pady=(12, 8), sticky="ew")
        top_bar.grid_columnconfigure(1, weight=1)

        self._cam_dot = ctk.CTkLabel(
            top_bar,
            text="●",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=config.COLOR_IDLE,
        )
        self._cam_dot.grid(row=0, column=0, padx=(0, 8))

        self._feed_title = ctk.CTkLabel(
            top_bar,
            text=f"Live Camera Feed · {config.FRAME_WIDTH}×{config.FRAME_HEIGHT}",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=config.COLOR_TEXT,
            anchor="w",
        )
        self._feed_title.grid(row=0, column=1, sticky="w")

        self._fps_badge = ctk.CTkLabel(
            top_bar,
            text="FPS: --",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            fg_color=config.COLOR_CARD,
            corner_radius=8,
            padx=10,
            pady=4,
            text_color=config.COLOR_ACCENT,
        )
        self._fps_badge.grid(row=0, column=2)

        self._video_label = ctk.CTkLabel(
            feed_panel,
            text="",
            image=self._ctk_feed_image,
            corner_radius=10,
        )
        self._video_label.grid(row=1, column=0, padx=14, pady=(0, 14), sticky="nsew")

        # Right column: Controls & status sidebar
        sidebar = ctk.CTkFrame(
            self,
            fg_color=config.COLOR_PANEL,
            corner_radius=14,
            border_width=1,
            border_color=config.COLOR_BORDER,
            width=310,
        )
        sidebar.grid(row=0, column=1, padx=(6, 16), pady=16, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)

        # Header
        header_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        header_frame.grid(row=0, column=0, padx=16, pady=(16, 8), sticky="ew")

        ctk.CTkLabel(
            header_frame,
            text="AIRCTRL",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color=config.COLOR_ACCENT,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            header_frame,
            text="Touchless AI Air Mouse",
            font=ctk.CTkFont(size=12),
            text_color=config.COLOR_MUTED,
            anchor="w",
        ).pack(anchor="w")

        # Status & Gesture Card
        status_card = ctk.CTkFrame(
            sidebar,
            fg_color=config.COLOR_CARD,
            corner_radius=10,
            border_width=1,
            border_color=config.COLOR_BORDER,
        )
        status_card.grid(row=1, column=0, padx=16, pady=8, sticky="ew")
        status_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            status_card,
            text="STATUS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=config.COLOR_MUTED,
        ).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self._status_badge = ctk.CTkLabel(
            status_card,
            text="STOPPED",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=config.COLOR_IDLE,
            text_color="#ffffff",
            corner_radius=6,
            padx=10,
            pady=2,
        )
        self._status_badge.grid(row=0, column=1, padx=12, pady=(10, 4), sticky="e")

        ctk.CTkLabel(
            status_card,
            text="GESTURE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=config.COLOR_MUTED,
        ).grid(row=1, column=0, padx=12, pady=(4, 10), sticky="w")

        self._gesture_label = ctk.CTkLabel(
            status_card,
            text="IDLE",
            font=ctk.CTkFont(family="Consolas", size=14, weight="bold"),
            text_color=config.COLOR_TEXT,
        )
        self._gesture_label.grid(row=1, column=1, padx=12, pady=(4, 10), sticky="e")

        # Notice bar (errors / FailSafe messages)
        self._notice_label = ctk.CTkLabel(
            sidebar,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=config.COLOR_PAUSED,
            wraplength=268,
            justify="left",
            anchor="w",
        )
        self._notice_label.grid(row=2, column=0, padx=18, pady=(0, 4), sticky="ew")

        # Sliders Card
        sliders_card = ctk.CTkFrame(
            sidebar,
            fg_color=config.COLOR_CARD,
            corner_radius=10,
            border_width=1,
            border_color=config.COLOR_BORDER,
        )
        sliders_card.grid(row=3, column=0, padx=16, pady=6, sticky="ew")
        sliders_card.grid_columnconfigure(0, weight=1)

        # Sensitivity slider
        self._sens_value_label = self._add_slider_header(
            sliders_card, 0, "Sensitivity", f"{config.CURSOR_SENSITIVITY:.2f}×"
        )
        self._sens_slider = ctk.CTkSlider(
            sliders_card,
            from_=config.SENSITIVITY_MIN,
            to=config.SENSITIVITY_MAX,
            number_of_steps=30,
            command=self._on_sensitivity_change,
            progress_color=config.COLOR_ACCENT,
        )
        self._sens_slider.set(config.CURSOR_SENSITIVITY)
        self._sens_slider.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 10), sticky="ew")

        # Smoothing alpha slider
        self._smooth_value_label = self._add_slider_header(
            sliders_card, 2, "Smoothing (EMA α)", f"{config.EMA_ALPHA:.2f}"
        )
        self._smooth_slider = ctk.CTkSlider(
            sliders_card,
            from_=config.EMA_ALPHA_MIN,
            to=config.EMA_ALPHA_MAX,
            number_of_steps=30,
            command=self._on_smoothing_change,
            progress_color=config.COLOR_ACCENT,
        )
        self._smooth_slider.set(config.EMA_ALPHA)
        self._smooth_slider.grid(row=3, column=0, columnspan=2, padx=12, pady=(0, 10), sticky="ew")

        # Scroll speed slider
        self._scroll_value_label = self._add_slider_header(
            sliders_card, 4, "Scroll Speed", f"{config.SCROLL_SENSITIVITY:.2f}×"
        )
        self._scroll_slider = ctk.CTkSlider(
            sliders_card,
            from_=config.SCROLL_SENSITIVITY_MIN,
            to=config.SCROLL_SENSITIVITY_MAX,
            number_of_steps=36,
            command=self._on_scroll_change,
            progress_color=config.COLOR_ACCENT,
        )
        self._scroll_slider.set(config.SCROLL_SENSITIVITY)
        self._scroll_slider.grid(row=5, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew")

        # Primary Controls
        self._toggle_btn = ctk.CTkButton(
            sidebar,
            text="Start Air Mouse",
            height=40,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=config.COLOR_ACTIVE,
            hover_color="#059669",
            command=self._toggle_running,
        )
        self._toggle_btn.grid(row=4, column=0, padx=16, pady=(10, 6), sticky="ew")

        self._pause_btn = ctk.CTkButton(
            sidebar,
            text="Pause Tracking",
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=config.COLOR_CARD,
            hover_color="#2d3748",
            border_width=1,
            border_color=config.COLOR_BORDER,
            state="disabled",
            command=self._toggle_pause,
        )
        self._pause_btn.grid(row=5, column=0, padx=16, pady=(0, 10), sticky="ew")

        # Gesture Guide Card
        guide_card = ctk.CTkFrame(
            sidebar,
            fg_color=config.COLOR_CARD,
            corner_radius=10,
            border_width=1,
            border_color=config.COLOR_BORDER,
        )
        guide_card.grid(row=6, column=0, padx=16, pady=(0, 14), sticky="ew")

        ctk.CTkLabel(
            guide_card,
            text="GESTURE GUIDE",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=config.COLOR_MUTED,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        guide_text = (
            "Index Up  →  Move Cursor\n"
            "Thumb + Index Pinch  →  Left Click\n"
            "Index + Middle Pinch  →  Right Click\n"
            "Index + Middle Apart  →  Scroll"
        )
        ctk.CTkLabel(
            guide_card,
            text=guide_text,
            font=ctk.CTkFont(size=11),
            text_color=config.COLOR_TEXT,
            justify="left",
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(0, 10))

    @staticmethod
    def _add_slider_header(
        parent: ctk.CTkFrame, row: int, title: str, initial_value: str
    ) -> ctk.CTkLabel:
        ctk.CTkLabel(
            parent,
            text=title,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=config.COLOR_TEXT,
        ).grid(row=row, column=0, padx=12, pady=(10 if row == 0 else 2, 2), sticky="w")
        value_label = ctk.CTkLabel(
            parent,
            text=initial_value,
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color=config.COLOR_ACCENT,
        )
        value_label.grid(row=row, column=1, padx=12, pady=(10 if row == 0 else 2, 2), sticky="e")
        return value_label

    @staticmethod
    def _make_placeholder_image(title: str, subtitle: str) -> Image.Image:
        """Render a crisp dark placeholder canvas with OpenCV for zero extra assets."""
        canvas = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), (18, 22, 30), dtype=np.uint8)
        cv2.rectangle(
            canvas,
            (18, 18),
            (config.FRAME_WIDTH - 18, config.FRAME_HEIGHT - 18),
            (48, 54, 61),
            1,
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(title, font, 0.85, 2)
        cv2.putText(
            canvas,
            title,
            ((config.FRAME_WIDTH - tw) // 2, config.FRAME_HEIGHT // 2 - 12),
            font,
            0.85,
            (230, 237, 243),
            2,
            cv2.LINE_AA,
        )

        # Wrap subtitle gently onto two lines if long
        lines = [subtitle[i : i + 54] for i in range(0, len(subtitle), 54)] if len(subtitle) > 58 else [subtitle]
        for idx, line in enumerate(lines[:3]):
            (sw, _), _ = cv2.getTextSize(line, font, 0.48, 1)
            cv2.putText(
                canvas,
                line,
                ((config.FRAME_WIDTH - sw) // 2, config.FRAME_HEIGHT // 2 + 22 + idx * 24),
                font,
                0.48,
                (139, 148, 158),
                1,
                cv2.LINE_AA,
            )
        return Image.fromarray(canvas)

    # ------------------------------------------------------------ Slider handlers
    def _on_sensitivity_change(self, value: float) -> None:
        self.controller.set_sensitivity(value)
        self._sens_value_label.configure(text=f"{value:.2f}×")

    def _on_smoothing_change(self, value: float) -> None:
        self.controller.set_smoothing_alpha(value)
        self._smooth_value_label.configure(text=f"{value:.2f}")

    def _on_scroll_change(self, value: float) -> None:
        self.recognizer.set_scroll_sensitivity(value)
        self._scroll_value_label.configure(text=f"{value:.2f}×")

    # ----------------------------------------------------------- Control handlers
    def _toggle_running(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._stop_tracking()
        else:
            self._start_tracking()

    def _toggle_pause(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        paused = self.controller.toggle_pause()
        self.recognizer.reset()
        self._pause_btn.configure(text="Resume Tracking" if paused else "Pause Tracking")

    def _start_tracking(self) -> None:
        self._stop_event.clear()
        self.controller.set_paused(False)
        self.recognizer.reset()
        self._last_error_rendered = ""
        self._notice_label.configure(text="")

        self._toggle_btn.configure(
            text="Stop Air Mouse",
            fg_color=config.COLOR_ERROR,
            hover_color="#e11d48",
        )
        self._pause_btn.configure(state="normal", text="Pause Tracking")

        self._worker_thread = threading.Thread(
            target=self._vision_loop,
            name="airctrl-vision",
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_tracking(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None

        self.controller.reset_smoothing()
        self.recognizer.reset()

        with self._state_lock:
            self._latest = FrameSnapshot(running=False)
        self._last_frame_seq = -1

        self._ctk_feed_image.configure(
            light_image=self._placeholder_img,
            dark_image=self._placeholder_img,
        )
        self._toggle_btn.configure(
            text="Start Air Mouse",
            fg_color=config.COLOR_ACTIVE,
            hover_color="#059669",
        )
        self._pause_btn.configure(state="disabled", text="Pause Tracking")

    # ------------------------------------------------------------ Background loop
    @staticmethod
    def _open_camera(index: int) -> Optional[cv2.VideoCapture]:
        """Open webcam using DirectShow first on Windows, with default fallback."""
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _vision_loop(self) -> None:
        """Capture webcam frames, run hand tracking, and execute mouse actions."""
        cap: Optional[cv2.VideoCapture] = None
        tracker: Optional[HandTracker] = None

        try:
            cap = self._open_camera(config.CAMERA_INDEX)
            if cap is None:
                with self._state_lock:
                    self._latest = FrameSnapshot(
                        running=False,
                        error="Webcam unavailable or in use by another app.",
                    )
                return

            tracker = HandTracker()

            prev_time = time.monotonic()
            fps_ema = 0.0
            consecutive_failures = 0
            frame_seq = 0

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 20:
                        with self._state_lock:
                            self._latest = FrameSnapshot(
                                running=False,
                                error="Lost connection to webcam stream.",
                            )
                        return
                    time.sleep(0.02)
                    continue
                consecutive_failures = 0

                # Guarantee 640x480 working resolution and mirror horizontally
                if frame.shape[1] != config.FRAME_WIDTH or frame.shape[0] != config.FRAME_HEIGHT:
                    frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
                frame = cv2.flip(frame, 1)

                detection = tracker.detect(frame)
                is_paused = self.controller.is_paused

                if is_paused:
                    self.controller.reset_smoothing()
                    self.recognizer.reset()
                    result = GestureResult(state=GestureState.IDLE)
                elif detection is not None:
                    pts = detection.landmarks
                    thumb_index_dist = tracker.distance(pts[4], pts[8])
                    index_middle_dist = tracker.distance(pts[8], pts[12])
                    result = self.recognizer.recognize(
                        landmarks=pts,
                        fingers_up=detection.fingers_up,
                        thumb_index_dist=thumb_index_dist,
                        index_middle_dist=index_middle_dist,
                    )
                else:
                    self.controller.reset_smoothing()
                    result = self.recognizer.recognize(
                        landmarks=None,
                        fingers_up=None,
                        thumb_index_dist=None,
                        index_middle_dist=None,
                    )

                # Execute OS mouse actions only when active
                if not is_paused:
                    if result.state == GestureState.MOVE and result.cursor_pos is not None:
                        self.controller.move_cursor(
                            result.cursor_pos[0],
                            result.cursor_pos[1],
                            config.FRAME_WIDTH,
                            config.FRAME_HEIGHT,
                        )
                    elif result.state == GestureState.LEFT_CLICK:
                        if result.trigger_left_click:
                            self.controller.left_click()
                    elif result.state == GestureState.RIGHT_CLICK:
                        if result.trigger_right_click:
                            self.controller.right_click()
                    elif result.state == GestureState.SCROLL and result.scroll_delta != 0:
                        self.controller.scroll(result.scroll_delta)

                # Annotate frame for live dashboard preview
                tracker.draw_roi(frame, paused=is_paused)
                if detection is not None:
                    accent_map = {
                        GestureState.MOVE: (129, 185, 16),        # emerald
                        GestureState.LEFT_CLICK: (238, 211, 34),  # cyan
                        GestureState.RIGHT_CLICK: (246, 130, 59), # blue
                        GestureState.SCROLL: (245, 91, 168),      # violet
                        GestureState.IDLE: (139, 148, 158),       # slate
                    }
                    accent = (11, 158, 245) if is_paused else accent_map.get(result.state, (129, 185, 16))
                    tracker.draw_landmarks(
                        frame,
                        detection,
                        accent_bgr=accent,
                    )

                now = time.monotonic()
                dt = max(1e-6, now - prev_time)
                prev_time = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.15 * inst_fps + 0.85 * fps_ema)

                notice = self.controller.pop_notice()
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_seq += 1

                with self._state_lock:
                    self._latest = FrameSnapshot(
                        rgb_frame=rgb_frame,
                        frame_seq=frame_seq,
                        fps=fps_ema,
                        gesture=result.state,
                        paused=self.controller.is_paused,
                        running=True,
                        notice=notice,
                    )
        except Exception as exc:
            with self._state_lock:
                self._latest = FrameSnapshot(
                    running=False,
                    error=f"Tracking error: {exc}",
                )
        finally:
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()

    # ------------------------------------------------------------ Main-thread poll
    def _schedule_ui_refresh(self) -> None:
        if not self._is_closing:
            self._ui_after_id = self.after(config.UI_REFRESH_MS, self._render_loop)

    def _render_loop(self) -> None:
        if self._is_closing:
            return

        with self._state_lock:
            snap = self._latest

        if snap.error and snap.error != self._last_error_rendered:
            self._last_error_rendered = snap.error
            err_img = self._make_placeholder_image("Camera Error", snap.error)
            self._ctk_feed_image.configure(light_image=err_img, dark_image=err_img)
            self._toggle_btn.configure(
                text="Start Air Mouse",
                fg_color=config.COLOR_ACTIVE,
                hover_color="#059669",
            )
            self._pause_btn.configure(state="disabled", text="Pause Tracking")
            self._notice_label.configure(text=snap.error, text_color=config.COLOR_ERROR)
            self._status_badge.configure(text="ERROR", fg_color=config.COLOR_ERROR)
            self._cam_dot.configure(text_color=config.COLOR_ERROR)
            self._fps_badge.configure(text="FPS: --")
            self._gesture_label.configure(text="IDLE")
        elif snap.running:
            if snap.rgb_frame is not None and snap.frame_seq != self._last_frame_seq:
                self._last_frame_seq = snap.frame_seq
                pil_img = Image.fromarray(snap.rgb_frame)
                self._ctk_feed_image.configure(light_image=pil_img, dark_image=pil_img)

            self._fps_badge.configure(text=f"FPS: {snap.fps:4.1f}")
            self._gesture_label.configure(text=snap.gesture.value)

            if snap.paused:
                self._status_badge.configure(text="PAUSED", fg_color=config.COLOR_PAUSED)
                self._cam_dot.configure(text_color=config.COLOR_PAUSED)
                self._pause_btn.configure(text="Resume Tracking")
            else:
                self._status_badge.configure(text="ACTIVE", fg_color=config.COLOR_ACTIVE)
                self._cam_dot.configure(text_color=config.COLOR_ACTIVE)
                self._pause_btn.configure(text="Pause Tracking")

            if snap.notice:
                self._notice_label.configure(text=snap.notice, text_color=config.COLOR_PAUSED)
        elif not snap.error:
            self._status_badge.configure(text="STOPPED", fg_color=config.COLOR_IDLE)
            self._cam_dot.configure(text_color=config.COLOR_IDLE)
            self._fps_badge.configure(text="FPS: --")
            self._gesture_label.configure(text="IDLE")

        self._schedule_ui_refresh()

    def _on_close(self) -> None:
        self._is_closing = True
        if self._ui_after_id is not None:
            try:
                self.after_cancel(self._ui_after_id)
            except Exception:
                pass
            self._ui_after_id = None

        self._stop_tracking()
        self.destroy()
