"""
Global configuration & constants for the Hand & Gesture Tracker.

All tunable values are here. Import config instance and modify at runtime.
"""

import pyautogui

from mediapipe.tasks.python.core.base_options import BaseOptions


# --- Screen ---
SCREEN_W, SCREEN_H = pyautogui.size()
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class Config:
    """Runtime-mutable configuration. Change any attribute at any time."""

    # --- Cursor ---
    sensitivity: float = 1.0        # Multiplier for cursor speed
    deadzone: float = 0.008         # Fraction-of-screen jitter filter

    # --- Camera remap (where in the camera frame maps to screen edges) ---
    # These define a "virtual joystick zone". Shrinking the zone = more cursor
    # movement per hand movement. Use [ and ] keys at runtime.
    cursor_x_min: float = 0.02      # Camera X → screen left
    cursor_x_max: float = 0.98      # Camera X → screen right
    cursor_y_min: float = 0.02      # Camera Y → screen top
    cursor_y_max: float = 0.90      # Camera Y → screen bottom
    cursor_zone_scale: float = 1.0  # [ ] keys adjust this; 1=full zone, 0.5=half zone

    # --- Smoothing ---
    smoothing_base: float = 0.25    # Base smoothing factor (lower = smoother)
    smoothing_velocity_factor: float = 3.0  # How much speed increases responsiveness
    smoothing_max: float = 0.6      # Cap on dynamic smoothing

    # --- Pinch detection ---
    pinch_threshold: float = 0.045   # Normalized distance for pinch detection
    pinch_hold_secs: float = 0.1     # How long to hold pinch before click fires
    click_velocity_limit: float = 0.02  # Max hand speed for click (prevents accidental)
    double_click_window: float = 0.4  # Max gap for double-click recognition

    # --- Scroll ---
    scroll_speed: float = 400.0
    scroll_accel: float = 1.5

    # --- Drag ---
    drag_delay: float = 0.15         # Seconds of movement before drag starts

    # --- HD mode ---
    hd_mode: bool = False
    # Resolution in HD mode (higher = more accurate landmarks)
    hd_width: int = 640
    hd_height: int = 480
    # Resolution in SD (fast) mode
    sd_width: int = 320
    sd_height: int = 240
    # Frame skip: process every Nth frame in HD mode to keep FPS up
    hd_frame_skip: int = 2  # Every 2nd frame in HD
    sd_frame_skip: int = 1  # Every frame in SD

    # --- Image preprocessing ---
    filter_mode: int = 0  # 0=Off, 1=CLAHE, 2=CLAHE+Bilateral, 3=BgSub+CLAHE+Bilateral


    # --- Window display ---
    # OpenCV window scale multiplier (press W to cycle)
    display_scale: int = 1  # 1=original, 2=2x, 3=3x


config = Config()  # Singleton instance
