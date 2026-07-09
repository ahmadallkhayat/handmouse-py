"""
MediaPipe hand landmarker wrapper.
Provides frame detection, landmark extraction, and finger-state computation.
Supports switching between CPU and GPU delegates at runtime.
"""

import os
import urllib.request
import math
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from src.config import config

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = "hand_landmarker.task"

# Landmark index constants
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIP = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


class HandData:
    """Extracted hand data from a single detection result."""

    def __init__(self, landmarks, handedness_label: str):
        self.landmarks = landmarks
        self.label = handedness_label
        self.fingers_up: List[bool] = self._compute_fingers_up()
        self._velocity = 0.0

    def _compute_fingers_up(self) -> List[bool]:
        up: List[bool] = []
        tip_x = self.landmarks[TIP["thumb"]].x
        ip_x = self.landmarks[PIP["thumb"]].x
        up.append(tip_x > ip_x if self.label == "Right" else tip_x < ip_x)
        for finger in ["index", "middle", "ring", "pinky"]:
            tip_y = self.landmarks[TIP[finger]].y
            pip_y = self.landmarks[PIP[finger]].y
            up.append(tip_y < pip_y)
        return up

    @property
    def pixel_pts(self, frame_w: int, frame_h: int) -> List[Tuple[int, int]]:
        return [(int(l.x * frame_w), int(l.y * frame_h)) for l in self.landmarks]

    def palm_center(self) -> Tuple[float, float]:
        """
        Compute the center of the palm from wrist + index-MCP + pinky-MCP.
        Returns normalized (x, y) in [0, 1].
        This is more stable than index fingertip for cursor control.
        """
        # Landmark 0 = wrist, 5 = index MCP, 17 = pinky MCP
        cx = (self.landmarks[0].x + self.landmarks[5].x + self.landmarks[17].x) / 3.0
        cy = (self.landmarks[0].y + self.landmarks[5].y + self.landmarks[17].y) / 3.0
        return cx, cy

    def palm_center_screen(self) -> Tuple[float, float]:
        """
        Map palm center to screen coordinates.
        cursor_zone_scale shrinks/expands the effective zone from center:
          - 1.0 = full zone (current hand span = full screen)
          - 0.5 = half zone (half the hand movement covers full screen)
          - 2.0 = double zone (need to move hand further for full screen)
        """
        cx, cy = self.palm_center()
        # Compute zone center
        zx = (config.cursor_x_min + config.cursor_x_max) / 2.0
        zy = (config.cursor_y_min + config.cursor_y_max) / 2.0
        # Compute scaled zone half-widths
        half_x = (config.cursor_x_max - config.cursor_x_min) / 2.0 * config.cursor_zone_scale
        half_y = (config.cursor_y_max - config.cursor_y_min) / 2.0 * config.cursor_zone_scale
        # Effective zone edges
        emin_x = zx - half_x
        emax_x = zx + half_x
        emin_y = zy - half_y
        emax_y = zy + half_y
        # Map
        mx = (cx - emin_x) / (emax_x - emin_x) if emax_x > emin_x else 0.5
        my = (cy - emin_y) / (emax_y - emin_y) if emax_y > emin_y else 0.5
        return mx, my

    def pinch_distance(self, a: str = "thumb", b: str = "index") -> float:
        dx = self.landmarks[TIP[a]].x - self.landmarks[TIP[b]].x
        dy = self.landmarks[TIP[a]].y - self.landmarks[TIP[b]].y
        return math.sqrt(dx * dx + dy * dy)

    def is_index_pinch(self) -> bool:
        return self.pinch_distance("thumb", "index") < config.pinch_threshold

    def is_ring_pinch(self) -> bool:
        if not self.fingers_up[3]:
            return False
        return self.pinch_distance("thumb", "ring") < config.pinch_threshold

    def is_peace(self) -> bool:
        f = self.fingers_up
        if not (f[1] and f[2] and not f[3] and not f[4]):
            return False
        dx = abs(self.landmarks[TIP["index"]].x - self.landmarks[TIP["middle"]].x)
        return dx > 0.03

    def velocity(self, prev: Optional["HandData"]) -> float:
        if prev is None or len(self.landmarks) != len(prev.landmarks):
            return 0.0
        max_d = 0.0
        for i in range(21):
            dx = self.landmarks[i].x - prev.landmarks[i].x
            dy = self.landmarks[i].y - prev.landmarks[i].y
            d = math.sqrt(dx * dx + dy * dy)
            if d > max_d:
                max_d = d
        return max_d


class HandTracker:
    """
    Wraps MediaPipe HandLandmarker for frame-by-frame detection.
    Can be rebuilt with different delegate (CPU/GPU) at runtime.
    """

    def __init__(self, num_hands: int = 1):
        self._ensure_model()
        self._num_hands = num_hands
        self._landmarker = self._build_landmarker()
        self._prev_frames: List[Optional[HandData]] = [None] * num_hands

    def _build_landmarker(self):
        """Create a new HandLandmarker with current config settings."""
        # GPU delegate not supported in official MediaPipe Windows wheels;
        # we still get better accuracy from higher-resolution CPU input.
        delegate = BaseOptions.Delegate.CPU
        opts = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=MODEL_PATH,
                delegate=delegate,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self._num_hands,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.2,
            min_tracking_confidence=0.2,
        )
        res = f"{config.hd_width}x{config.hd_height}" if config.hd_mode else f"{config.sd_width}x{config.sd_height}"
        print(f"  [HandTracker] Mode: {'HD' if config.hd_mode else 'SD'} ({res}) | CPU delegate")
        return vision.HandLandmarker.create_from_options(opts)

    def rebuild(self):
        """Close current and rebuild (e.g. after delegate/resolution change)."""
        self.close()
        self._landmarker = self._build_landmarker()
        self._prev_frames = [None] * self._num_hands

    @staticmethod
    def _ensure_model():
        if not os.path.exists(MODEL_PATH):
            print("Downloading hand landmarker model...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    def detect(self, frame: np.ndarray, timestamp_ms: int) -> List[HandData]:
        """Run detection, return list of HandData (one per detected hand)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, timestamp_ms)

        hands: List[HandData] = []
        if result is not None and result.hand_landmarks:
            for i, (hl, hn) in enumerate(zip(result.hand_landmarks, result.handedness)):
                label = hn[0].category_name
                hd = HandData(hl, label)
                prev = self._prev_frames[i] if i < len(self._prev_frames) else None
                hd._velocity = hd.velocity(prev)
                if i < len(self._prev_frames):
                    self._prev_frames[i] = hd
                hands.append(hd)
        else:
            self._prev_frames = [None] * len(self._prev_frames)
        return hands

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass