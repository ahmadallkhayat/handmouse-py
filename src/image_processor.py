"""
Image preprocessing pipeline for hand tracking.
Enhances hand visibility in poor lighting or cluttered backgrounds.

Pipeline modes:
  0 = Off (raw camera)
  1 = CLAHE contrast enhancement (light, fast) ⭐ recommended
  2 = CLAHE + bilateral filter (smoother, preserves edges)
  3 = Full pipeline: background subtraction + CLAHE + bilateral

Toggle with 'F' key or via settings panel.
"""

from typing import Optional

import cv2
import numpy as np

from src.config import config


class ImageProcessor:
    """
    Real-time image preprocessing for improved hand detection.
    All operations are optimized for speed.
    """

    def __init__(self):
        # Background subtractor (mode 3 only)
        self._bg_subtractor: Optional[cv2.BackgroundSubtractor] = None

        # CLAHE — adaptive contrast enhancement
        # clipLimit=2.0 prevents noise amplification, tileGridSize=(8,8) is good for 320-640px
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Cache for background subtractor initialization
        self._bg_initialized = False

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply the preprocessing pipeline based on config.filter_mode.
        Returns the processed frame (same size, still BGR).
        """
        mode = config.filter_mode
        if mode == 0:
            return frame  # No processing — raw camera

        if mode == 3:
            frame = self._apply_bg_subtraction(frame)

        if mode >= 1:
            frame = self._apply_clahe(frame)

        if mode >= 2:
            frame = self._apply_bilateral(frame)

        return frame

    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE on the grayscale version, then blend back into BGR.
        CLAHE normalizes local contrast — dark hands on light backgrounds pop out.
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE on the L (luminance) channel only
        l_eq = self._clahe.apply(l)

        # Merge back
        merged = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def _apply_bilateral(self, frame: np.ndarray) -> np.ndarray:
        """
        Bilateral filter — smooths noise but preserves sharp edges.
        Much better than GaussianBlur for hand tracking because
        it keeps finger boundaries crisp.
        """
        # d=5, sigmaColor=50, sigmaSpace=50 — good balance for 320-640px
        return cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

    def _apply_bg_subtraction(self, frame: np.ndarray) -> np.ndarray:
        """
        Background subtraction using MOG2.
        Removes static background, leaving only moving objects (your hand).
        Apply a mild blur + threshold to clean up noise.
        """
        if self._bg_subtractor is None:
            # history=200, varThreshold=36, detectShadows=False for speed
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=200, varThreshold=36, detectShadows=False
            )

        # Get foreground mask
        fg_mask = self._bg_subtractor.apply(frame)

        # Clean up noise
        fg_mask = cv2.medianBlur(fg_mask, 5)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Dilate slightly to reconnect broken hand parts
        kernel = np.ones((3, 3), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        # Apply mask — only show the foreground
        result = cv2.bitwise_and(frame, frame, mask=fg_mask)

        # Fill masked-out areas with neutral gray (helps MediaPipe detect edges)
        gray_bg = np.full_like(frame, (100, 100, 100))
        result = np.where(fg_mask[..., None] > 0, frame, gray_bg)

        return result

    def reset_bg(self):
        """Reset background model (call when camera or scene changes)."""
        self._bg_subtractor = None
        self._bg_initialized = False

    def get_filter_name(self) -> str:
        """Human-readable name for the current filter mode."""
        names = {
            0: "Off",
            1: "CLAHE",
            2: "CLAHE+Bilateral",
            3: "BgSub+CLAHE+Bilateral",
        }
        return names.get(config.filter_mode, "Off")


# Global singleton
processor = ImageProcessor()