"""
Gesture recognition algorithms.
Maps finger states to human-readable gesture names (for display).
"""

from typing import List

import numpy as np

from src.hand_tracker import HandData, TIP


# Public registry of all known gestures for easy extension
GESTURE_NAMES: List[str] = [
    "Fist", "Peace", "V", "Three", "Rock", "OK", "Thumbs Up",
    "Pointing", "Horns", "Call Me", "Open Palm", "Four", "Gun",
]


def classify_gesture(hd: HandData) -> str:
    """
    Return a human-readable gesture name based on finger states.
    This is purely visual — does not affect mouse behaviour.
    """
    up = hd.fingers_up
    n = sum(up)

    if n == 0:
        return "Fist"

    if n == 2 and up[1] and up[2] and not up[3] and not up[4]:
        dx = abs(hd.landmarks[TIP["index"]].x - hd.landmarks[TIP["middle"]].x)
        return "Peace" if dx > 0.03 else "V"

    if n == 3 and up[1] and up[2] and up[3] and not up[4]:
        return "Three"

    if up[0] and not up[2] and not up[3] and up[4]:
        return "Rock"

    if up[0] and up[1] and not up[2] and not up[3] and not up[4]:
        d = np.linalg.norm(
            np.array([hd.landmarks[TIP["thumb"]].x, hd.landmarks[TIP["thumb"]].y])
            - np.array([hd.landmarks[TIP["index"]].x, hd.landmarks[TIP["index"]].y])
        )
        if d < 0.05:
            return "OK"

    if up[0] and not up[1] and not up[2] and not up[3] and not up[4]:
        return "Thumbs Up"

    if n == 1 and up[1] and not up[2] and not up[3] and not up[4]:
        return "Pointing"

    if n == 2 and up[1] and not up[2] and not up[3] and up[4]:
        return "Horns"

    if up[0] and up[4] and not up[1] and not up[2] and not up[3]:
        return "Call Me"

    if n == 5:
        return "Open Palm"

    if n == 4 and not up[0] and up[1] and up[2] and up[3] and up[4]:
        return "Four"

    if up[0] and up[1] and not up[2] and not up[3] and not up[4]:
        return "Gun"

    return f"{n}"