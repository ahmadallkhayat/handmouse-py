"""
UI / rendering layer.
All OpenCV drawing — hand skeleton, labels, HUD, virtual cursor.
"""

from typing import List

import cv2
import numpy as np

from src.config import config, SCREEN_W, SCREEN_H
from src.hand_tracker import HandData, TIP


# ---- Drawing constants ----

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGER_COLORS = [
    (0, 255, 255),    # 0 thumb  → yellow
    (255, 0, 255),    # 1 index  → magenta
    (255, 255, 0),    # 2 middle → cyan
    (0, 165, 255),    # 3 ring   → orange
    (0, 255, 0),      # 4 pinky  → green
]


def draw_hand(frame: np.ndarray, hd: HandData, gesture: str,
              mouse_active: bool = False, is_pinching: bool = False,
              is_right_click: bool = False, is_scrolling: bool = False,
              is_dragging: bool = False):
    """
    Render a single hand's skeleton, bounding box, labels, and state indicators.
    All drawing is done in-place on `frame`.
    """
    h, w, _ = frame.shape
    pts = [(int(l.x * w), int(l.y * h)) for l in hd.landmarks]

    # --- Connections ---
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (160, 160, 160), 1)

    # --- Landmarks ---
    finger_idx = {0: 0}
    for i, name in enumerate(["thumb", "index", "middle", "ring", "pinky"]):
        start = TIP[name] - 1 - 3
        for j in range(4):
            finger_idx[start + j] = i + 1

    for i, pt in enumerate(pts):
        fi = finger_idx.get(i, 0)
        color = FINGER_COLORS[min(fi, 4)]
        if is_scrolling and (i == TIP["index"] or i == TIP["middle"]):
            cv2.circle(frame, pt, 6, (0, 255, 0), -1)
            cv2.circle(frame, pt, 8, (0, 255, 0), 2)
        elif is_dragging and (i == TIP["index"] or i == TIP["thumb"]):
            cv2.circle(frame, pt, 6, (0, 0, 255), -1)
            cv2.circle(frame, pt, 8, (0, 0, 255), 2)
        else:
            cv2.circle(frame, pt, 4, color, -1)

    # --- Palm center dot (cursor anchor point) ---
    if mouse_active:
        pcx, pcy = hd.palm_center()
        ppcx = int(pcx * w)
        ppcy = int(pcy * h)
        cv2.circle(frame, (ppcx, ppcy), 6, (255, 255, 255), 2)
        cv2.circle(frame, (ppcx, ppcy), 3, (255, 255, 255), -1)

    # --- Pinch line ---
    if is_pinching:
        c = (0, 255, 255) if is_right_click else (0, 0, 255)
        p1 = TIP["ring"] if is_right_click else TIP["thumb"]
        p2 = TIP["thumb"] if is_right_click else TIP["index"]
        cv2.line(frame, pts[p1], pts[p2], c, 3)
        if is_right_click:
            mx, my = (pts[p1][0] + pts[p2][0]) // 2, (pts[p1][1] + pts[p2][1]) // 2
            cv2.putText(frame, "RIGHT", (mx - 25, my - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 2)

    # --- Bounding box ---
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0, min(xs) - 15)
    y1 = max(0, min(ys) - 15)
    x2 = min(w, max(xs) + 15)
    y2 = min(h, max(ys) + 15)

    box_color = (0, 0, 255) if is_dragging else ((0, 255, 0) if mouse_active else (255, 0, 0))
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

    # --- Labels ---
    cv2.putText(frame, gesture, (x1 + 3, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if is_scrolling:
        cy = min(ys)
        cv2.putText(frame, "SCROLL", (10, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def draw_hud(frame: np.ndarray, fps: float, mouse_on: bool,
             vel: float, action: str):
    """
    Draw the heads-up display: FPS, mouse mode, velocity, sensitivity bar, action text.
    """
    h, w = frame.shape[:2]

    # FPS
    cv2.putText(frame, f"FPS:{int(fps)}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Mouse mode
    color = (0, 255, 0) if mouse_on else (100, 100, 100)
    cv2.putText(frame, "MOUSE:" + ("ON" if mouse_on else "OFF"), (5, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # HD mode & window size indicator
    win_label = f"HD" if config.hd_mode else "SD"
    sizes = {1: "S", 2: "M", 3: "L"}
    cv2.putText(frame, f"{win_label} W:{sizes.get(config.display_scale, '?')}", (95, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0) if config.hd_mode else (200, 200, 200), 1)

    # Filter indicator
    if config.filter_mode > 0:
        filter_names = {1: "CLAHE", 2: "C+B", 3: "BG+C+B"}
        fname = filter_names.get(config.filter_mode, "")
        if fname:
            cv2.putText(frame, f"Filter:{fname}", (95, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)

    # Velocity
    if mouse_on:
        pct = min(100, int(vel / config.click_velocity_limit * 100)) if config.click_velocity_limit > 0 else 0
        vc = (0, 255, 0) if vel < config.click_velocity_limit else (0, 0, 255)
        cv2.putText(frame, f"Move:{pct}%", (5, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.4, vc, 1)

    # Sensitivity bar (top-right)
    bar_w = 40
    fill = int(bar_w * min(1.0, config.sensitivity / 2.0))
    cv2.rectangle(frame, (w - bar_w - 5, 5), (w - 5, 12), (80, 80, 80), 1)
    cv2.rectangle(frame, (w - bar_w - 5, 5), (w - bar_w - 5 + fill, 12), (255, 255, 0), -1)
    cv2.putText(frame, f"Sens:{config.sensitivity:.1f}", (w - bar_w - 5, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    # Zone indicator
    zone_pct = int((1.0 / max(config.cursor_zone_scale, 0.01)) * 100)
    cv2.putText(frame, f"Zone:{zone_pct}%", (w - bar_w - 5, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    # Last action
    if action:
        cv2.putText(frame, action, (5, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    # Help text at bottom
    if mouse_on:
        help_text = "L=Pinch | R=RingPinch | Dbl=Quickx2 | Drag=Pinch+Move | Peace=Scroll"
        cv2.putText(frame, help_text, (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (140, 140, 140), 1)
    # Keyboard help always visible
    cv2.putText(frame, "Q:Quit S:Shot M:Mouse H:HD/G", (5, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)


def draw_virtual_cursor(frame: np.ndarray, cursor_x: int, cursor_y: int,
                        is_scrolling: bool = False):
    """Draw the on-screen virtual cursor overlay."""
    h, w, _ = frame.shape
    vx = int(cursor_x / SCREEN_W * w)
    vy = int(cursor_y / SCREEN_H * h)

    if is_scrolling:
        cv2.arrowedLine(frame, (vx, vy - 10), (vx, vy + 10), (0, 255, 0), 2)
        cv2.arrowedLine(frame, (vx, vy + 10), (vx, vy - 10), (0, 255, 0), 2)
    else:
        cv2.circle(frame, (vx, vy), 6, (0, 0, 255), 2)
        cv2.circle(frame, (vx, vy), 2, (0, 0, 255), -1)


def draw_hand_count(frame: np.ndarray, count: int):
    cv2.putText(frame, f"Hands:{count}", (5, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)