"""
Hand & Gesture Tracker v2 — Application Entry Point.

Orchestrates the camera loop, hand detection, gesture classification,
mouse control, and UI rendering.
"""

import time
from typing import List

import cv2

from src.config import config
from src.hand_tracker import HandTracker, HandData
from src.gestures import classify_gesture
from src.mouse_control import MouseEngine
from src.image_processor import processor
from src.ui import (
    draw_hand,
    draw_hud,
    draw_virtual_cursor,
    draw_hand_count,
)
from src.settings_panel import settings_panel
from src.config import SCREEN_W, SCREEN_H


def print_help():
    print("=" * 55)
    print("  Hand & Gesture Tracker v2")
    print("=" * 55)
    print("  Q        Quit")
    print("  S        Screenshot")
    print("  M        Toggle mouse mode")
    print("  H        Toggle HD mode (640x480) — better accuracy")
    print("  C        Toggle settings panel (click sliders!)")
    print("  F        Cycle image filter (Off/CLAHE/Bilateral/BgSub)")
    print("  W        Cycle window size (small/medium/large)")
    print("  [/]      Adjust movement zone (how far hand moves cursor)")
    print("  +/-      Adjust cursor sensitivity")
    print()
    print("  Controls (when mouse is ON):")
    print("    🖐️  Palm center    → move cursor (more stable)")
    print("    🤏 Index+thumb pinch → left click (hold required)")
    print("    🤏 x2 quick pinches  → double click")
    print("    🖖 Ring+thumb pinch  → right click")
    print("    🤏 Pinch + move      → drag & drop")
    print("    ✌️  Peace + up/down   → scroll")
    print(f"  Sensitivity: {config.sensitivity}x")
    print("=" * 55)


def camera_setup() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.hd_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.hd_height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def main():
    print_help()

    cap = camera_setup()

    tracker = HandTracker(num_hands=1)
    mouse = MouseEngine()
    mouse.start()

    # Expose mouse_on on config so the settings toggle can read/write it
    config.mouse_on = False

    # Create a resizable camera window
    cv2.namedWindow("Hand Tracker v2", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Tracker v2", 640, 480)

    prev_time = time.time()
    fps = 0.0
    mouse_on = False
    frame_count = 0

    while True:
        # Sync mouse state from settings panel (if changed there)
        if config.mouse_on != mouse_on:
            mouse_on = config.mouse_on
            print(f"Mouse: {'ON' if mouse_on else 'OFF'}")

        ret, frame = cap.read()
        if not ret:
            break

        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)

        # Resize for processing according to HD mode
        process_w = config.hd_width if config.hd_mode else config.sd_width
        process_h = config.hd_height if config.hd_mode else config.sd_height
        if frame.shape[1] != process_w or frame.shape[0] != process_h:
            frame = cv2.resize(frame, (process_w, process_h), interpolation=cv2.INTER_LINEAR)

        # Apply image preprocessing (CLAHE, bilateral filter, bg subtraction)
        if config.filter_mode > 0:
            frame = processor.process(frame)

        # FPS
        now = time.time()
        fps = fps * 0.9 + (1.0 / max(now - prev_time, 0.001)) * 0.1
        prev_time = now

        # Frame skip: in HD mode process every Nth frame, in SD process every frame
        frame_count += 1
        skip = config.hd_frame_skip if config.hd_mode else config.sd_frame_skip
        process_this = (frame_count % skip == 0)

        if process_this:
            hands: List[HandData] = tracker.detect(frame, int(now * 1000))
        else:
            hands = []

        # Extract state for first hand
        hd = hands[0] if hands else None
        vel = getattr(hd, '_velocity', 0.0) if hd else 0.0

        # UI state variables
        pn = False
        rp = False
        is_scrolling = False
        is_dragging = False
        gest = ""

        if hd is not None:
            gest = classify_gesture(hd)
            pn = hd.is_index_pinch()
            rp = hd.is_ring_pinch()
            peace = hd.is_peace()

            if mouse_on:
                mx, my = hd.palm_center_screen()
                sx = max(0, min(mx * SCREEN_W, SCREEN_W))
                sy = max(0, min(my * SCREEN_H, SCREEN_H))

                if peace:
                    is_scrolling = True
                    mouse.push_state(sx, sy, False, False, True, vel,
                                     scroll_active=True, scroll_norm_y=hd.landmarks[8].y)
                else:
                    mouse.push_state(sx, sy, pn, rp, True, vel)
                    is_dragging = getattr(mouse, '_drag_active', False)

            # Draw skeleton
            draw_hand(frame, hd, gest,
                      mouse_active=mouse_on,
                      is_pinching=pn or rp,
                      is_right_click=rp,
                      is_scrolling=is_scrolling,
                      is_dragging=is_dragging)
        else:
            if mouse_on:
                mouse.push_state(0, 0, False, False, False, 0.0)

        # HUD
        draw_hand_count(frame, len(hands))
        draw_hud(frame, fps, mouse_on, vel, mouse.pop_action())


        # Virtual cursor
        if mouse_on:
            cx, cy = mouse.get_pos()
            draw_virtual_cursor(frame, cx, cy, is_scrolling=is_scrolling)

        # Show
        cv2.imshow("Hand Tracker v2", frame)

        # Keys
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s"):
            cv2.imwrite(f"shot_{int(time.time())}.png", frame)
        elif k == ord("m"):
            mouse_on = not mouse_on
            config.mouse_on = mouse_on
            print(f"Mouse: {'ON' if mouse_on else 'OFF'}")
        elif k == ord("w"):
            # Cycle window size
            config.display_scale = (config.display_scale % 3) + 1
            sw = {
                1: 640,
                2: 960,
                3: 1280,
            }[config.display_scale]
            sh = {
                1: 480,
                2: 720,
                3: 960,
            }[config.display_scale]
            cv2.resizeWindow("Hand Tracker v2", sw, sh)
            print(f"Window: {sw}x{sh}")
        elif k == ord("f"):
            # Cycle filter modes
            config.filter_mode = (config.filter_mode + 1) % 4
            if config.filter_mode == 3:
                processor.reset_bg()  # fresh bg model on enter bgsub mode
            print(f"Filter: {processor.get_filter_name()}")
        elif k == ord("c"):
            settings_panel.toggle()
            print(f"Settings panel: {'ON' if settings_panel.visible else 'OFF'}")
        elif k == ord("h"):
            # Toggle HD mode (resize camera frame to higher res for MediaPipe)
            config.hd_mode = not config.hd_mode
            tracker.rebuild()
            print(f"HD mode: {'ON' if config.hd_mode else 'OFF'}")
        elif k in (ord("="), ord("+")):
            config.sensitivity = min(3.0, config.sensitivity + 0.2)
            print(f"Sensitivity: {config.sensitivity:.1f}x")
        elif k in (ord("-"), ord("_")):
            config.sensitivity = max(0.2, config.sensitivity - 0.2)
            print(f"Sensitivity: {config.sensitivity:.1f}x")
        elif k == ord("]"):
            # More zoom-out: smaller zone = more cursor movement per hand move
            config.cursor_zone_scale = max(0.2, config.cursor_zone_scale - 0.1)
            print(f"Zone: {config.cursor_zone_scale:.1f}x (smaller = more sensitive)")
        elif k == ord("["):
            # More zoom-in: larger zone = less cursor movement per hand move
            config.cursor_zone_scale = min(3.0, config.cursor_zone_scale + 0.1)
            print(f"Zone: {config.cursor_zone_scale:.1f}x (larger = less sensitive)")

    # Cleanup
    mouse.stop()
    mouse.join(0.3)
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print("Goodbye.")


if __name__ == "__main__":
    main()