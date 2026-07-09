"""
Mouse control engine.
Runs in a dedicated thread for lag-free pyautogui commands.
Supports move, click, double-click, right-click, drag, and scroll.
"""

import time
import threading
from typing import Tuple

import pyautogui

from src.config import config, SCREEN_W, SCREEN_H


class MouseEngine(threading.Thread):
    """
    Receives hand state from the main thread and executes mouse actions.
    Runs at ~200 Hz in a daemon thread so it never blocks the camera loop.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.running = True

        # Smoothed cursor position (screen coords)
        self._sx, self._sy = SCREEN_W / 2, SCREEN_H / 2

        # Latest command from main thread (protected by lock)
        self._tx, self._ty = self._sx, self._sy
        self._idx_pinch = False
        self._ring_pinch = False
        self._has_hand = False
        self._scroll_active = False
        self._scroll_peace_y = 0.0
        self._velocity = 0.0

        # Internal state machine
        self._scroll_prev_y = 0.0
        self._scroll_accum = 0.0
        self._clicking = False
        self._freeze = False
        self._pinch_press_time = 0.0
        self._drag_started = False
        self._drag_active = False
        self._last_click_time = 0
        self._awaiting_double = False

        # Public read (thread-safe via lock)
        self.last_action = ""
        self._lock = threading.Lock()

    # ---- Public API (called from main thread) ----

    def push_state(self, tx: float, ty: float, idx_pinch: bool, ring_pinch: bool,
                   has_hand: bool, velocity: float,
                   scroll_active: bool = False, scroll_norm_y: float = 0.0):
        with self._lock:
            self._tx, self._ty = tx, ty
            self._idx_pinch = idx_pinch
            self._ring_pinch = ring_pinch
            self._has_hand = has_hand
            self._velocity = velocity
            self._scroll_active = scroll_active
            if scroll_active:
                self._scroll_peace_y = scroll_norm_y

    def get_pos(self) -> Tuple[int, int]:
        return int(self._sx), int(self._sy)

    def pop_action(self) -> str:
        with self._lock:
            a = self.last_action
            if a:
                self.last_action = ""
            return a

    # ---- Thread body ----

    def run(self):
        while self.running:
            with self._lock:
                tx, ty = self._tx, self._ty
                idx_p, ring_p = self._idx_pinch, self._ring_pinch
                hand = self._has_hand
                vel = self._velocity
                scroll = self._scroll_active
                peace_y = self._scroll_peace_y if scroll else 0.0

            pinch_now = idx_p or ring_p

            try:
                if hand and scroll:
                    self._handle_scroll(peace_y)
                elif hand and not scroll:
                    self._handle_move_click(tx, ty, idx_p, ring_p, pinch_now, vel)
                else:
                    self._handle_no_hand()
            except Exception:
                # In case pyautogui throws (e.g. permission issues), keep going
                pass

            time.sleep(0.005)

    # ---- Internal handlers ----

    def _handle_scroll(self, peace_y: float):
        self._freeze = True
        self._drag_active = False
        self._drag_started = False
        if self._scroll_prev_y == 0.0:
            self._scroll_prev_y = peace_y
        else:
            delta = peace_y - self._scroll_prev_y
            self._scroll_accum += delta * config.scroll_speed
            amt = int(self._scroll_accum)
            if abs(amt) >= 1:
                accel = 1 + abs(amt) * config.scroll_accel
                px = int(amt * accel)
                if px != 0:
                    pyautogui.scroll(-px)
                    self._set_action(f"Scroll {px}")
                self._scroll_accum -= amt
            self._scroll_prev_y = peace_y
        self._clicking = False
        self._awaiting_double = False

    def _handle_move_click(self, tx: float, ty: float, idx_p: bool, ring_p: bool,
                           pinch_now: bool, vel: float):
        # --- Drag active ---
        if self._drag_active:
            if not self._freeze:
                self._move_cursor(tx, ty)
            if not pinch_now:
                pyautogui.mouseUp()
                self._drag_active = False
                self._drag_started = False
                self._clicking = False
                self._freeze = False
                self._set_action("Drop")
            return

        # --- Pinch pressed ---
        if pinch_now:
            now = time.time()
            if not self._clicking:
                self._clicking = True
                self._pinch_press_time = now
                self._freeze = True

                if ring_p:
                    pyautogui.rightClick()
                    self._set_action("Right Click")
                    self._awaiting_double = False
                    self._clicking = False
                    self._freeze = False
                elif idx_p and vel <= config.click_velocity_limit:
                    if self._awaiting_double and (now - self._last_click_time) < config.double_click_window:
                        pyautogui.doubleClick()
                        self._set_action("Double Click")
                        self._awaiting_double = False
                        self._clicking = False
                        self._freeze = False
            else:
                # Already pressing — decide click vs drag
                if idx_p:
                    elapsed = now - self._pinch_press_time
                    if vel > config.click_velocity_limit and elapsed > config.drag_delay and not self._drag_active:
                        pyautogui.mouseDown()
                        self._drag_active = True
                        self._drag_started = True
                        self._freeze = False
                        self._set_action("Drag")
                    elif elapsed > config.pinch_hold_secs and not self._drag_active and not self._drag_started:
                        if vel <= config.click_velocity_limit or elapsed > 0.3:
                            pyautogui.click()
                            self._set_action("Click")
                            self._last_click_time = now
                            self._awaiting_double = True
                            self._drag_started = True
        # --- Released ---
        else:
            if self._clicking:
                self._clicking = False
                self._freeze = False
                if self._awaiting_double and (time.time() - self._last_click_time) > config.double_click_window:
                    self._awaiting_double = False
                self._drag_started = False

            if not self._freeze:
                self._move_cursor(tx, ty)

    def _handle_no_hand(self):
        self._scroll_prev_y = 0.0
        self._scroll_accum = 0.0
        self._freeze = False
        self._clicking = False
        self._awaiting_double = False
        if self._drag_active:
            pyautogui.mouseUp()
            self._drag_active = False
            self._drag_started = False
            self._set_action("Drop (hand lost)")

    # ---- Cursor movement ----

    def _move_cursor(self, tx: float, ty: float):
        """Velocity-aware smoothing with deadzone."""
        dx = tx - self._sx
        dy = ty - self._sy

        if abs(dx / SCREEN_W) < config.deadzone and abs(dy / SCREEN_H) < config.deadzone:
            return

        dx *= config.sensitivity
        dy *= config.sensitivity

        v = self._velocity
        smooth = min(config.smoothing_max, config.smoothing_base + v * config.smoothing_velocity_factor)
        self._sx += dx * smooth
        self._sy += dy * smooth
        self._sx = max(0, min(self._sx, SCREEN_W))
        self._sy = max(0, min(self._sy, SCREEN_H))

        pyautogui.moveTo(int(self._sx), int(self._sy))

    # ---- Helpers ----

    def _set_action(self, msg: str):
        with self._lock:
            self.last_action = msg

    def stop(self):
        self.running = False