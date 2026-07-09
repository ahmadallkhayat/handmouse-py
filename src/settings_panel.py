"""
Standalone settings window that runs alongside the camera feed.
Press C to open/close it.

All sliders update config.py live — changes take effect immediately.
"""

import threading
from typing import Optional

import cv2
import numpy as np

from src.config import config


# ---- Layout geometry ----

WIN_W = 350
WIN_H = 480
SLIDER_H = 40
SLIDER_GAP = 2
SLIDER_BAR_H = 6
SLIDER_KNOB_R = 7
FONT = cv2.FONT_HERSHEY_SIMPLEX
BTN_H = 28


class Slider:
    def __init__(self, label: str, getter, setter, vmin: float, vmax: float,
                 fmt: str = "{:.2f}"):
        self.label = label
        self.getter = getter
        self.setter = setter
        self.vmin = vmin
        self.vmax = vmax
        self.fmt = fmt
        self.x = 0; self.y = 0; self.w = 0

    def layout(self, ox: int, oy: int, width: int):
        self.x = ox + 10; self.y = oy; self.w = width - 20

    def hit_test(self, mx: int, my: int) -> bool:
        bar_y = self.y + 22
        return (self.x <= mx <= self.x + self.w and
                bar_y - 6 <= my <= bar_y + SLIDER_BAR_H + 6)

    def set_from_mouse(self, mx: int):
        norm = max(0.0, min(1.0, (mx - self.x) / max(self.w, 1)))
        self.setter(self.vmin + norm * (self.vmax - self.vmin))

    def draw(self, img: np.ndarray):
        val = self.getter()
        norm = max(0.0, min(1.0, (val - self.vmin) / max(self.vmax - self.vmin, 0.001)))
        # Label
        cv2.putText(img, self.label, (self.x, self.y + 12),
                    FONT, 0.4, (220, 220, 220), 1)
        # Value
        vt = self.fmt.format(val)
        (tw, _), _ = cv2.getTextSize(vt, FONT, 0.4, 1)
        cv2.putText(img, vt, (self.x + self.w - tw, self.y + 12),
                    FONT, 0.4, (255, 255, 0), 1)
        # Bar bg
        by = self.y + 22
        cv2.rectangle(img, (self.x, by), (self.x + self.w, by + SLIDER_BAR_H),
                      (50, 50, 50), -1)
        # Bar fill
        fx = int(self.x + norm * self.w)
        cv2.rectangle(img, (self.x, by), (fx, by + SLIDER_BAR_H),
                      (0, 140, 255), -1)
        # Knob
        cv2.circle(img, (fx, by + SLIDER_BAR_H // 2), SLIDER_KNOB_R,
                   (200, 200, 200), 2)
        cv2.circle(img, (fx, by + SLIDER_BAR_H // 2), SLIDER_KNOB_R - 2,
                   (255, 255, 255), -1)


class ToggleButton:
    def __init__(self, label: str, getter, setter,
                 on_color=(0, 180, 0), off_color=(60, 60, 60)):
        self.label = label
        self.getter = getter; self.setter = setter
        self.on_color = on_color; self.off_color = off_color
        self.x = 0; self.y = 0; self.w = 0

    def layout(self, ox: int, oy: int, width: int):
        self.x = ox + 10; self.y = oy; self.w = width - 20

    def hit_test(self, mx: int, my: int) -> bool:
        return (self.x <= mx <= self.x + self.w and
                self.y <= my <= self.y + BTN_H)

    def toggle(self):
        self.setter(not self.getter())

    def draw(self, img: np.ndarray):
        on = self.getter()
        c = self.on_color if on else self.off_color
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + BTN_H),
                      c, -1)
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + BTN_H),
                      (180, 180, 180), 1)
        s = "ON" if on else "OFF"
        cv2.putText(img, f"  {self.label}: {s}", (self.x + 6, self.y + 19),
                    FONT, 0.4, (255, 255, 255), 1)


def _mouse_callback(event, x, y, flags, param):
    """Static callback: param is the SettingsPanelWindow instance."""
    panel = param
    if event == cv2.EVENT_LBUTTONDOWN:
        for tb in panel._toggles:
            if tb.hit_test(x, y):
                tb.toggle(); return
        for s in panel._sliders:
            if s.hit_test(x, y):
                panel._drag = s; s.set_from_mouse(x); return
    elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
        if panel._drag:
            panel._drag.set_from_mouse(x)
    elif event == cv2.EVENT_LBUTTONUP:
        panel._drag = None


class SettingsPanelWindow:
    """
    Standalone settings window. Creates its own OpenCV window.
    """

    def __init__(self):
        self.win_name = "Hand Tracker - Settings"
        self.visible = False
        self._drag: Optional[Slider] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        self._sliders = [
            Slider("Zone", lambda: config.cursor_zone_scale,
                   lambda v: setattr(config, 'cursor_zone_scale', max(0.2, min(3.0, v))),
                   0.2, 3.0, "{:.2f}x"),
            Slider("Sensitivity", lambda: config.sensitivity,
                   lambda v: setattr(config, 'sensitivity', max(0.2, min(3.0, v))),
                   0.2, 3.0, "{:.1f}x"),
            Slider("Pinch Threshold", lambda: config.pinch_threshold,
                   lambda v: setattr(config, 'pinch_threshold', max(0.01, min(0.15, v))),
                   0.01, 0.15, "{:.3f}"),
            Slider("Smoothing", lambda: config.smoothing_base,
                   lambda v: setattr(config, 'smoothing_base', max(0.05, min(0.8, v))),
                   0.05, 0.8, "{:.2f}"),
            Slider("Scroll Speed", lambda: config.scroll_speed,
                   lambda v: setattr(config, 'scroll_speed', max(50, min(2000, v))),
                   50, 2000, "{:.0f}"),
        ]

        self._toggles = [
            ToggleButton("HD Mode", lambda: config.hd_mode,
                         lambda v: setattr(config, 'hd_mode', v),
                         on_color=(0, 140, 200), off_color=(60, 60, 60)),
            ToggleButton("Mouse Mode", lambda: config.mouse_on if hasattr(config, 'mouse_on') else False,
                         lambda v: setattr(config, 'mouse_on', v),
                         on_color=(0, 180, 0)),
            ToggleButton("Filter CLAHE", lambda: config.filter_mode >= 1,
                         lambda v: setattr(config, 'filter_mode', 1 if v else 0),
                         on_color=(0, 180, 200), off_color=(60, 60, 60)),
            ToggleButton("Filter Bilateral", lambda: config.filter_mode >= 2,
                         lambda v: setattr(config, 'filter_mode', 2 if v else 0),
                         on_color=(0, 200, 180), off_color=(60, 60, 60)),
        ]

    def _build_frame(self) -> np.ndarray:
        """Render the settings window content."""
        img = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        img[:] = (22, 22, 32)

        # Title bar
        cv2.rectangle(img, (0, 0), (WIN_W, 35), (40, 40, 60), -1)
        cv2.putText(img, "⚙ HAND TRACKER SETTINGS", (10, 24),
                    FONT, 0.5, (200, 200, 255), 1)
        cv2.line(img, (0, 35), (WIN_W, 35), (70, 70, 100), 1)

        # Sliders
        cy = 48
        for s in self._sliders:
            s.layout(0, cy, WIN_W)
            s.draw(img)
            cy += SLIDER_H + SLIDER_GAP

        # Separator
        cy += 6
        cv2.line(img, (10, cy), (WIN_W - 10, cy), (60, 60, 80), 1)
        cy += 14

        # Toggles
        for tb in self._toggles:
            tb.layout(0, cy, WIN_W)
            tb.draw(img)
            cy += BTN_H + 4

        # Footer
        cy += 10
        cv2.putText(img, "Press C in camera window to toggle this panel",
                    (10, cy + 10), FONT, 0.35, (100, 100, 120), 1)

        # Status bar at bottom
        status_y = WIN_H - 30
        cv2.rectangle(img, (0, status_y), (WIN_W, WIN_H), (30, 30, 45), -1)
        z = config.cursor_zone_scale
        s = config.sensitivity
        cv2.putText(img, f"Zone:{z:.2f}x  Sens:{s:.1f}x  FPS snapshot",
                    (10, status_y + 20), FONT, 0.35, (140, 140, 160), 1)

        return img

    def _run(self):
        """Thread loop: show the settings window."""
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win_name, WIN_W, WIN_H)
        cv2.setMouseCallback(self.win_name, _mouse_callback, self)

        while self._running:
            frame = self._build_frame()
            with self._lock:
                self._frame = frame.copy()
            cv2.imshow(self.win_name, frame)
            k = cv2.waitKey(30) & 0xFF
            # Close window on Escape or if main thread signals stop
            if k == 27:  # Escape
                self.visible = False
                break

        cv2.destroyWindow(self.win_name)

    def toggle(self):
        """Show or hide the settings window."""
        if self.visible:
            self.visible = False
            self._running = False
            if self._thread and self._thread.is_alive():
                self._thread.join(0.5)
            try:
                cv2.destroyWindow(self.win_name)
            except cv2.error:
                pass  # Window already closed
        else:
            self.visible = True
            self._running = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()


# Singleton
settings_panel = SettingsPanelWindow()