"""Pure user-space Win32 ctypes SendInput mouse/keyboard controller with strict safety interlocks."""
from __future__ import annotations

import ctypes
import random
import threading
import time
from ctypes import wintypes
from typing import Optional

from .window_capture import is_window_foreground

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_SCANCODE = 0x0008
KEYEVENTF_KEYUP = 0x0002

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

VK_CODES: dict[str, int] = {
    "q": 0x51,
    "e": 0x45,
    "w": 0x57,
    "a": 0x41,
    "s": 0x53,
    "d": 0x44,
    "h": 0x48,
    "j": 0x4A,
    "m": 0x4D,
    "numpad7": 0x67,
    "numpad8": 0x68,
    "num7": 0x67,
    "num8": 0x68,
    "z": 0x5A,
    "space": 0x20,
    "grave": 0xC0,  # '"' / '`' loot key on TR/US keyboards
    "1": 0x31,
    "2": 0x32,
    "3": 0x33,
    "4": 0x34,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "ctrl": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
    "ESC": 0x1B,
}


class FailsafeTriggered(Exception):
    """Raised when user moves cursor into top-left corner emergency failsafe or focus is lost."""


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


def is_key_pressed(vk_name: str) -> bool:
    vk = VK_CODES.get(vk_name)
    if vk is None:
        vk = VK_CODES.get(vk_name.lower()) or VK_CODES.get(vk_name.upper())
    if vk is None:
        return False
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def has_modifier_pressed() -> bool:
    return is_key_pressed("ctrl") or is_key_pressed("alt")


def get_cursor_pos() -> tuple[int, int]:
    pt = POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def _send_inputs(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(INPUT))


def _screen_to_abs(x: int, y: int) -> tuple[int, int]:
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    ax = int(round(((x - vx) * 65535.0) / max(1, vw - 1)))
    ay = int(round(((y - vy) * 65535.0) / max(1, vh - 1)))
    return max(0, min(65535, ax)), max(0, min(65535, ay))


class InputController:
    """User-space mouse and keyboard controller with corner failsafe, focus check, and key tracking."""

    def __init__(self) -> None:
        self._held_scancodes: set[int] = set()
        self._right_mouse_down = False
        self._lock = threading.Lock()
        self.abort_event = threading.Event()

    def check_safety(self, target_hwnd: Optional[int]) -> None:
        if self.abort_event.is_set():
            raise FailsafeTriggered("Durdurma istendi.")
        cx, cy = get_cursor_pos()
        if cx <= 8 and cy <= 8:
            raise FailsafeTriggered("Sol üst köşe acil durdurma (Failsafe) tetiklendi.")
        if target_hwnd is not None and not is_window_foreground(target_hwnd):
            raise FailsafeTriggered("Oyun penceresi odaktan çıktı; güvenlik için duraklatıldı.")

    def _sleep_checked(self, duration: float, target_hwnd: Optional[int]) -> None:
        end_ts = time.perf_counter() + max(0.0, duration)
        while time.perf_counter() < end_ts:
            self.check_safety(target_hwnd)
            time.sleep(min(0.025, max(0.001, end_ts - time.perf_counter())))

    def _key_scancode(self, key_name: str) -> int:
        vk = VK_CODES.get(key_name.lower())
        if vk is None:
            vk = VK_CODES.get(key_name, 0)
        if not vk:
            return 0
        return int(user32.MapVirtualKeyW(vk, 0))

    def move_mouse_smooth(self, tx: int, ty: int, target_hwnd: Optional[int], duration: float = 0.09) -> None:
        self.check_safety(target_hwnd)
        sx, sy = get_cursor_pos()
        steps = max(4, int(duration / 0.012))
        for i in range(1, steps + 1):
            self.check_safety(target_hwnd)
            t = i / steps
            # Smoothstep interpolation
            ease = t * t * (3.0 - 2.0 * t)
            nx = int(round(sx + (tx - sx) * ease))
            ny = int(round(sy + (ty - sy) * ease))
            ax, ay = _screen_to_abs(nx, ny)
            inp = INPUT(
                type=INPUT_MOUSE,
                mi=MOUSEINPUT(
                    dx=ax,
                    dy=ay,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=None,
                ),
            )
            _send_inputs(inp)
            time.sleep(duration / steps)

    def left_click(
        self,
        screen_x: int,
        screen_y: int,
        target_hwnd: Optional[int],
        jitter_px: int = 6,
        clicks: int = 2,
        fast: bool = False,
    ) -> None:
        jx = random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0
        jy = random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0
        tx, ty = screen_x + jx, screen_y + jy
        move_dur = random.uniform(0.030, 0.045) if fast else random.uniform(0.06, 0.13)
        self.move_mouse_smooth(tx, ty, target_hwnd, duration=move_dur)
        for idx in range(max(1, clicks)):
            self.check_safety(target_hwnd)
            down = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, None))
            up = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, None))
            _send_inputs(down)
            time.sleep(random.uniform(0.020, 0.035) if fast else random.uniform(0.035, 0.075))
            _send_inputs(up)
            if idx + 1 < clicks:
                gap = random.uniform(0.035, 0.055) if fast else random.uniform(0.07, 0.13)
                self._sleep_checked(gap, target_hwnd)

    def right_drag_camera(self, center_x: int, center_y: int, dx: int, target_hwnd: Optional[int], duration: float = 0.28) -> None:
        self.move_mouse_smooth(center_x, center_y, target_hwnd, duration=0.06)
        self.check_safety(target_hwnd)
        with self._lock:
            _send_inputs(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_RIGHTDOWN, 0, None)))
            self._right_mouse_down = True
        try:
            self.move_mouse_smooth(center_x + dx, center_y, target_hwnd, duration=duration)
        finally:
            with self._lock:
                _send_inputs(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_RIGHTUP, 0, None)))
                self._right_mouse_down = False

    def key_down(self, key_name: str, target_hwnd: Optional[int]) -> None:
        self.check_safety(target_hwnd)
        sc = self._key_scancode(key_name)
        if not sc:
            return
        with self._lock:
            _send_inputs(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, sc, KEYEVENTF_SCANCODE, 0, None)))
            self._held_scancodes.add(sc)

    def key_up(self, key_name: str) -> None:
        sc = self._key_scancode(key_name)
        if not sc:
            return
        with self._lock:
            _send_inputs(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, sc, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, None)))
            self._held_scancodes.discard(sc)

    def hold_key(self, key_name: str, duration: float, target_hwnd: Optional[int]) -> None:
        self.key_down(key_name, target_hwnd)
        try:
            self._sleep_checked(duration, target_hwnd)
        finally:
            self.key_up(key_name)

    def tap_key(self, key_name: str, target_hwnd: Optional[int]) -> None:
        if not key_name or key_name == "none":
            return
        self.hold_key(key_name, random.uniform(0.04, 0.08), target_hwnd)

    def release_all(self) -> None:
        with self._lock:
            for sc in list(self._held_scancodes):
                try:
                    _send_inputs(INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(0, sc, KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP, 0, None)))
                except Exception:
                    pass
            self._held_scancodes.clear()
            if self._right_mouse_down:
                try:
                    _send_inputs(INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_RIGHTUP, 0, None)))
                except Exception:
                    pass
                self._right_mouse_down = False
