"""Pure ctypes Win32 window enumeration and fast mss screen capture (DPI-aware)."""
from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

import cv2
import mss
import numpy as np

user32 = ctypes.windll.user32


def enable_dpi_awareness() -> None:
    """Ensure physical pixel coordinates match across Win32 API and mss on Windows 11 DPI scaling."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


enable_dpi_awareness()

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SW_RESTORE = 9


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int


@dataclass
class CapturedFrame:
    bgr: np.ndarray
    screen_left: int
    screen_top: int
    width: int
    height: int
    hwnd: Optional[int]

    def frame_to_screen(self, fx: int, fy: int) -> tuple[int, int]:
        return self.screen_left + int(fx), self.screen_top + int(fy)


def get_window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def get_client_screen_rect(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    """Return (left, top, width, height) of a window's client area in virtual screen pixels."""
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None
    rect = RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w < 100 or h < 100:
        return None
    pt = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y), int(w), int(h)


def is_window_foreground(hwnd: Optional[int]) -> bool:
    if hwnd is None:
        return True
    try:
        fg = user32.GetForegroundWindow()
        return int(fg) == int(hwnd)
    except Exception:
        return False


DEFAULT_EXCLUDE_TITLES: tuple[str, ...] = (
    "Alfa2 Asistan",
    "Alfa2 / Metin2 Vision Asistanı",
    "NVIDIA GeForce Overlay",
    "Windows Giriş Deneyimi",
    "Program Manager",
)

_BROWSER_HELPER_WORDS: tuple[str, ...] = (
    "opera",
    "chrome",
    "edge",
    "firefox",
    "brave",
    "discord",
    "asistan",
)


def bring_window_to_front(hwnd: Optional[int]) -> bool:
    if not hwnd or not user32.IsWindow(hwnd):
        return False
    kernel32 = ctypes.windll.kernel32
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, 5)  # SW_SHOW

        fg = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = False
        try:
            if fg and fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return True
    except Exception:
        return False


def list_open_windows(
    exclude_titles: tuple[str, ...] = DEFAULT_EXCLUDE_TITLES,
    exclude_hwnd: Optional[int] = None,
) -> list[WindowInfo]:
    windows: list[WindowInfo] = []

    def _callback(hwnd: int, _lparam: int) -> bool:
        if exclude_hwnd is not None and int(hwnd) == int(exclude_hwnd):
            return True
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title = get_window_title(hwnd)
        if not title:
            return True
        title_l = title.lower()
        for ex in exclude_titles:
            if ex.lower() in title_l:
                return True
        rect = get_client_screen_rect(hwnd)
        if rect is None:
            return True
        left, top, w, h = rect
        if w < 400 or h < 300:
            return True
        windows.append(WindowInfo(hwnd=int(hwnd), title=title, left=left, top=top, width=w, height=h))
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    return windows


def choose_best_window_index(windows: list[WindowInfo], hint: str = "Alfa2") -> int:
    """Rank open windows so the exact game window beats browser tabs/overlays."""
    if not windows:
        return 0
    hint_l = (hint or "Alfa2").strip().lower()
    best_idx = 0
    best_key = (-1, -1)
    for idx, win in enumerate(windows):
        tl = win.title.strip().lower()
        area = win.width * win.height
        if tl == hint_l:
            tier = 3
        elif hint_l in tl and not any(bw in tl for bw in _BROWSER_HELPER_WORDS):
            tier = 2
        elif hint_l in tl:
            tier = 1
        else:
            tier = 0
        key = (tier, area)
        if key > best_key:
            best_key = key
            best_idx = idx
    return best_idx


def find_window_by_hint(
    hint: str,
    exclude_titles: tuple[str, ...] = DEFAULT_EXCLUDE_TITLES,
) -> Optional[WindowInfo]:
    hint_l = (hint or "").strip().lower()
    if not hint_l:
        return None
    wins = list_open_windows(exclude_titles=exclude_titles)
    if not wins:
        return None
    idx = choose_best_window_index(wins, hint_l)
    return wins[idx] if hint_l in wins[idx].title.lower() else None


class WindowCapture:
    """Thread-safe fast screen capture for either a specific Win32 window or primary monitor."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> mss.mss:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def capture(self, hwnd: Optional[int] = None) -> Optional[CapturedFrame]:
        sct = self._get_sct()
        if hwnd is not None:
            rect = get_client_screen_rect(hwnd)
            if rect is None:
                return None
            left, top, w, h = rect
            vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)

            x1 = max(vx, left)
            y1 = max(vy, top)
            x2 = min(vx + vw, left + w)
            y2 = min(vy + vh, top + h)
            if x2 - x1 < 100 or y2 - y1 < 100:
                return None
            region = {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}
        else:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            region = {
                "left": int(mon["left"]),
                "top": int(mon["top"]),
                "width": int(mon["width"]),
                "height": int(mon["height"]),
            }

        raw = sct.grab(region)
        # mss returns BGRA uint8 buffer; OpenCV SIMD BGRA->BGR is ~2.8x faster than strided numpy copy
        bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape(raw.height, raw.width, 4)
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return CapturedFrame(
            bgr=bgr,
            screen_left=region["left"],
            screen_top=region["top"],
            width=region["width"],
            height=region["height"],
            hwnd=hwnd,
        )

    def capture_bgra(self, hwnd: Optional[int] = None) -> Optional[tuple[np.ndarray, int, int, int, int, Optional[int]]]:
        """Fast raw BGRA grab without CPU BGRA->BGR conversion (used by async GPU-direct path)."""
        sct = self._get_sct()
        if hwnd is not None:
            rect = get_client_screen_rect(hwnd)
            if rect is None:
                return None
            left, top, w, h = rect
            vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
            x1 = max(vx, left)
            y1 = max(vy, top)
            x2 = min(vx + vw, left + w)
            y2 = min(vy + vh, top + h)
            if x2 - x1 < 100 or y2 - y1 < 100:
                return None
            region = {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}
        else:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            region = {
                "left": int(mon["left"]),
                "top": int(mon["top"]),
                "width": int(mon["width"]),
                "height": int(mon["height"]),
            }
        raw = sct.grab(region)
        bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape(raw.height, raw.width, 4).copy()
        return bgra, region["left"], region["top"], region["width"], region["height"], hwnd


class AsyncFrameGrabber:
    """Background producer thread overlapping mss screen capture (~20ms) with GPU inference (6-26ms)."""

    def __init__(self, capture: WindowCapture) -> None:
        self._capture = capture
        self._lock = threading.Lock()
        self._target_hwnd: Optional[int] = None
        self._active = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0
        self._last_consumed_seq = 0
        self._latest: Optional[tuple[np.ndarray, int, int, int, int, Optional[int]]] = None

    def set_target_hwnd(self, hwnd: Optional[int]) -> None:
        with self._lock:
            if hwnd != self._target_hwnd:
                self._target_hwnd = hwnd
                self._latest = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._active = True
            return
        self._stop.clear()
        self._active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._active = False

    def stop(self) -> None:
        self._active = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        import time

        while not self._stop.is_set():
            if not self._active:
                time.sleep(0.05)
                continue
            t_g = time.perf_counter()
            with self._lock:
                hwnd = self._target_hwnd
            try:
                pkt = self._capture.capture_bgra(hwnd)
            except Exception:
                pkt = None
            with self._lock:
                if hwnd == self._target_hwnd:
                    self._latest = pkt
                    self._seq += 1
            if pkt is None:
                time.sleep(0.08)
            else:
                # Pace background capture slightly above 20 FPS (~24 Hz) so the 20 FPS consumer never misses a beat
                rem = 0.042 - (time.perf_counter() - t_g)
                if rem > 0.004:
                    time.sleep(rem)

    def get_latest(self, wait_new_sec: float = 0.045) -> Optional[tuple[CapturedFrame, np.ndarray]]:
        """Return (CapturedFrame, bgra_array) waiting briefly for a fresh frame so FPS stays crisp."""
        import time

        deadline = time.perf_counter() + max(0.0, wait_new_sec)
        while not self._stop.is_set():
            with self._lock:
                pkt = self._latest
                seq = self._seq
            if pkt is not None and seq != self._last_consumed_seq:
                self._last_consumed_seq = seq
                bgra, left, top, w, h, hwnd = pkt
                bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                return CapturedFrame(bgr=bgr, screen_left=left, screen_top=top, width=w, height=h, hwnd=hwnd), bgra
            if time.perf_counter() >= deadline:
                break
            time.sleep(0.001)
        return None
