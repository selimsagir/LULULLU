"""Bot-Control / Anti-Bot Verification Guard (STRICTLY STOP-AND-ALARM ONLY).

This module NEVER clicks, types into, solves, or bypasses any verification or CAPTCHA dialog.
When a verification popup is detected (via user-saved header template or native Windows 11 Turkish OCR),
it immediately raises the alarm flag so the engine releases all inputs, pauses, plays an audible alert,
and saves a screenshot for the human user to handle manually.
"""
from __future__ import annotations

import io
import json
import logging
import math
import re
import struct
import subprocess
import threading
import time
import wave
import winsound
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import ALERTS_DIR, AppConfig, BASE_DIR, BOT_CHECK_TEMPLATES_DIR

logger = logging.getLogger("alfa2_vision")

_TR_FOLD = str.maketrans({
    "ç": "c",
    "Ç": "c",
    "ğ": "g",
    "Ğ": "g",
    "ı": "i",
    "İ": "i",
    "I": "i",
    "ö": "o",
    "Ö": "o",
    "ş": "s",
    "Ş": "s",
    "ü": "u",
    "Ü": "u",
})


def normalize_tr(text: str) -> str:
    return " ".join(text.translate(_TR_FOLD).lower().split())


_MONSTER_NAME_TOKENS: tuple[str, ...] = (
    "domuz",
    "yaban",
    "yabani",
    "ayi",
    "kaplan",
    "kurt",
    "okcu",
    "asker",
    "general",
    "kopek",
    "ordek",
    "maymun",
    "orumcek",
    "akrep",
    "yilan",
    "haydut",
    "buyucu",
    "muhafiz",
    "sovalye",
    "savasci",
    "dev ",
    "gulyabani",
    "iskelet",
    "kahverengi",
    "beyaz ",
    "kirmizi",
    "lanetli",
    "lanehi",
    "vahsi",
    "guclu",
    "cilgin",
    "boz ",
    "tigris",
    "lykos",
    "bera",
    "scrofa",
    "chuong",
    "mahon",
    "jinhee",
    "eunjung",
    "serang",
    "mijung",
    "goopae",
    "siyah ruzgar",
    "yeminli",
    "piyade",
    "usak",
    "deli",
    "deh",
    "oku",
    "olcu",
    "setaou",
    "golem",
    "yeti",
    "mistik",
    "avci",
    "komutan",
    "lider",
    "zombi",
    "kurbaga",
    "ac ",
)

_METIN_NAME_STEMS: tuple[str, ...] = (
    "metin",
    "metni",
    "metir",
    "metih",
    "mebni",
    "melin",
    "mctin",
    "mebn",
    "metn",
    "mdini",
    "mdin",
    "moni",
    "tasi",
    "savas",
    "dovus",
    "hirs",
    "siyah",
    "siydi",
    "karanlik",
    "karaahk",
    "karaa",
    "kiskanclik",
    "kiskanchk",
    "kiskan",
    "golge",
    "dayaniklilik",
    "dayanik",
    "seytan",
    "olum",
    "katil",
    "pung",
    "maan",
    "tuyoung",
    "jeon",
)


def classify_target_panel_name(raw_text: str) -> str:
    """Classify top-center target panel OCR text as METIN, NON_METIN, or UNKNOWN (blacklist-first)."""
    if not raw_text:
        return "UNKNOWN"
    cleaned = re.sub(r"[•·]+", "", raw_text)
    cleaned = cleaned.replace(".", " ")
    norm = normalize_tr(cleaned)
    if not norm:
        return "UNKNOWN"

    # Explicit monster blacklist first (prevents 'Siyah Ayı', 'Lanetli Ayı', etc. from matching Metin stems)
    padded = f" {norm} "
    has_strong_metin = any(tok in norm for tok in ("metin", "metni", "metir", "metih", "mdini", "mebni"))
    if not has_strong_metin:
        for mtok in _MONSTER_NAME_TOKENS:
            if mtok in padded:
                return "NON_METIN"

    # Fuzzy Metin stems (handles real Alfa2 WinRT OCR glitches)
    for tok in _METIN_NAME_STEMS:
        if tok in norm:
            return "METIN"
    words = set(re.split(r"[^a-z]+", norm))
    if words & {"sav", "say", "ruh", "siy"}:
        return "METIN"

    # Default safely to UNKNOWN (never false-reject garbled Metin stones!)
    return "UNKNOWN"


def parse_target_panel_hp_pct(raw_text: str) -> Optional[float]:
    """Parse target HP percentage from Alfa2 OCR text (prefers trailing match, handles '96100.0' glitch)."""
    if not raw_text:
        return None
    # Match trailing '%XX.X' or WinRT's '% -> 96' glitch (e.g. '96100.0', '9690.0'); ignore leading 'Lv.35 -> %35'
    cleaned = raw_text.strip()
    trailing_matches: list[float] = []
    for pat in (
        r"(?:^|\s)%\s*(\d{1,3}[.,]\d+)",
        r"(?:^|\s)(\d{1,3}[.,]\d+)\s*%",
        r"(?:^|\s)96(100[.,]0|[1-9]?\d[.,]\d)\b",
    ):
        for m in re.finditer(pat, cleaned):
            # Ignore 'Lv.35' misread as '%35' when followed by text and no decimal
            try:
                val = float(m.group(1).replace(",", "."))
                if 0.0 <= val <= 100.0:
                    trailing_matches.append(val)
            except ValueError:
                continue
    if trailing_matches:
        return trailing_matches[-1]
    # Strict integer fallback ONLY if positioned near end of string
    m_end = re.search(r"%\s*(\d{1,3})\s*$", cleaned)
    if m_end:
        try:
            val = float(m_end.group(1))
            if 0.0 <= val <= 100.0:
                return val
        except ValueError:
            pass
    return None


def build_alarm_wav_bytes() -> bytes:
    """Synthesize a loud in-memory 44.1 kHz 16-bit mono dual-tone siren (1050 / 1620 / 1050 Hz)."""
    sample_rate = 44100
    segments = [
        (1050.0, 0.24),
        (0.0, 0.04),
        (1620.0, 0.26),
        (0.0, 0.04),
        (1050.0, 0.24),
    ]
    frames = bytearray()
    for freq, dur in segments:
        n_samples = int(round(sample_rate * dur))
        if freq <= 0.0:
            frames.extend(b"\x00\x00" * n_samples)
            continue
        fade = min(n_samples // 6, int(sample_rate * 0.012))
        for i in range(n_samples):
            env = 1.0
            if fade > 0:
                if i < fade:
                    env = i / fade
                elif i >= n_samples - fade:
                    env = (n_samples - 1 - i) / fade
            val = int(round(29000.0 * env * math.sin(2.0 * math.pi * freq * (i / sample_rate))))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class WindowsOcrClient:
    """Persistent subprocess wrapper around tools/win_ocr_worker.ps1 (Windows 11 native tr OCR)."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.RLock()
        self._ready = False
        self.lang = ""
        self._worker_script = BASE_DIR / "tools" / "win_ocr_worker.ps1"
        self._next_start_retry_ts: float = 0.0
        self._warned_unavailable: bool = False

    def start(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._ready
            now = time.time()
            if now < self._next_start_retry_ts:
                return False
            if not self._worker_script.exists():
                self._next_start_retry_ts = now + 120.0
                if not self._warned_unavailable:
                    self._warned_unavailable = True
                    logger.warning("Windows OCR worker script missing: %s", self._worker_script)
                return False
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self._proc = subprocess.Popen(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(self._worker_script),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creation_flags,
                )
                ready_line = self._proc.stdout.readline() if self._proc.stdout else ""
                if ready_line:
                    info = json.loads(ready_line.strip())
                    self._ready = bool(info.get("ready", False))
                    self.lang = str(info.get("lang", ""))
                else:
                    self._ready = False
            except Exception as exc:
                self._ready = False
                if not self._warned_unavailable:
                    self._warned_unavailable = True
                    logger.warning("Windows OCR startup failed: %s", exc)
            if not self._ready:
                self._next_start_retry_ts = time.time() + 120.0
                if self._proc is not None:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                    self._proc = None
                if not self._warned_unavailable:
                    self._warned_unavailable = True
                    logger.warning("Windows OCR engine unavailable; backing off retries for 120s.")
            return self._ready

    def read_image_file(self, image_path: Path) -> str:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                if not self.start():
                    return ""
            if not self._ready or not self._proc or not self._proc.stdin or not self._proc.stdout:
                return ""
            try:
                self._proc.stdin.write(str(image_path) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    self._ready = False
                    return ""
                data = json.loads(line.strip())
                return str(data.get("text", "")) if data.get("ok") else ""
            except Exception:
                self._ready = False
                return ""

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write("EXIT\n")
                        self._proc.stdin.flush()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
            self._ready = False


class BotCheckGuard:
    """Two-layer passive watcher: fast OpenCV templates + background Windows 11 Turkish OCR."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._ocr = WindowsOcrClient()
        self._templates: list[tuple[str, np.ndarray]] = []
        self._probe_path = BASE_DIR / "captures" / ".ocr_probe.bmp"
        self._target_ocr_path = BASE_DIR / "captures" / ".target_ocr.bmp"
        self._target_ocr_lock = threading.Lock()

        self._lock = threading.RLock()
        self.triggered: bool = False
        self.trigger_reason: str = ""
        self.last_alert_image: Optional[Path] = None
        self.last_ocr_text: str = ""

        self._alarm_active = threading.Event()
        self._alarm_thread: Optional[threading.Thread] = None
        self._snooze_until_ts: float = 0.0
        self._alarm_wav: bytes = build_alarm_wav_bytes()

        self._ocr_busy = False
        self._last_ocr_ts = 0.0

        self.reload_templates()

    @property
    def is_alarm_ringing(self) -> bool:
        return self._alarm_active.is_set()

    def clear_snooze(self) -> None:
        self._snooze_until_ts = 0.0

    def reload_templates(self) -> int:
        BOT_CHECK_TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
        loaded: list[tuple[str, np.ndarray]] = []
        for p in sorted(BOT_CHECK_TEMPLATES_DIR.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0 and img.shape[0] >= 8 and img.shape[1] >= 8:
                loaded.append((p.name, img))
        with self._lock:
            self._templates = loaded
        return len(loaded)

    def _normalized_keywords(self) -> list[str]:
        return [normalize_tr(k) for k in self.config.bot_check_keywords if k.strip()]

    def _match_text(self, raw_text: str) -> Optional[str]:
        norm = normalize_tr(raw_text)
        if not norm:
            return None
        for kw in self._normalized_keywords():
            if kw and kw in norm:
                return f"OCR anahtar kelime: '{kw}'"
        # Secondary heuristic: prompt combination like "tikla" + ("resim" / "rakam" / "sekil" / color / shape)
        click_hit = any(w in norm for w in ("tikla", "tiklayin", "sec"))
        color_or_shape = (
            "yesil", "kirmizi", "mavi", "sari", "mor", "turuncu", "pembe", "beyaz",
            "ucgen", "kare", "daire", "cember", "yildiz", "besgen", "altigen", "dikdortgen", "sekil", "sekle",
        )
        cs_hit = next((w for w in color_or_shape if w in norm), None)
        if click_hit and cs_hit:
            return f"OCR şekil/renk doğrulama: '{cs_hit}'"
        secondary_hits = [w for w in ("tikla", "resim", "rakam", "sekil", "sayiyi", "yaziniz") if w in norm]
        if len(secondary_hits) >= 2:
            return f"OCR doğrulama ifadesi: {', '.join(secondary_hits)}"
        return None

    def _check_alfa2_modal_box(self, frame_bgr: np.ndarray) -> Optional[str]:
        """Fast (<1 ms) visual detector for Alfa2's centered dark verification modal box."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if w < 640 or h < 400:
            return None
        u = max(0.5, min(w / 1920.0, h / 1032.0))
        cx, cy = w // 2, h // 2

        vy1, vy2 = max(0, int(cy - 180 * u)), min(h, int(cy + 140 * u))
        hx1, hx2 = max(0, int(cx - 140 * u)), min(w, int(cx + 140 * u))
        lx1, lx2 = max(0, int(cx - 210 * u)), max(1, int(cx - 110 * u))
        rx1, rx2 = min(w - 1, int(cx + 110 * u)), min(w, int(cx + 210 * u))
        ty1, ty2 = max(0, int(cy - 260 * u)), max(1, int(cy - 140 * u))
        by1, by2 = min(h - 1, int(cy + 90 * u)), min(h, int(cy + 200 * u))
        vh = vy2 - vy1
        hw = hx2 - hx1
        if vh < 80 or hw < 80 or lx2 <= lx1 or rx2 <= rx1 or ty2 <= ty1 or by2 <= by1:
            return None

        # Only convert the compact central bounding box to gray/HSV (<0.5 ms)
        ry1, ry2 = max(0, ty1 - 2), min(h, by2 + 2)
        cx1, cx2 = max(0, lx1 - 2), min(w, rx2 + 2)
        sub_bgr = frame_bgr[ry1:ry2, cx1:cx2]
        sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(sub_gray, cv2.CV_16S, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(sub_gray, cv2.CV_16S, 0, 1, ksize=3))

        l_edge = (gx[vy1 - ry1 : vy2 - ry1, lx1 - cx1 : lx2 - cx1] > 60).sum(axis=0)
        r_edge = (gx[vy1 - ry1 : vy2 - ry1, rx1 - cx1 : rx2 - cx1] > 60).sum(axis=0)
        t_edge = (gy[ty1 - ry1 : ty2 - ry1, hx1 - cx1 : hx2 - cx1] > 60).sum(axis=1)
        b_edge = (gy[by1 - ry1 : by2 - ry1, hx1 - cx1 : hx2 - cx1] > 60).sum(axis=1)

        l_max = int(l_edge.max())
        r_max = int(r_edge.max())
        t_max = int(t_edge.max())
        b_max = int(b_edge.max())
        if l_max < int(0.50 * vh) or r_max < int(0.50 * vh):
            return None
        if t_max < int(0.85 * hw) or b_max < int(0.30 * hw):
            return None

        box_w = (rx1 + int(np.argmax(r_edge))) - (lx1 + int(np.argmax(l_edge)))
        if not (240.0 * u <= box_w <= 370.0 * u):
            return None

        px1, px2 = max(0, int(cx - 135 * u)) - cx1, min(w, int(cx + 135 * u)) - cx1
        py1, py2 = max(0, int(cy - 80 * u)) - ry1, min(h, int(cy + 115 * u)) - ry1
        if px2 <= px1 or py2 <= py1:
            return None
        hsv = cv2.cvtColor(sub_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2HSV)
        dark_lowsat = float(np.mean((hsv[:, :, 2] < 55) & (hsv[:, :, 1] < 90)))
        if dark_lowsat < 0.06:
            return None

        return f"Görsel doğrulama penceresi algılandı (w={box_w}, koyu={dark_lowsat:.2f})"

    def _check_templates(self, frame_bgr: np.ndarray) -> Optional[str]:
        with self._lock:
            templates = list(self._templates)
        if not templates:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape[:2]
        for name, tmpl in templates:
            th, tw = tmpl.shape[:2]
            if th >= fh or tw >= fw:
                continue
            res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if max_val >= 0.83:
                return f"Şablon eşleşmesi: '{name}' ({max_val:.2f})"
        return None

    def _extract_ocr_crop(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        # Focused center modal region (strictly above bottom global chat at y=84%..96%)
        x1, x2 = int(w * 0.18), int(w * 0.82)
        y1, y2 = int(h * 0.12), int(h * 0.74)
        crop = frame_bgr[y1:y2, x1:x2] if (x2 - x1 > 100 and y2 - y1 > 100) else frame_bgr
        if crop.shape[1] > 1000:
            scale = 1000.0 / crop.shape[1]
            crop = cv2.resize(crop, (1000, max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        return crop

    def ocr_small_crop(self, crop_bgr: np.ndarray) -> str:
        """Thread-safe fast OCR on a small UI crop using the shared WinRT worker."""
        if crop_bgr is None or crop_bgr.size == 0:
            return ""
        with self._target_ocr_lock:
            self._target_ocr_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self._target_ocr_path), crop_bgr)
            return self._ocr.read_image_file(self._target_ocr_path)

    def _run_ocr_on_frame(self, frame_bgr: np.ndarray) -> Optional[str]:
        crop = self._extract_ocr_crop(frame_bgr)
        self._probe_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self._probe_path), crop)
        text = self._ocr.read_image_file(self._probe_path)
        self.last_ocr_text = text
        match = self._match_text(text)
        if match:
            return match

        # Also inspect bottom system-chat notification line for bot-check warnings
        h, w = frame_bgr.shape[:2]
        if h >= 300 and w >= 500:
            sy1, sy2 = int(h * 0.88), int(h * 0.97)
            sx1, sx2 = int(w * 0.30), int(w * 0.72)
            chat_crop = frame_bgr[sy1:sy2, sx1:sx2]
            if chat_crop.size > 0:
                cv2.imwrite(str(self._probe_path), chat_crop)
                chat_text = self._ocr.read_image_file(self._probe_path)
                chat_norm = normalize_tr(chat_text)
                for phrase in ("soruyu cevaplayana kadar", "canavarlara vuramazsin", "bir suredir canavar kesiyorsun"):
                    if phrase in chat_norm:
                        self.last_ocr_text = f"{text} | {chat_text}".strip(" |")
                        return f"Sistem mesajı (bot kontrol): '{phrase}'"
        return None

    def _raise_alarm(self, reason: str, frame_bgr: np.ndarray, silent: bool = False) -> None:
        ALERTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        alert_path = ALERTS_DIR / f"alarm_{stamp}.png"
        try:
            cv2.imwrite(str(alert_path), frame_bgr)
        except Exception:
            alert_path = None
        with self._lock:
            self.triggered = True
            self.trigger_reason = reason
            self.last_alert_image = alert_path
        if not silent and self.config.alarm_sound_enabled:
            self.start_sound_alarm()

    def check_frame_async(self, frame_bgr: np.ndarray) -> bool:
        """Non-blocking check called every frame; returns True if alarm is active."""
        if self.triggered:
            return True
        if time.time() < self._snooze_until_ts:
            return False
        if frame_bgr is None or frame_bgr.size == 0:
            return False

        # Layer 1a: Instant Alfa2 centered verification modal box check (<1 ms)
        modal_reason = self._check_alfa2_modal_box(frame_bgr)
        if modal_reason:
            self._raise_alarm(modal_reason, frame_bgr)
            return True

        # Layer 1b: Instant template check (<3ms)
        tmpl_reason = self._check_templates(frame_bgr)
        if tmpl_reason:
            self._raise_alarm(tmpl_reason, frame_bgr)
            return True

        # Layer 2: Background OCR check every ocr_check_interval_sec
        now = time.time()
        if not self._ocr_busy and (now - self._last_ocr_ts) >= max(0.5, float(self.config.ocr_check_interval_sec)):
            self._ocr_busy = True
            self._last_ocr_ts = now
            # Avoid 6 MB full-frame copy on the hot loop (captured.bgr is immutable per capture)
            frame_ref = frame_bgr

            def _worker() -> None:
                try:
                    reason = self._run_ocr_on_frame(frame_ref)
                    if reason and not self.triggered:
                        self._raise_alarm(reason, frame_ref)
                finally:
                    self._ocr_busy = False

            threading.Thread(target=_worker, daemon=True).start()

        return self.triggered

    def check_frame_sync(self, frame_bgr: np.ndarray, silent: bool = True) -> bool:
        """Synchronous check for --self-test and manual verification."""
        if frame_bgr is None or frame_bgr.size == 0:
            return False
        modal_reason = self._check_alfa2_modal_box(frame_bgr)
        if modal_reason:
            self._raise_alarm(modal_reason, frame_bgr, silent=silent)
            return True
        tmpl_reason = self._check_templates(frame_bgr)
        if tmpl_reason:
            self._raise_alarm(tmpl_reason, frame_bgr, silent=silent)
            return True
        ocr_reason = self._run_ocr_on_frame(frame_bgr)
        if ocr_reason:
            self._raise_alarm(ocr_reason, frame_bgr, silent=silent)
            return True
        return False

    def _play_siren_once(self) -> None:
        try:
            winsound.PlaySound(self._alarm_wav, winsound.SND_MEMORY)
        except Exception:
            try:
                winsound.Beep(1050, 260)
                winsound.Beep(1620, 280)
                winsound.Beep(1050, 260)
            except Exception:
                pass

    def start_sound_alarm(self) -> None:
        if self._alarm_active.is_set():
            return
        self._alarm_active.set()

        def _beep_loop() -> None:
            while self._alarm_active.is_set():
                self._play_siren_once()
                for _ in range(10):
                    if not self._alarm_active.is_set():
                        break
                    time.sleep(0.1)

        self._alarm_thread = threading.Thread(target=_beep_loop, daemon=True)
        self._alarm_thread.start()

    def play_test_beep(self) -> None:
        threading.Thread(target=self._play_siren_once, daemon=True).start()

    def acknowledge_and_reset(self, snooze_sec: float = 25.0) -> None:
        self._alarm_active.clear()
        try:
            winsound.PlaySound(None, 0)
        except Exception:
            pass
        with self._lock:
            self.triggered = False
            self.trigger_reason = ""
            self._snooze_until_ts = (time.time() + snooze_sec) if snooze_sec > 0 else 0.0

    def shutdown(self) -> None:
        self._alarm_active.clear()
        try:
            winsound.PlaySound(None, 0)
        except Exception:
            pass
        self._ocr.close()
        try:
            self._probe_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            self._target_ocr_path.unlink(missing_ok=True)
        except Exception:
            pass
