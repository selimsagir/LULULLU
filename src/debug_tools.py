"""Live debug data for the Hata Ayıklama window: internal-state rows and an event timeline.

Everything here is read-only with respect to the engine; a failure in this module must never stop farming.
"""
from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from typing import Any, Optional

# (section, label, value, warn) -- warn=True rows are highlighted in the window
DebugRow = tuple[str, str, str, bool]

_NUM_RE = re.compile(r"[\d.,]+")


class DebugEventLog(logging.Handler):
    """Thread-safe timeline of state changes and log lines (newest last)."""

    def __init__(self, maxlen: int = 400) -> None:
        super().__init__(level=logging.INFO)
        self._events: deque[tuple[float, str, str]] = deque(maxlen=maxlen)  # (ts, kind, text)
        self._last_state_key: str = ""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            kind = "UYARI" if record.levelno >= logging.WARNING else "LOG"
            self._events.append((record.created, kind, record.getMessage()))
        except Exception:
            pass

    def note_state(self, mode: str, farm_state: str, sub_state: str) -> None:
        """Record a line whenever the state text changes (numbers ignored so timers do not spam)."""
        key = f"{mode}|{farm_state}|{_NUM_RE.sub('#', sub_state)}"
        if key == self._last_state_key:
            return
        self._last_state_key = key
        self._events.append((time.time(), "DURUM", f"[{farm_state}] {sub_state}"))

    def lines(self) -> list[str]:
        out = []
        for ts, kind, text in list(self._events):
            stamp = time.strftime("%H:%M:%S", time.localtime(ts)) + f".{int((ts % 1) * 10)}"
            out.append(f"{stamp}  {kind:<5}  {text}")
        return out

    def clear(self) -> None:
        self._events.clear()
        self._last_state_key = ""


def _yn(flag: Any) -> str:
    return "EVET" if flag else "hayır"


def _xy(value: Optional[tuple]) -> str:
    return f"({int(value[0])}, {int(value[1])})" if value else "—"


def collect_debug_rows(
    engine: Any,
    captured: Any,
    dets: list,
    chosen: Any,
    target_status: Any,
    world_scrolling: bool,
    center_combat_active: bool,
    fps: float,
    infer_ms: float,
) -> list[DebugRow]:
    """Build the full list of rows shown in the debug window from one engine loop iteration."""
    now = time.time()
    nav = engine.navigator
    cfg = engine.config
    rows: list[DebugRow] = []

    def add(section: str, label: str, value: Any, warn: bool = False) -> None:
        rows.append((section, label, str(value), bool(warn)))

    # --- Genel
    add("GENEL", "Mod", engine.mode)
    add("GENEL", "Hedef türü", cfg.farm_target_mode)
    add("GENEL", "Aşama", engine._farm_state)
    add("GENEL", "Durum", engine.sub_state)
    add("GENEL", "FPS / model süresi", f"{fps:.1f} / {infer_ms:.0f} ms", warn=0 < fps < 6.0)
    gui_over = False
    try:
        gui_over = bool(engine._gui_overlaps_center(captured))
    except Exception:
        pass
    add("GENEL", "Asistan penceresi oyunun üstünde", _yn(gui_over), warn=gui_over)

    # --- Konum
    xy = nav.player_xy
    age = (now - nav._last_valid_xy_ts) if nav._last_valid_xy_ts > 0 else -1.0
    add("KONUM", "Koordinat", _xy(xy), warn=xy is None)
    add("KONUM", "Koordinat yaşı", f"{age:.1f} sn" if age >= 0 else "hiç okunmadı", warn=(age < 0 or age > 1.5))
    add(
        "KONUM",
        "Kamera yönü",
        f"{math.degrees(nav.heading_rad):.0f}°" if nav.heading_rad is not None else "bilinmiyor",
        warn=nav.heading_rad is None,
    )
    add("KONUM", "Minimap merkezi", _xy(nav.minimap_center), warn=nav.minimap_center is None)
    try:
        add("KONUM", "Önde su (minimap)", _yn(nav.is_minimap_water_ahead(captured.bgr)))
        add("KONUM", "Yakında su (minimap)", _yn(nav.is_minimap_water_near(captured.bgr)))
    except Exception:
        pass

    # --- Hedef paneli
    add("HEDEF PANELİ", "Kilitli", _yn(target_status.locked))
    add("HEDEF PANELİ", "Panel görünür", _yn(target_status.panel_alive))
    hp_txt = f"%{target_status.hp_pct_ocr:.1f}" if target_status.hp_pct_ocr is not None else f"~%{target_status.abs_hp_ratio * 100:.0f} (bar)"
    add("HEDEF PANELİ", "Hedef HP", hp_txt if target_status.locked else "—")
    add("HEDEF PANELİ", "Hasar verildi", _yn(target_status.damage_progressed))
    add("HEDEF PANELİ", "Son hasardan beri", f"{target_status.last_damage_age_sec:.1f} sn" if target_status.locked else "—")
    add("HEDEF PANELİ", "Bırakılan taşın paneli yok sayılıyor", _yn(engine._stale_panel), warn=engine._stale_panel)

    # --- Hareket algısı (ekrandan)
    add("HAREKET ALGISI", "Dünya kayıyor (yürüyor)", _yn(world_scrolling))
    add("HAREKET ALGISI", "Ortada vuruş hareketi", _yn(center_combat_active))

    # --- Yaklaşma
    approaching = engine._farm_state == "APPROACHING_AND_ATTACKING"
    est = engine._target_est
    start = engine._approach_start_xy
    if approaching:
        add("YAKLAŞMA", "Tıklamadan beri", f"{now - engine._attack_start_ts:.1f} sn")
        add("YAKLAŞMA", "Vardı sayılıyor", _yn(engine._arrived))
        add("YAKLAŞMA", "Tahmini mesafe (tıklarken)", f"{est.dist_3d:.0f} m" if est is not None else "—")
        travelled = math.hypot(xy[0] - start[0], xy[1] - start[1]) if (xy and start) else None
        add("YAKLAŞMA", "Gidilen yol", f"{travelled:.0f} m" if travelled is not None else "—")
        add("YAKLAŞMA", "Taşın dünya konumu", _xy(engine._target_world_xy))
        if xy and engine._target_world_xy:
            rem = math.hypot(engine._target_world_xy[0] - xy[0], engine._target_world_xy[1] - xy[1])
            add("YAKLAŞMA", "Kalan mesafe", f"{rem:.0f} m")
        short = False
        try:
            short = bool(engine._approach_stopped_short())
        except Exception:
            pass
        add("YAKLAŞMA", "Taşa varmadan durdu", _yn(short), warn=short)
        anc_xy, anc_ts = engine._nohit_anchor
        if anc_xy is not None:
            add("YAKLAŞMA", "Hasarsız + hareketsiz", f"{now - anc_ts:.1f} / 6.0 sn", warn=(now - anc_ts) >= 3.0)
        else:
            add("YAKLAŞMA", "Hasarsız + hareketsiz", "—")
        add("YAKLAŞMA", "Yandan dolanma denemesi", str(engine._detour_attempts))
    else:
        add("YAKLAŞMA", "(taşa gidilmiyor)", "—")

    # --- Tespit
    add("TESPİT", "Görülen taş sayısı", len(dets))
    if chosen is not None:
        try:
            est_c, wxy_c = nav.project_stone_world(chosen, captured.width, captured.height)
            add("TESPİT", "Seçilen taş", f"skor {chosen.score:.2f}, ~{est_c.dist_3d:.0f} m, konum {_xy(wxy_c)}")
        except Exception:
            add("TESPİT", "Seçilen taş", f"skor {chosen.score:.2f}")
    else:
        add("TESPİT", "Seçilen taş", "yok")

    # --- Kara listeler
    add("KARA LİSTE", "Ekran noktası", len(engine.detector._blacklist))
    add("KARA LİSTE", "Dünya konumu", len(nav._world_blacklist))
    add("KARA LİSTE", "Kapalı yön", len(nav._blocked_sectors))
    add("KARA LİSTE", "Engel hattı (dere/uçurum)", len(nav._barriers), warn=len(nav._barriers) > 0)
    try:
        hidden = 0
        for d in dets:
            _e, wxy_d = nav.project_stone_world(d, captured.width, captured.height)
            if nav.is_beyond_barrier(wxy_d):
                hidden += 1
        add("KARA LİSTE", "Engel hattı arkasında elenen taş", hidden)
    except Exception:
        pass
    worst = max((s[2] for s in nav._unreachable_strikes), default=0)
    add("KARA LİSTE", "Ulaşılamayan nokta (en çok tekrar)", f"{len(nav._unreachable_strikes)} ({int(worst)}x)")
    add("KARA LİSTE", "Harita: yürünen / kapalı hücre", f"{nav.walkable_count} / {nav.blocked_count}")

    # --- Sayaçlar
    add("SAYAÇ", "Özet", engine.stats.summary_text().replace("\n", "  "))
    return rows


def format_rows(rows: list[DebugRow]) -> str:
    """Plain-text rendering used for clipboard / file export."""
    out: list[str] = []
    section = None
    for sec, label, value, warn in rows:
        if sec != section:
            out.append("")
            out.append(f"== {sec} ==")
            section = sec
        out.append(f"{'!' if warn else ' '} {label:<38} {value}")
    return "\n".join(out).strip()
