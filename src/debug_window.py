"""Hata Ayıklama penceresi: motorun iç durumunu canlı gösterir ve olay akışını listeler."""
from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from typing import Any, Optional

from .config import LOGS_DIR
from .debug_tools import format_rows

BG = "#0F141B"
BG_CARD = "#18202B"
BORDER = "#283445"
BTN = "#232E3D"
BTN_HOVER = "#2D3B4F"
TEXT = "#F0F6FC"
MUTED = "#94A3B8"
SECTION = "#3B82F6"
WARN = "#F59E0B"
OK_GREEN = "#10B981"
MONO = ("Consolas", 10)


class DebugWindow:
    """Separate window so it can sit beside the game instead of on top of it."""

    REFRESH_MS = 200

    def __init__(self, root: tk.Tk, engine: Any) -> None:
        self.engine = engine
        self._frozen = False
        self._closed = False
        self._last_event_count = -1
        self._frozen_rows: list = []

        self.win = tk.Toplevel(root)
        self.win.title("Alfa2 Asistan — Hata Ayıklama")
        self.win.geometry("820x640")
        self.win.minsize(640, 420)
        self.win.configure(bg=BG)
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        bar = tk.Frame(self.win, bg=BG, padx=10, pady=8)
        bar.pack(fill=tk.X)
        self.btn_freeze = self._button(bar, "⏸  Dondur", self._toggle_freeze)
        self.btn_freeze.pack(side=tk.LEFT)
        self._button(bar, "📋  Panoya Kopyala", self._copy).pack(side=tk.LEFT, padx=(8, 0))
        self._button(bar, "💾  Dosyaya Kaydet", self._save).pack(side=tk.LEFT, padx=(8, 0))
        self._button(bar, "🧹  Olayları Temizle", self._clear_events).pack(side=tk.LEFT, padx=(8, 0))
        self.info_var = tk.StringVar(value="Bu pencereyi oyunun üstüne koymayın; yana ya da ikinci ekrana alın.")
        tk.Label(bar, textvariable=self.info_var, bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="e").pack(
            side=tk.RIGHT, fill=tk.X, expand=True
        )

        panes = tk.PanedWindow(self.win, orient=tk.VERTICAL, bg=BG, sashwidth=6, bd=0)
        panes.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.state_text = self._text(panes)
        self.state_text.tag_configure("section", foreground=SECTION, font=("Consolas", 10, "bold"))
        self.state_text.tag_configure("label", foreground=MUTED)
        self.state_text.tag_configure("value", foreground=TEXT)
        self.state_text.tag_configure("warn", foreground=WARN, font=("Consolas", 10, "bold"))
        panes.add(self.state_text.master, minsize=160, height=380)

        self.event_text = self._text(panes)
        self.event_text.tag_configure("DURUM", foreground=TEXT)
        self.event_text.tag_configure("LOG", foreground=OK_GREEN)
        self.event_text.tag_configure("UYARI", foreground=WARN)
        panes.add(self.event_text.master, minsize=100)

        self.engine.debug_enabled = True
        self._tick()

    # ---- widgets
    def _button(self, parent: tk.Widget, text: str, command: Any) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=BTN,
            fg=TEXT,
            activebackground=BTN_HOVER,
            activeforeground=TEXT,
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
        )

    def _text(self, parent: tk.Widget) -> tk.Text:
        frame = tk.Frame(parent, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER)
        scroll = tk.Scrollbar(frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text = tk.Text(
            frame,
            bg=BG_CARD,
            fg=TEXT,
            font=MONO,
            wrap=tk.NONE,
            relief=tk.FLAT,
            bd=0,
            padx=8,
            pady=6,
            state=tk.DISABLED,
            yscrollcommand=scroll.set,
        )
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.config(command=text.yview)
        return text

    # ---- refresh
    def _tick(self) -> None:
        if self._closed:
            return
        try:
            if not self._frozen:
                self._render_state(self.engine.debug_rows)
                self._render_events()
        except Exception:
            pass
        self.win.after(self.REFRESH_MS, self._tick)

    def _render_state(self, rows: list) -> None:
        t = self.state_text
        top = t.yview()[0]
        t.config(state=tk.NORMAL)
        t.delete("1.0", tk.END)
        if not rows:
            t.insert(tk.END, "Veri bekleniyor… (BAŞLAT ya da İZLE ile motoru çalıştırın)", "label")
        section: Optional[str] = None
        for sec, label, value, warn in rows:
            if sec != section:
                if section is not None:
                    t.insert(tk.END, "\n")
                t.insert(tk.END, f"{sec}\n", "section")
                section = sec
            t.insert(tk.END, f"  {'!' if warn else ' '} {label:<38} ", "warn" if warn else "label")
            t.insert(tk.END, f"{value}\n", "warn" if warn else "value")
        t.config(state=tk.DISABLED)
        t.yview_moveto(top)

    def _render_events(self) -> None:
        lines = self.engine.debug_events.lines()
        if len(lines) == self._last_event_count and (not lines or lines[-1] == getattr(self, "_last_line", None)):
            return
        self._last_event_count = len(lines)
        self._last_line = lines[-1] if lines else None
        t = self.event_text
        at_bottom = t.yview()[1] >= 0.999
        top = t.yview()[0]
        t.config(state=tk.NORMAL)
        t.delete("1.0", tk.END)
        for line in lines:
            kind = line[12:17].strip()
            t.insert(tk.END, line + "\n", kind if kind in ("DURUM", "LOG", "UYARI") else "DURUM")
        t.config(state=tk.DISABLED)
        if at_bottom:
            t.see(tk.END)
        else:
            t.yview_moveto(top)

    # ---- actions
    def _toggle_freeze(self) -> None:
        self._frozen = not self._frozen
        self.btn_freeze.config(text="▶  Devam Et" if self._frozen else "⏸  Dondur")
        self.info_var.set("Donduruldu — değerler güncellenmiyor." if self._frozen else "Canlı.")

    def _dump(self) -> str:
        rows = self.engine.debug_rows
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        return (
            f"Alfa2 Asistan hata ayıklama dökümü — {stamp}\n\n"
            + format_rows(rows)
            + "\n\n== OLAYLAR ==\n"
            + "\n".join(self.engine.debug_events.lines())
            + "\n"
        )

    def _copy(self) -> None:
        self.win.clipboard_clear()
        self.win.clipboard_append(self._dump())
        self.info_var.set("Panoya kopyalandı.")

    def _save(self) -> None:
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            path = Path(LOGS_DIR) / f"debug_{time.strftime('%Y%m%d_%H%M%S')}.txt"
            path.write_text(self._dump(), encoding="utf-8")
            self.info_var.set(f"Kaydedildi: logs\\{path.name}")
        except Exception as exc:
            self.info_var.set(f"Kaydedilemedi: {exc}")

    def _clear_events(self) -> None:
        self.engine.debug_events.clear()
        self._last_event_count = -1

    # ---- lifecycle
    def lift(self) -> None:
        try:
            self.win.deiconify()
            self.win.lift()
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.engine.debug_enabled = False
        try:
            self.win.destroy()
        except Exception:
            pass

    @property
    def closed(self) -> bool:
        return self._closed
