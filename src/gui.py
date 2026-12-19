"""Minimalist Modern Dark Slate Tkinter UI for Alfa2 Vision Assistant."""
from __future__ import annotations

import ctypes
import queue
import tkinter as tk
from tkinter import ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .config import AppConfig, MODELS_DIR, default_active_models
from .debug_window import DebugWindow
from .input_controller import has_modifier_pressed, is_key_pressed
from .state_machine import BotEngine, EngineSnapshot
from .window_capture import WindowInfo, choose_best_window_index, list_open_windows

_user32 = ctypes.windll.user32
_GA_ROOT = 2

# Modern Dark Slate Palette
BG_DARK = "#0F141B"
BG_CARD = "#18202B"
BG_CARD_BORDER = "#283445"
BG_PREVIEW = "#0A0E14"
BG_BTN_IDLE = "#232E3D"
BG_BTN_HOVER = "#2D3B4F"

TEXT_PRIMARY = "#F0F6FC"
TEXT_MUTED = "#94A3B8"
TEXT_DIM = "#64748B"

ACCENT_METIN = "#10B981"      # Emerald
ACCENT_METIN_DK = "#059669"
ACCENT_MOB = "#F59E0B"        # Amber
ACCENT_MOB_DK = "#D97706"
ACCENT_WATCH = "#3B82F6"      # Blue
ACCENT_STOP = "#EF4444"       # Coral Red
ACCENT_ALARM = "#DC2626"      # Alert Red
ACCENT_BANNER_IDLE = "#1E293B"
ACCENT_BANNER_RUN = "#065F46"
ACCENT_BANNER_WATCH = "#1E3A8A"


class AppGUI:
    """Minimalist dark-mode control panel with live preview, window selector, 2 mode buttons, and alarm controls."""

    def __init__(self, config: AppConfig, auto_watch: bool = False, save_on_init: bool = True) -> None:
        self.config = config
        self._enforce_optimal_defaults(save=save_on_init)

        self._snap_queue: "queue.Queue[EngineSnapshot]" = queue.Queue(maxsize=2)
        self._windows: list[WindowInfo] = []
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._hotkey_prev: dict[str, bool] = {"start": False, "stop": False, "watch": False}
        self._last_mob_submode: str = (
            config.farm_target_mode if config.farm_target_mode in ("mob", "mob_stationary") else "mob_stationary"
        )
        self._closed = False
        self._alarm_blink = False
        self._debug_window: Optional[DebugWindow] = None

        self.root = tk.Tk()
        self.root.title("Alfa2 Asistan")
        self.root.geometry("1040x610")
        self.root.minsize(960, 560)
        self.root.configure(bg=BG_DARK)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._configure_ttk_styles()
        self._build_ui()

        self.engine = BotEngine(self.config, on_snapshot=self._enqueue_snapshot)
        self.root.update_idletasks()
        self.engine.set_gui_hwnd(self._gui_root_hwnd())

        self._refresh_windows(initial=True)
        self._update_mode_buttons()
        self._update_alarm_sound_button()

        if auto_watch:
            self.engine.start_watch_only()

        self._poll_ui()
        self._poll_hotkeys()

    def _enforce_optimal_defaults(self, save: bool = True) -> None:
        """Apply optimal hidden settings automatically so the user never needs to tweak checkboxes or sliders."""
        cfg = self.config
        cfg.use_hp_bar_detection = True
        cfg.use_map_navigation = True
        cfg.use_atlas_map_scan = False
        cfg.verify_target_name_ocr = True
        cfg.skip_contested_stones = True
        cfg.use_horizon_zoom = True
        cfg.auto_pot_enabled = True
        cfg.loot_key = "z"
        cfg.camera_rotate_mode = "q_e"
        cfg.roam_move_mode = "w_key"
        cfg.record_training_samples = False
        cfg.ocr_check_interval_sec = 1.5
        cfg.roam_walk_duration_sec = 8.0
        cfg.attack_duration_sec = max(16.0, float(cfg.attack_duration_sec))
        cfg.confidence_threshold = max(0.32, min(0.36, float(cfg.confidence_threshold)))
        if cfg.farm_target_mode not in ("metin", "mob", "mob_stationary"):
            cfg.farm_target_mode = "metin"
        cfg.active_models = default_active_models()
        if save:
            cfg.save()

    def _gui_root_hwnd(self) -> Optional[int]:
        try:
            wid = int(self.root.winfo_id())
            root_hwnd = int(_user32.GetAncestor(wid, _GA_ROOT))
            return root_hwnd if root_hwnd else wid
        except Exception:
            return None

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_BTN_IDLE,
            background=BG_BTN_IDLE,
            foreground=TEXT_PRIMARY,
            arrowcolor=TEXT_PRIMARY,
            bordercolor=BG_CARD_BORDER,
            lightcolor=BG_CARD_BORDER,
            darkcolor=BG_CARD_BORDER,
            padding=6,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_BTN_IDLE)],
            selectbackground=[("readonly", BG_BTN_IDLE)],
            selectforeground=[("readonly", TEXT_PRIMARY)],
            foreground=[("readonly", TEXT_PRIMARY)],
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_CARD)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_WATCH)
        self.root.option_add("*TCombobox*Listbox.selectForeground", TEXT_PRIMARY)

    def _build_ui(self) -> None:
        main = tk.Frame(self.root, bg=BG_DARK, padx=14, pady=12)
        main.pack(fill=tk.BOTH, expand=True)

        # ---- LEFT COLUMN: Banner + Preview + Telemetry + Transport + Alarm ----
        left = tk.Frame(main, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        # High-contrast clickable status / alarm banner (idle text intentionally contains NO OCR trigger words)
        self.banner_frame = tk.Frame(left, bg=ACCENT_BANNER_IDLE, highlightthickness=1, highlightbackground=BG_CARD_BORDER)
        self.banner_frame.pack(fill=tk.X, pady=(0, 10))
        self.banner_label = tk.Label(
            self.banner_frame,
            text="SİSTEM HAZIR  •  KORUMA AKTİF",
            bg=ACCENT_BANNER_IDLE,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            pady=9,
            cursor="hand2",
        )
        self.banner_label.pack(fill=tk.X)
        self.banner_label.bind("<Button-1>", lambda _e: self._on_silence_alarm())

        # Live preview container (640x360)
        preview_card = tk.Frame(
            left, bg=BG_PREVIEW, highlightthickness=1, highlightbackground=BG_CARD_BORDER
        )
        preview_card.pack(fill=tk.BOTH, expand=True)

        self.preview_canvas = tk.Canvas(
            preview_card,
            width=640,
            height=360,
            bg=BG_PREVIEW,
            highlightthickness=0,
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self._placeholder_id = self.preview_canvas.create_text(
            320,
            180,
            text="Canlı Önizleme\nPencere seçip İZLE (F10) veya BAŞLAT (Num7) tuşuna basın",
            fill=TEXT_DIM,
            font=("Segoe UI", 11),
            justify=tk.CENTER,
        )
        self.preview_canvas.bind("<Configure>", self._recenter_placeholder)

        # Single-line compact telemetry bar
        self.telemetry_var = tk.StringVar(value="Durum: Hazır  •  Konum: —  •  HP: —  •  FPS: —")
        telemetry_lbl = tk.Label(
            left,
            textvariable=self.telemetry_var,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=BG_CARD_BORDER,
        )
        telemetry_lbl.pack(fill=tk.X, pady=(8, 10))

        # Transport buttons row
        transport = tk.Frame(left, bg=BG_DARK)
        transport.pack(fill=tk.X, pady=(0, 8))
        transport.columnconfigure((0, 1, 2), weight=1, uniform="tr")

        self.btn_start = tk.Button(
            transport,
            text="▶  BAŞLAT (Num7)",
            command=self._on_start,
            bg=ACCENT_METIN,
            fg="#FFFFFF",
            activebackground=ACCENT_METIN_DK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=11,
            cursor="hand2",
        )
        self.btn_start.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self.btn_stop = tk.Button(
            transport,
            text="⏹  DURDUR (Num8)",
            command=self._on_stop,
            bg=ACCENT_STOP,
            fg="#FFFFFF",
            activebackground="#B91C1C",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=11,
            cursor="hand2",
        )
        self.btn_stop.grid(row=0, column=1, sticky="ew", padx=5)

        self.btn_watch = tk.Button(
            transport,
            text="🔍  İZLE (F10)",
            command=self._on_watch,
            bg=ACCENT_WATCH,
            fg="#FFFFFF",
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=11,
            cursor="hand2",
        )
        self.btn_watch.grid(row=0, column=2, sticky="ew", padx=(5, 0))

        # Prominent Alarm controls row
        alarm_bar = tk.Frame(
            left,
            bg=BG_CARD,
            padx=8,
            pady=8,
            highlightthickness=1,
            highlightbackground=BG_CARD_BORDER,
        )
        alarm_bar.pack(fill=tk.X)
        alarm_bar.columnconfigure(0, weight=2)
        alarm_bar.columnconfigure(1, weight=2)
        alarm_bar.columnconfigure(2, weight=1)
        alarm_bar.columnconfigure(3, weight=1)

        self.btn_silence = tk.Button(
            alarm_bar,
            text="🔕  ALARMI SUSTUR (Num8)",
            command=self._on_silence_alarm,
            bg="#7F1D1D",
            fg="#FFFFFF",
            activebackground=ACCENT_ALARM,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=9,
            cursor="hand2",
        )
        self.btn_silence.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_alarm_toggle = tk.Button(
            alarm_bar,
            text="🔔  ALARM SESİ: AÇIK",
            command=self._on_toggle_alarm_sound,
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=9,
            cursor="hand2",
        )
        self.btn_alarm_toggle.grid(row=0, column=1, sticky="ew", padx=6)

        self.btn_alarm_test = tk.Button(
            alarm_bar,
            text="🔊  Ses Testi",
            command=self._on_test_alarm,
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=9,
            cursor="hand2",
        )
        self.btn_alarm_test.grid(row=0, column=2, sticky="ew", padx=6)

        self.btn_debug = tk.Button(
            alarm_bar,
            text="🐞  Debug",
            command=self._on_open_debug,
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=9,
            cursor="hand2",
        )
        self.btn_debug.grid(row=0, column=3, sticky="ew", padx=(6, 0))

        # ---- RIGHT COLUMN: Window Selector + ONLY 2 Big Mode Buttons ----
        right = tk.Frame(main, bg=BG_DARK, width=330)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        # Card 1: Window Selector
        win_card = tk.Frame(
            right,
            bg=BG_CARD,
            padx=14,
            pady=14,
            highlightthickness=1,
            highlightbackground=BG_CARD_BORDER,
        )
        win_card.pack(fill=tk.X, pady=(0, 14))

        tk.Label(
            win_card,
            text="OYUN PENCERESİ",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        win_row = tk.Frame(win_card, bg=BG_CARD)
        win_row.pack(fill=tk.X)

        self.window_var = tk.StringVar(value="")
        self.win_combo = ttk.Combobox(
            win_row,
            textvariable=self.window_var,
            state="readonly",
            style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        self.win_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.win_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_window_selected())

        btn_refresh = tk.Button(
            win_row,
            text="Yenile",
            command=lambda: self._refresh_windows(initial=False),
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=BG_BTN_HOVER,
            activeforeground=TEXT_PRIMARY,
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=7,
            cursor="hand2",
        )
        btn_refresh.pack(side=tk.RIGHT)

        # Card 2: ONLY 2 Big Mode Buttons (+ Sabit / Serbest sub-options for Monster Mode)
        mode_card = tk.Frame(
            right,
            bg=BG_CARD,
            padx=14,
            pady=16,
            highlightthickness=1,
            highlightbackground=BG_CARD_BORDER,
        )
        mode_card.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            mode_card,
            text="ÇALIŞMA MODU",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 12))

        self.btn_mode_metin = tk.Button(
            mode_card,
            text="METİN TAŞI MODU\n\nYakındaki taşı seçer, kırar ve ilerler",
            command=lambda: self._set_farm_mode("metin"),
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_METIN_DK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 12, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=22,
            cursor="hand2",
            justify=tk.CENTER,
            highlightthickness=2,
            highlightbackground=BG_CARD_BORDER,
        )
        self.btn_mode_metin.pack(fill=tk.X, pady=(0, 14))

        self.btn_mode_mob = tk.Button(
            mode_card,
            text="CANAVAR KESME MODU\n\nAt üstünde slot kesimi",
            command=self._on_click_mob_mode,
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_MOB_DK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 12, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=20,
            cursor="hand2",
            justify=tk.CENTER,
            highlightthickness=2,
            highlightbackground=BG_CARD_BORDER,
        )
        self.btn_mode_mob.pack(fill=tk.X, pady=(0, 8))

        sub_row = tk.Frame(mode_card, bg=BG_CARD)
        sub_row.pack(fill=tk.X)
        sub_row.columnconfigure((0, 1), weight=1, uniform="mobsub")

        self.btn_mob_stationary = tk.Button(
            sub_row,
            text="SABİT\n(Oto-Pelerin / Space)",
            command=lambda: self._set_farm_mode("mob_stationary"),
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_MOB_DK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=12,
            cursor="hand2",
            highlightthickness=2,
            highlightbackground=BG_CARD_BORDER,
        )
        self.btn_mob_stationary.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_mob_roam = tk.Button(
            sub_row,
            text="SERBEST\n(Gezerek Keser)",
            command=lambda: self._set_farm_mode("mob"),
            bg=BG_BTN_IDLE,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_MOB_DK,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            bd=0,
            pady=12,
            cursor="hand2",
            highlightthickness=2,
            highlightbackground=BG_CARD_BORDER,
        )
        self.btn_mob_roam.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Active mode summary note
        self.mode_desc_var = tk.StringVar(value="")
        tk.Label(
            mode_card,
            textvariable=self.mode_desc_var,
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            justify=tk.CENTER,
            wraplength=290,
        ).pack(fill=tk.X, pady=(16, 0))

        # Compact hotkey hint footer
        tk.Label(
            mode_card,
            text="Kısayollar: Num7 Başlat  •  Num8 Durdur / Sustur  •  F10 İzle\nAcil Durdurma: Fareyi sol üst köşeye götürün",
            bg=BG_CARD,
            fg=TEXT_DIM,
            font=("Segoe UI", 8),
            justify=tk.CENTER,
        ).pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

    def _recenter_placeholder(self, event=None) -> None:
        if self._photo is None and self._placeholder_id is not None:
            w = max(1, self.preview_canvas.winfo_width())
            h = max(1, self.preview_canvas.winfo_height())
            self.preview_canvas.coords(self._placeholder_id, w // 2, h // 2)

    def _set_farm_mode(self, mode: str) -> None:
        if mode not in ("metin", "mob", "mob_stationary"):
            return
        if mode in ("mob", "mob_stationary"):
            self._last_mob_submode = mode
        self.config.farm_target_mode = mode
        self.config.save()
        self._update_mode_buttons()

    def _on_click_mob_mode(self) -> None:
        self._set_farm_mode(self._last_mob_submode)

    def _update_mode_buttons(self) -> None:
        mode = self.config.farm_target_mode
        if mode == "metin":
            self.btn_mode_metin.configure(
                bg=ACCENT_METIN, fg="#FFFFFF", highlightbackground="#34D399"
            )
            self.btn_mode_mob.configure(
                bg=BG_BTN_IDLE, fg=TEXT_MUTED, highlightbackground=BG_CARD_BORDER
            )
            self.btn_mob_stationary.configure(
                bg=BG_BTN_IDLE, fg=TEXT_DIM, highlightbackground=BG_CARD_BORDER
            )
            self.btn_mob_roam.configure(
                bg=BG_BTN_IDLE, fg=TEXT_DIM, highlightbackground=BG_CARD_BORDER
            )
            self.mode_desc_var.set("Seçili: Metin Taşı Modu\nOtomatik harita, su engeli ve yakın taş önceliği açık.")
        else:
            self.btn_mode_metin.configure(
                bg=BG_BTN_IDLE, fg=TEXT_MUTED, highlightbackground=BG_CARD_BORDER
            )
            self.btn_mode_mob.configure(
                bg=ACCENT_MOB, fg="#111827", highlightbackground="#FCD34D"
            )
            if mode == "mob_stationary":
                self.btn_mob_stationary.configure(
                    bg=ACCENT_MOB_DK, fg="#FFFFFF", highlightbackground="#FCD34D"
                )
                self.btn_mob_roam.configure(
                    bg=BG_BTN_IDLE, fg=TEXT_MUTED, highlightbackground=BG_CARD_BORDER
                )
                self.mode_desc_var.set("Seçili: Canavar — Sabit\nHareket etmez, at üstünde sürekli Space basar.")
            else:
                self.btn_mob_stationary.configure(
                    bg=BG_BTN_IDLE, fg=TEXT_MUTED, highlightbackground=BG_CARD_BORDER
                )
                self.btn_mob_roam.configure(
                    bg=ACCENT_MOB_DK, fg="#FFFFFF", highlightbackground="#FCD34D"
                )
                self.mode_desc_var.set("Seçili: Canavar — Serbest\nYakındaki slota gidip ölene kadar keser.")

    def _update_alarm_sound_button(self) -> None:
        if self.config.alarm_sound_enabled:
            self.btn_alarm_toggle.configure(
                text="🔔  ALARM SESİ: AÇIK", bg="#14532D", fg="#ECFDF5"
            )
        else:
            self.btn_alarm_toggle.configure(
                text="🔕  ALARM SESİ: KAPALI", bg="#374151", fg="#E5E7EB"
            )

    def _refresh_windows(self, initial: bool = False) -> None:
        self._windows = list_open_windows(exclude_hwnd=self._gui_root_hwnd())
        labels = [f"{w.title[:46]} ({w.width}x{w.height})" for w in self._windows]
        self.win_combo["values"] = labels
        if not labels:
            self.window_var.set("")
            self.engine.set_target_hwnd(None)
            return

        chosen_idx = choose_best_window_index(self._windows, self.config.window_title_hint or "Alfa2")
        if initial or self.window_var.get() not in labels:
            self.win_combo.current(chosen_idx)
            self._on_window_selected()

    def _on_window_selected(self) -> None:
        idx = self.win_combo.current()
        if 0 <= idx < len(self._windows):
            win = self._windows[idx]
            self.engine.set_target_hwnd(win.hwnd)

    def _on_start(self) -> None:
        if (
            self.win_combo.current() < 0
            or self.engine.target_hwnd is None
            or self.engine.target_hwnd == self._gui_root_hwnd()
        ):
            self._refresh_windows(initial=True)
        self._on_window_selected()
        self.engine.start_farming(bring_front=True)

    def _on_stop(self) -> None:
        self.engine.stop()

    def _on_watch(self) -> None:
        self._on_window_selected()
        self.engine.start_watch_only()

    def _on_silence_alarm(self) -> None:
        self.engine.silence_alarm()

    def _on_toggle_alarm_sound(self) -> None:
        self.config.alarm_sound_enabled = not self.config.alarm_sound_enabled
        self.config.save()
        if not self.config.alarm_sound_enabled:
            self.engine.guard.acknowledge_and_reset(snooze_sec=0.0)
        self._update_alarm_sound_button()

    def _on_test_alarm(self) -> None:
        self.engine.guard.play_test_beep()

    def _on_open_debug(self) -> None:
        if self._debug_window is not None and not self._debug_window.closed:
            self._debug_window.lift()
            return
        self._debug_window = DebugWindow(self.root, self.engine)

    def _enqueue_snapshot(self, snap: EngineSnapshot) -> None:
        try:
            self._snap_queue.put_nowait(snap)
        except queue.Full:
            try:
                self._snap_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._snap_queue.put_nowait(snap)
            except queue.Full:
                pass

    def _poll_ui(self) -> None:
        if self._closed:
            return
        try:
            self.engine.preview_needed = (self.root.state() != "iconic")
        except Exception:
            pass

        latest: Optional[EngineSnapshot] = None
        while True:
            try:
                latest = self._snap_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            self._render_snapshot(latest)
        elif self.engine.guard.triggered or self.engine.mode == "PAUSED_ALARM":
            self._update_banner("PAUSED_ALARM", self.engine.guard.trigger_reason or "Doğrulama algılandı!")

        self.root.after(60, self._poll_ui)

    def _update_banner(self, mode: str, detail: str) -> None:
        if mode == "PAUSED_ALARM":
            self._alarm_blink = not self._alarm_blink
            bg = ACCENT_ALARM if self._alarm_blink else "#7F1D1D"
            self.banner_frame.configure(bg=bg, highlightbackground="#FCA5A5")
            self.banner_label.configure(
                bg=bg,
                fg="#FFFFFF",
                text=f"⚠  {detail[:56]}  —  SUSTURMAK İÇİN TIKLAYIN",
            )
            self.btn_silence.configure(bg=ACCENT_ALARM)
        elif mode == "FARMING":
            self.banner_frame.configure(bg=ACCENT_BANNER_RUN, highlightbackground=ACCENT_METIN)
            self.banner_label.configure(
                bg=ACCENT_BANNER_RUN, fg="#ECFDF5", text=f"ÇALIŞIYOR  •  {detail}"
            )
            self.btn_silence.configure(bg="#7F1D1D")
        elif mode == "WATCH_ONLY":
            self.banner_frame.configure(bg=ACCENT_BANNER_WATCH, highlightbackground=ACCENT_WATCH)
            self.banner_label.configure(
                bg=ACCENT_BANNER_WATCH, fg="#EFF6FF", text=f"İZLEME MODU  •  {detail}"
            )
            self.btn_silence.configure(bg="#7F1D1D")
        else:
            self.banner_frame.configure(bg=ACCENT_BANNER_IDLE, highlightbackground=BG_CARD_BORDER)
            self.banner_label.configure(
                bg=ACCENT_BANNER_IDLE, fg=TEXT_PRIMARY, text="SİSTEM HAZIR  •  KORUMA AKTİF"
            )
            self.btn_silence.configure(bg="#7F1D1D")

    def _render_snapshot(self, snap: EngineSnapshot) -> None:
        mode = "PAUSED_ALARM" if snap.alarm_triggered else snap.mode
        detail = snap.alarm_reason if snap.alarm_triggered else snap.sub_state
        self._update_banner(mode, detail)

        coord_str = f"({snap.player_coords[0]}, {snap.player_coords[1]})" if snap.player_coords else "—"
        hp_str = f"%{snap.player_hp_pct}" if snap.player_hp_pct >= 0 else "—"
        fps_str = f"{snap.fps:.1f}" if snap.fps > 0 else "—"
        self.telemetry_var.set(
            f"Durum: {snap.sub_state}  •  Konum: {coord_str}  •  HP: {hp_str}  •  FPS: {fps_str}"
        )

        if snap.annotated_bgr is not None and snap.annotated_bgr.size > 0:
            cw = max(160, self.preview_canvas.winfo_width() or 640)
            ch = max(90, self.preview_canvas.winfo_height() or 360)
            rgb = cv2.cvtColor(snap.annotated_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            if img.size != (cw, ch):
                scale = min(cw / img.width, ch / img.height)
                nw, nh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
                img = img.resize((nw, nh), Image.Resampling.BILINEAR)
            self._photo = ImageTk.PhotoImage(img)
            self.preview_canvas.delete("all")
            self._placeholder_id = None
            self.preview_canvas.create_image(cw // 2, ch // 2, anchor=tk.CENTER, image=self._photo)

    def _poll_hotkeys(self) -> None:
        if self._closed:
            return
        if not has_modifier_pressed():
            start_now = is_key_pressed(self.config.hotkey_start_resume)
            stop_now = is_key_pressed(self.config.hotkey_pause_stop)
            watch_now = is_key_pressed(self.config.hotkey_watch_only)

            if start_now and not self._hotkey_prev["start"]:
                if self.engine.mode != "FARMING":
                    self._on_start()
            if stop_now and not self._hotkey_prev["stop"]:
                self._on_stop()
            if watch_now and not self._hotkey_prev["watch"]:
                self._on_watch()

            self._hotkey_prev["start"] = start_now
            self._hotkey_prev["stop"] = stop_now
            self._hotkey_prev["watch"] = watch_now
        self.root.after(70, self._poll_hotkeys)

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._debug_window is not None:
            self._debug_window.close()
        try:
            self.config.save()
        except Exception:
            pass
        try:
            self.engine.shutdown()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
