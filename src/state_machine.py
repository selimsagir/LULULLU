"""Core engine & state machine: IDLE, WATCH_ONLY (no-click preview), FARMING, and PAUSED_ALARM."""
from __future__ import annotations

import ctypes
import logging
import math
import random
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from .bot_check_guard import BotCheckGuard, classify_target_panel_name, parse_target_panel_hp_pct
from .config import AppConfig
from .dataset_trainer import DatasetRecorder
from .debug_tools import DebugEventLog, DebugRow, collect_debug_rows
from .detectors import (
    Detection,
    MotionTracker,
    MultiModelDetector,
    TargetPanelTracker,
    TargetStatus,
    detect_right_inventory_left_x,
    is_in_blocked_hud,
    is_in_top_right_hud,
    is_stone_contested_by_motion,
)
from .input_controller import FailsafeTriggered, InputController
from .mob_detector import MobCluster, MobTarget, MonsterPackDetector, PlayerVitals, PlayerVitalsReader
from .navigator import MapNavigator, Stone3DEstimate, estimate_stone_3d, wrap_angle
from .window_capture import AsyncFrameGrabber, CapturedFrame, WindowCapture, bring_window_to_front, is_window_foreground

logger = logging.getLogger("alfa2_vision")


@dataclass
class SessionStats:
    active_farm_sec: float = 0.0
    stones_broken: int = 0
    mobs_cleared: int = 0
    obstacles_evaded: int = 0
    total_stone_kill_sec: float = 0.0

    def reset(self) -> None:
        self.active_farm_sec = 0.0
        self.stones_broken = 0
        self.mobs_cleared = 0
        self.obstacles_evaded = 0
        self.total_stone_kill_sec = 0.0

    def summary_text(self) -> str:
        hours = max(self.active_farm_sec / 3600.0, 1e-6)
        rate = int(round(self.stones_broken / hours)) if self.active_farm_sec >= 10.0 and self.stones_broken > 0 else 0
        avg_s = (self.total_stone_kill_sec / self.stones_broken) if self.stones_broken > 0 else 0.0
        return (
            f"Taş: {self.stones_broken} ({rate}/sa | Ort {avg_s:.1f}sn) | "
            f"Slot Döngüsü: {self.mobs_cleared} | Engel: {self.obstacles_evaded}"
        )


@dataclass
class EngineSnapshot:
    mode: str  # IDLE | WATCH_ONLY | FARMING | PAUSED_ALARM
    sub_state: str
    fps: float
    infer_ms: float
    detections_count: int
    hp_bar_visible: bool
    alarm_triggered: bool
    alarm_reason: str
    status_text: str
    annotated_bgr: Optional[np.ndarray]
    raw_bgr: Optional[np.ndarray]
    player_coords: Optional[tuple[int, int]] = None
    nav_walkable_cells: int = 0
    nav_blocked_cells: int = 0
    stats_text: str = ""
    dataset_samples: int = 0
    player_hp_pct: int = -1


class BotEngine:
    """Runs background vision & state machine loop cleanly decoupled from Tkinter GUI."""

    def __init__(
        self,
        config: AppConfig,
        on_snapshot: Optional[Callable[[EngineSnapshot], None]] = None,
    ) -> None:
        self.config = config
        self.on_snapshot = on_snapshot

        self.capture = WindowCapture()
        self.grabber = AsyncFrameGrabber(self.capture)
        self.detector = MultiModelDetector(config)
        self.hp_detector = TargetPanelTracker()
        self.motion_tracker = MotionTracker()
        self.navigator = MapNavigator(config)
        self.mob_detector = MonsterPackDetector(config)
        self.vitals_reader = PlayerVitalsReader()
        self.dataset_recorder = DatasetRecorder()
        self.stats = SessionStats()
        self.guard = BotCheckGuard(config)
        self.input = InputController()

        self._lock = threading.Lock()
        self.mode: str = "IDLE"
        self.sub_state: str = "Hazır"
        self.status_text: str = "Beklemede (F10: Sadece İzle | Num7: Başlat | Num8: Durdur / Sustur)"
        self.target_hwnd: Optional[int] = None
        self.gui_hwnd: Optional[int] = None
        self.last_raw_frame: Optional[np.ndarray] = None

        self._stop_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Farming state variables
        self._farm_state = "SEARCHING"
        self._attack_start_ts = 0.0
        self._hit_start_ts = 0.0
        self._arrived = False
        self._still_since_ts = 0.0
        self._reclicked_close = False
        self._combat_quiet_since_ts = 0.0
        self._click_dist_px = 0.0
        self._target_pos: Optional[tuple[int, int]] = None
        self._target_est: Optional[Stone3DEstimate] = None
        self._target_world_xy: Optional[tuple[int, int]] = None
        self._active_screen_alpha: float = 0.0
        self._detour_attempts: int = 0
        self._target_name_checked: bool = False
        self._target_name_verified_metin: bool = False
        self._approach_progress_anchor: tuple[Optional[tuple[int, int]], float] = (None, 0.0)
        self._approach_best_dist: Optional[float] = None
        self._approach_start_xy: Optional[tuple[int, int]] = None
        self._stale_panel: bool = False
        self._stale_panel_gone_since: float = 0.0
        self._nohit_anchor: tuple[Optional[tuple[int, int]], float] = (None, 0.0)
        self._brake_count: int = 0
        self._brake_anchor: tuple[Optional[tuple[int, int]], float] = (None, 0.0)
        self._unstable_count: int = 0
        self._stone_first_click_ts: float = 0.0
        self._approach_pos_history: list[tuple[float, int, int]] = []
        self._approach_still_since_ts: float = 0.0
        self._abandoned_panel_ignore_until: float = 0.0
        self._atlas_scan_attempted: bool = False
        self._atlas_was_loaded: bool = False
        self._miss_spot: Optional[tuple[int, int]] = None
        self._miss_count: int = 0
        self._reclick_stuck_done: bool = False
        self._reclick_count: int = 0
        self._preclick_frame_bgr: Optional[np.ndarray] = None
        self._preclick_dets: list[Detection] = []
        self._cached_dataset_count: int = self.dataset_recorder.sample_count
        self._last_ds_count_ts: float = time.time()
        self._hp_lost_ts = 0.0
        self._last_loot_ts = 0.0
        self._roam_rotations = 0
        self._roam_dir = "e"
        self._just_rotated_camera = False
        # Monster / Slot farming state variables
        self._mob_state: str = "MOB_SEARCH"
        self._space_held: bool = False
        self._last_space_refresh_ts: float = 0.0
        self._mob_state_ts: float = 0.0
        self._mob_clear_quiet_ts: float = 0.0
        self._mob_clicked_pos: Optional[tuple[int, int]] = None
        self._mob_panel_seen: bool = False
        self._mob_panel_lost_ts: float = 0.0
        self._mob_knockback_reclicks: int = 0
        self._mob_last_reclick_ts: float = 0.0
        self._mob_w_nudge_count: int = 0
        self._last_pull_ts: float = 0.0
        self._last_skill_ts: float = 0.0
        self._last_pot_ts: float = 0.0
        self._mob_approach_anchor: tuple[Optional[tuple[int, int]], float] = (None, 0.0)
        self.preview_needed: bool = True
        self._last_preview_emit_ts: float = 0.0
        # Live debug window feed (rows are rebuilt only while the window is open)
        self.debug_enabled: bool = False
        self.debug_rows: list[DebugRow] = []
        self.debug_events = DebugEventLog()
        logger.addHandler(self.debug_events)

    def set_target_hwnd(self, hwnd: Optional[int]) -> None:
        with self._lock:
            self.target_hwnd = hwnd
        self.grabber.set_target_hwnd(hwnd)

    def set_gui_hwnd(self, hwnd: Optional[int]) -> None:
        with self._lock:
            self.gui_hwnd = hwnd

    def _gui_overlaps_center(self, captured: CapturedFrame) -> bool:
        """Return True if our own GUI window overlaps the center verification area of the game window."""
        hwnd = self.gui_hwnd
        if not hwnd:
            return False
        try:
            u32 = ctypes.windll.user32
            if not u32.IsWindowVisible(hwnd) or u32.IsIconic(hwnd):
                return False
            rect = wintypes.RECT()
            if not u32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return False
            cx1, cy1 = captured.frame_to_screen(int(captured.width * 0.30), int(captured.height * 0.25))
            cx2, cy2 = captured.frame_to_screen(int(captured.width * 0.70), int(captured.height * 0.75))
            return not (rect.right <= cx1 or rect.left >= cx2 or rect.bottom <= cy1 or rect.top >= cy2)
        except Exception:
            return False

    def _safe_frame_click(
        self,
        captured: CapturedFrame,
        fx: int,
        fy: int,
        jitter_px: int = 2,
        clicks: int = 2,
        fast: bool = True,
    ) -> bool:
        """Click frame-space point (fx, fy) strictly blocked from ALL non-clickable Alfa2 HUD/Envanter zones."""
        inv_left = detect_right_inventory_left_x(captured.bgr)
        if is_in_blocked_hud(int(fx), int(fy), captured.width, captured.height, inv_left=inv_left):
            logger.warning("Blocked click inside HUD zone: (%d, %d) on %dx%d (inv=%s)", fx, fy, captured.width, captured.height, inv_left)
            return False
        sx, sy = captured.frame_to_screen(int(fx), int(fy))
        self.input.left_click(sx, sy, captured.hwnd, jitter_px=jitter_px, clicks=clicks, fast=fast)
        return True

    def _approach_stopped_short(self) -> bool:
        """True if the character halted well before covering the estimated distance to the clicked stone.

        A halt at a river bank / cliff edge looks exactly like an arrival (no scrolling), so it must be
        told apart by how far we actually travelled since the click.
        """
        est = self._target_est
        start = self._approach_start_xy
        cur = self.navigator.player_xy
        if not self.config.use_map_navigation or est is None or start is None or cur is None:
            return False
        if (time.time() - self.navigator._last_valid_xy_ts) > 1.2:
            return False
        d0 = float(est.dist_3d)
        if d0 < 14.0:
            return False
        travelled = math.hypot(cur[0] - start[0], cur[1] - start[1])
        return (d0 - travelled) > max(9.0, 0.40 * d0)

    def _mark_stale_panel(self) -> None:
        """Remember that the target panel still on screen belongs to a stone we gave up on."""
        self._stale_panel = True
        self._stale_panel_gone_since = 0.0

    def _escape_water_zone(self, captured: CapturedFrame, escape_sec: float = 2.8) -> None:
        """Turn toward the safest 360° inland minimap heading and ride away from water before resuming search."""
        hwnd = captured.hwnd
        self.sub_state = "Sudan Uzaklaşılıyor (Minimap)"
        self.input.hold_key("s", 0.25, hwnd)

        def _turn_inland(frame_bgr: np.ndarray) -> None:
            best_ang = self.navigator.find_safest_inland_heading(frame_bgr)
            if best_ang is not None and self.navigator.heading_rad is not None:
                err = wrap_angle(best_ang - self.navigator.heading_rad)
                if abs(err) > 0.22:
                    t_key = "e" if (err * self.navigator._e_yaw_sign) > 0 else "q"
                    t_dur = min(1.15, max(0.18, abs(err) * 0.34))
                    self.navigator.notify_camera_turn(t_key)
                    self.input.hold_key(t_key, t_dur, hwnd)
            else:
                self.navigator.notify_camera_turn(self._roam_dir)
                self.input.hold_key(self._roam_dir, 0.95, hwnd)

        _turn_inland(captured.bgr)
        start_ts = time.perf_counter()
        anchor_xy = self.navigator.player_xy
        anchor_ts = start_ts
        re_turns = 0

        self.input.key_down("w", hwnd)
        try:
            while (time.perf_counter() - start_ts) < escape_sec:
                self.input.check_safety(hwnd)
                time.sleep(0.22)
                live = self.capture.capture(hwnd)
                if live is None:
                    break
                self.last_raw_frame = live.bgr
                self.navigator.update_pose(live.bgr, commanded_screen_alpha=0.0)
                if self._should_check_alarm(live) and self.guard.check_frame_async(live.bgr):
                    self._enter_alarm_state()
                    break

                elapsed = time.perf_counter() - start_ts
                if self.navigator.is_minimap_water_ahead(live.bgr) and re_turns < 2:
                    re_turns += 1
                    self.input.key_up("w")
                    _turn_inland(live.bgr)
                    self.input.key_down("w", hwnd)
                    anchor_xy = self.navigator.player_xy
                    anchor_ts = time.perf_counter()
                    continue

                now_p = time.perf_counter()
                if self.config.use_map_navigation and self.navigator.player_xy is not None:
                    if anchor_xy is None:
                        anchor_xy = self.navigator.player_xy
                        anchor_ts = now_p
                    elif math.hypot(self.navigator.player_xy[0] - anchor_xy[0], self.navigator.player_xy[1] - anchor_xy[1]) >= 1.4:
                        anchor_xy = self.navigator.player_xy
                        anchor_ts = now_p
                    elif (now_p - anchor_ts) >= 0.85:
                        self.input.key_up("w")
                        self.input.hold_key("s", 0.18, hwnd)
                        self.navigator.notify_camera_turn(self._roam_dir)
                        self.input.hold_key(self._roam_dir, 0.55, hwnd)
                        self.input.key_down("w", hwnd)
                        anchor_xy = self.navigator.player_xy
                        anchor_ts = time.perf_counter()

                if elapsed >= 2.2 and not self.navigator.is_minimap_water_near(live.bgr):
                    break
        finally:
            self.input.key_up("w")

        if self.mode == "FARMING":
            self.input.hold_key("s", 0.07, hwnd)
            time.sleep(0.15)
        self.hp_detector.reset()
        self.motion_tracker.reset()
        self._active_screen_alpha = 0.0
        self._abandoned_panel_ignore_until = time.time() + 6.0
        self._just_rotated_camera = True
        self.sub_state = "Sudan Uzaklaşıldı -> Metin Aranıyor"

    def _abandon_and_turn_away(
        self,
        captured: CapturedFrame,
        reason: str,
        turn_deg: float = 120.0,
        cruise_sec: float = 2.6,
    ) -> None:
        """Abandon an unreachable Metin, turn ~120 degrees away toward the more open side, and cruise to new targets."""
        hwnd = captured.hwnd
        self.stats.obstacles_evaded += 1
        self.navigator.record_collision(self._target_world_xy, self._active_screen_alpha)
        if self._target_pos is not None:
            self.detector.add_blacklist_spot(*self._target_pos, duration_sec=40.0)
        self.navigator.add_world_blacklist(
            self._target_world_xy, self._target_est, duration_sec=95.0, radius_world=16.0, unreachable=True
        )
        self._abandoned_panel_ignore_until = time.time() + 7.0
        self._mark_stale_panel()
        blocked_ang = self.navigator.add_barrier(captured.bgr, self._target_world_xy)
        if blocked_ang is not None:
            logger.info(
                "Barrier learned at %s facing %.0f deg (%d active)",
                self.navigator.player_xy, math.degrees(blocked_ang), len(self.navigator._barriers),
            )

        if self.navigator.is_minimap_water_ahead(captured.bgr) or self.navigator.is_minimap_water_near(captured.bgr):
            self._escape_water_zone(captured, escape_sec=max(2.2, cruise_sec))
        else:
            self.input.hold_key("s", 0.22, hwnd)
            turn_rad = math.radians(max(45.0, min(180.0, turn_deg)))
            if blocked_ang is not None and self.navigator.heading_rad is not None:
                # Turn our back to the obstacle line and go scan the area behind us
                delta = wrap_angle(wrap_angle(blocked_ang + math.pi) - self.navigator.heading_rad)
                turn_key = "e" if (delta * self.navigator._e_yaw_sign) > 0 else "q"
                turn_deg = max(20.0, math.degrees(abs(delta)))
                cruise_sec = max(cruise_sec, 4.0)
            elif self.navigator.heading_rad is not None:
                cand_pos = wrap_angle(self.navigator.heading_rad + turn_rad)
                cand_neg = wrap_angle(self.navigator.heading_rad - turn_rad)
                sc_pos = self.navigator._minimap_wedge_openness(captured.bgr, cand_pos) + self.navigator._navgrid_direction_score(cand_pos, 18.0)
                sc_neg = self.navigator._minimap_wedge_openness(captured.bgr, cand_neg) + self.navigator._navgrid_direction_score(cand_neg, 18.0)
                delta = turn_rad if sc_pos >= sc_neg else -turn_rad
                turn_key = "e" if (delta * self.navigator._e_yaw_sign) > 0 else "q"
            else:
                self._roam_dir = "q" if self._roam_dir == "e" else "e"
                turn_key = self._roam_dir

            turn_dur = max(0.12, min(1.20, (turn_deg / 120.0) * 0.72))
            self.navigator.notify_camera_turn(turn_key)
            self.input.hold_key(turn_key, turn_dur, hwnd)
            self.sub_state = f"{reason} -> {int(round(turn_deg))}° Dönülüp Uzaklaşılıyor"

            start_ts = time.perf_counter()
            self.input.key_down("w", hwnd)
            try:
                while (time.perf_counter() - start_ts) < cruise_sec:
                    self.input.check_safety(hwnd)
                    time.sleep(0.22)
                    live = self.capture.capture(hwnd)
                    if live is None:
                        break
                    self.last_raw_frame = live.bgr
                    self.navigator.update_pose(live.bgr, commanded_screen_alpha=0.0)
                    if self._should_check_alarm(live) and self.guard.check_frame_async(live.bgr):
                        self._enter_alarm_state()
                        break
                    if self.navigator.is_minimap_water_ahead(live.bgr):
                        break
                    if (time.perf_counter() - start_ts) >= 0.85:
                        dets_c = self.detector.detect(live.bgr, allow_horizon_zoom=False)
                        new_target = self.detector.select_nearest(
                            dets_c, live.width, live.height, navigator=self.navigator, frame_bgr=live.bgr
                        )
                        if new_target is not None:
                            self.sub_state = "Yeni Yönde Metin Bulundu!"
                            break
            finally:
                self.input.key_up("w")
            if self.mode == "FARMING":
                self.input.hold_key("s", 0.06, hwnd)
                time.sleep(0.10)

        self.hp_detector.reset()
        self.motion_tracker.reset()
        self._active_screen_alpha = 0.0
        self._stone_first_click_ts = 0.0
        self._approach_pos_history = []
        self._approach_still_since_ts = 0.0
        self._just_rotated_camera = True
        self._abandoned_panel_ignore_until = time.time() + 6.0
        self._farm_state = "SEARCHING"

    def _should_check_alarm(self, captured: CapturedFrame) -> bool:
        """Watch for bot-check alarms even when Alfa2 is in background, skipping only if GUI covers its center."""
        if captured.hwnd is None or is_window_foreground(captured.hwnd):
            return True
        return not self._gui_overlaps_center(captured)

    def _try_scan_atlas_map(self, captured: CapturedFrame) -> None:
        """One-time 0.45s 'M' Big Map scan at start/warp to learn water rivers, cliffs, and bridges."""
        if self._atlas_scan_attempted or not self.config.use_atlas_map_scan or self.navigator.atlas is not None:
            return
        hwnd = captured.hwnd
        self._atlas_scan_attempted = True
        self.sub_state = "Harita (M) Okunuyor..."
        before = captured.bgr.copy()
        try:
            self.input.tap_key("m", hwnd)
            try:
                time.sleep(0.45)
                after_cap = self.capture.capture(hwnd)
                if after_cap is not None:
                    model = self.navigator.learn_atlas_from_pair(
                        before, after_cap.bgr, ocr_fn=self.guard.ocr_small_crop
                    )
                    if model is not None:
                        self._atlas_was_loaded = True
                        self.sub_state = f"Harita Öğrenildi ({model.map_id})"
                        logger.info("Atlas map learned: id=%s grid=%dx%d", model.map_id, model.grid_w, model.grid_h)
            finally:
                self.input.tap_key("m", hwnd)
                time.sleep(0.18)
        except FailsafeTriggered:
            raise
        except Exception as exc:
            logger.warning("Atlas map scan skipped: %s", exc)

    def apply_config(self) -> None:
        self.config.save()
        with self._lock:
            self.detector.sync_models(self.config.active_models)

    def start_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def start_watch_only(self) -> None:
        self.input.abort_event.set()
        self.input.release_all()
        self._space_held = False
        self.guard.acknowledge_and_reset(snooze_sec=0.0)
        self.hp_detector.reset()
        self.motion_tracker.reset()
        self.navigator.reset_tracking()
        with self._lock:
            self.mode = "WATCH_ONLY"
            self.sub_state = "Canlı İzleme (Tıklama Yok)"
            self.status_text = "Sadece İzle Modu aktif — fare/klavyeye dokunulmaz."
        self.start_thread()

    def start_farming(self, bring_front: bool = True) -> None:
        self.guard.acknowledge_and_reset(snooze_sec=0.0)
        self.detector.clear_blacklist()
        self.mob_detector.clear_ignore_spots()
        self.navigator.clear_blacklists()
        self.navigator.reset_tracking()
        self._active_screen_alpha = 0.0
        self._stale_panel = False
        self.hp_detector.reset()
        self.motion_tracker.reset()
        self.input.abort_event.clear()
        if bring_front and self.target_hwnd is not None:
            bring_window_to_front(self.target_hwnd)
            time.sleep(0.25)
        with self._lock:
            self.mode = "FARMING"
            self._farm_state = "SEARCHING"
            self._mob_state = "MOB_SEARCH"
            self._space_held = False
            self._mob_clicked_pos = None
            self._mob_panel_seen = False
            self._mob_panel_lost_ts = 0.0
            self._mob_knockback_reclicks = 0
            self._mob_last_reclick_ts = 0.0
            self._mob_w_nudge_count = 0
            self._roam_rotations = 0
            self._atlas_scan_attempted = (self.navigator.atlas is not None)
            self._atlas_was_loaded = self.navigator.atlas is not None
            self._approach_best_dist = None
            self._stone_first_click_ts = 0.0
            self._approach_pos_history = []
            self._approach_still_since_ts = 0.0
            self._abandoned_panel_ignore_until = 0.0
            self._miss_spot = None
            self._miss_count = 0
            if self.config.farm_target_mode == "mob_stationary":
                self.sub_state = "Sabit Kesim Başlatılıyor (At Üstü Space)"
            elif self.config.farm_target_mode == "mob":
                self.sub_state = "Slot Aranıyor"
            else:
                self.sub_state = "Taş Aranıyor"
            self.status_text = "Otomasyon aktif (Durdurmak/susturmak için Num8 veya fareyi sol üst köşeye götürün)."
        self.start_thread()

    def stop(self, reason: str = "Durduruldu ve alarm susturuldu (Num7 ile devam edebilirsiniz).") -> None:
        self.input.abort_event.set()
        self.input.release_all()
        self._space_held = False
        self.navigator.save(force=True)
        was_alarm = self.guard.triggered or self.guard.is_alarm_ringing or self.mode == "PAUSED_ALARM"
        self.guard.acknowledge_and_reset(snooze_sec=25.0 if was_alarm else 0.0)
        with self._lock:
            self.mode = "IDLE"
            self.sub_state = "Durduruldu"
            self.status_text = reason

    def silence_alarm(self) -> None:
        self.guard.acknowledge_and_reset(snooze_sec=25.0)
        with self._lock:
            if self.mode == "PAUSED_ALARM":
                self.mode = "IDLE"
                self.sub_state = "Alarm Susturuldu"
            self.status_text = "Alarm susturuldu (25 sn sessiz). Elle tamamladıktan sonra Num7 ile devam edebilirsiniz."

    def shutdown(self) -> None:
        self._stop_flag.set()
        self.input.abort_event.set()
        self.input.release_all()
        self._space_held = False
        self.grabber.stop()
        self.navigator.save(force=True)
        self.guard.shutdown()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _set_space_attack(self, active: bool, hwnd: Optional[int]) -> None:
        if active and not self._space_held:
            self.input.key_down("space", hwnd)
            self._space_held = True
            self._last_space_refresh_ts = time.time()
        elif not active and self._space_held:
            self.input.key_up("space")
            self._space_held = False

    def _maintain_space_attack(self, hwnd: Optional[int], refresh_sec: float = 0.45) -> None:
        """Hold Space continuously and send periodic typematic key_down refreshes so stuns/taps never stall attacks."""
        if not self._space_held:
            self._set_space_attack(True, hwnd)
            return
        now = time.time()
        if (now - self._last_space_refresh_ts) >= refresh_sec:
            self.input.key_down("space", hwnd)
            self._last_space_refresh_ts = now

    def _annotate(
        self,
        frame_bgr: np.ndarray,
        dets: list[Detection],
        chosen: Optional[Detection],
        hp_visible: bool,
        fps: float,
        infer_ms: float,
        mobs: Optional[list[MobTarget]] = None,
        best_cluster: Optional[MobCluster] = None,
        vitals: Optional[PlayerVitals] = None,
    ) -> Optional[np.ndarray]:
        if not self.preview_needed:
            return None
        # Downscale FIRST to compact 640x360 in C++ (9x less memory/CPU than copying 1920x1032)
        h, w = frame_bgr.shape[:2]
        out_w, out_h = 640, 360
        sx, sy = out_w / max(1, w), out_h / max(1, h)
        vis = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

        # Draw excluded HUD boundaries subtly
        cv2.line(vis, (0, int(self.config.top_exclude_px * sy)), (out_w, int(self.config.top_exclude_px * sy)), (120, 120, 40), 1)
        cv2.line(vis, (0, out_h - int(self.config.bottom_exclude_px * sy)), (out_w, out_h - int(self.config.bottom_exclude_px * sy)), (120, 120, 40), 1)
        cv2.circle(vis, (out_w // 2, out_h // 2), max(4, int(self.config.center_deadzone_px * min(sx, sy))), (120, 120, 40), 1)

        if mobs:
            for m in mobs:
                tx1, ty1 = int(m.tag_x * sx), int(m.tag_y * sy)
                tx2, ty2 = int((m.tag_x + m.tag_w) * sx), int((m.tag_y + m.tag_h) * sy)
                bx, by = int(m.click_x * sx), int(m.click_y * sy)
                mcol = (0, 100, 255) if m.is_aggressive else (255, 220, 0)
                cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), mcol, 1)
                cv2.circle(vis, (bx, by), 2, (0, 140, 255), -1)
        if best_cluster is not None:
            cx_m, cy_m = int(best_cluster.nearest_click_x * sx), int(best_cluster.nearest_click_y * sy)
            cv2.circle(vis, (cx_m, cy_m), 7, (255, 0, 255), 2)
            cv2.putText(
                vis,
                f"Slot({best_cluster.member_count}) ~{int(round(best_cluster.dist_3d))}m",
                (max(4, cx_m - 24), max(28, cy_m - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

        for d in dets:
            is_chosen = chosen is not None and d is chosen
            color = (0, 255, 0) if is_chosen else (0, 200, 255)
            thickness = 2 if is_chosen else 1
            x1, y1 = int(d.x1 * sx), int(d.y1 * sy)
            x2, y2 = int(d.x2 * sx), int(d.y2 * sy)
            cx, cy = int(d.center[0] * sx), int(d.center[1] * sy)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            est = estimate_stone_3d(d, w, h)
            label = f"{d.model_name.replace('.onnx', '').replace('.pt', '')} {d.score:.2f} ~{int(round(est.dist_3d))}m"
            cv2.putText(vis, label, (x1, max(24, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            if is_chosen:
                cv2.line(vis, (out_w // 2, out_h // 2), (cx, cy), (0, 255, 0), 1)
                cv2.circle(vis, (cx, cy), 3, (0, 255, 0), -1)

        banner_color = (0, 0, 220) if self.mode == "PAUSED_ALARM" else (25, 130, 25) if self.mode == "FARMING" else (180, 110, 20)
        cv2.rectangle(vis, (0, 0), (out_w, 22), banner_color, -1)
        coord_str = f" | ({self.navigator.player_xy[0]},{self.navigator.player_xy[1]})" if self.navigator.player_xy else ""
        php_str = f" | KendiHP:%{int(round(vitals.hp_ratio * 100))}" if (vitals and vitals.bars_visible) else ""
        mob_str = f" | Mob:{len(mobs)}" if mobs else ""
        info = f"{self.mode} | {self.sub_state}{coord_str}{php_str} | Tas:{len(dets)}{mob_str} | {infer_ms:.0f}ms | {fps:.1f}FPS"
        cv2.putText(vis, info, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def _emit_snapshot(
        self,
        frame_bgr: Optional[np.ndarray],
        dets: list[Detection],
        chosen: Optional[Detection],
        hp_visible: bool,
        fps: float,
        infer_ms: float,
        mobs: Optional[list[MobTarget]] = None,
        best_cluster: Optional[MobCluster] = None,
        vitals: Optional[PlayerVitals] = None,
    ) -> None:
        if self.on_snapshot is None:
            return
        now = time.perf_counter()
        # 10 FPS preview during FARMING (Alfa2 covers GUI), 20 FPS during WATCH_ONLY
        min_preview_dt = 0.10 if self.mode == "FARMING" else 0.050
        emit_image = self.preview_needed and frame_bgr is not None and (now - self._last_preview_emit_ts) >= min_preview_dt
        annotated = (
            self._annotate(frame_bgr, dets, chosen, hp_visible, fps, infer_ms, mobs=mobs, best_cluster=best_cluster, vitals=vitals)
            if emit_image
            else None
        )
        if annotated is not None:
            self._last_preview_emit_ts = now
        if (now - self._last_ds_count_ts) >= 2.5:
            self._cached_dataset_count = self.dataset_recorder.sample_count
            self._last_ds_count_ts = now
        snap = EngineSnapshot(
            mode=self.mode,
            sub_state=self.sub_state,
            fps=fps,
            infer_ms=infer_ms,
            detections_count=len(dets),
            hp_bar_visible=hp_visible,
            alarm_triggered=self.guard.triggered,
            alarm_reason=self.guard.trigger_reason,
            status_text=self.status_text,
            annotated_bgr=annotated,
            raw_bgr=None,
            player_coords=self.navigator.player_xy,
            nav_walkable_cells=self.navigator.walkable_count,
            nav_blocked_cells=self.navigator.blocked_count,
            stats_text=self.stats.summary_text(),
            dataset_samples=self._cached_dataset_count,
            player_hp_pct=int(round(vitals.hp_ratio * 100)) if (vitals and vitals.bars_visible) else -1,
        )
        try:
            self.on_snapshot(snap)
        except Exception:
            pass

    def _enter_alarm_state(self) -> None:
        self.input.abort_event.set()
        self.input.release_all()
        self._space_held = False
        with self._lock:
            self.mode = "PAUSED_ALARM"
            self.sub_state = "BOT KONTROL ALARMI!"
            self.status_text = f"DURDURULDU: {self.guard.trigger_reason} — Doğrulamayı elle tamamlayın!"
        logger.warning("Bot check alarm triggered: %s", self.guard.trigger_reason)

    def _tap_loot_twice(self, hwnd: Optional[int]) -> None:
        if self.config.loot_key == "none":
            return
        self.input.tap_key(self.config.loot_key, hwnd)
        time.sleep(0.15)
        self.input.tap_key(self.config.loot_key, hwnd)

    def _step_farming(
        self,
        captured: CapturedFrame,
        dets: list[Detection],
        chosen: Optional[Detection],
        target_status: TargetStatus,
        world_scrolling: bool,
        center_combat_active: bool,
    ) -> None:
        hwnd = captured.hwnd
        cx_screen, cy_screen = captured.width // 2, captured.height // 2
        now = time.time()

        if self._farm_state == "SEARCHING":
            # The panel of an abandoned (unreachable) stone stays on screen; keep ignoring it until it has
            # really been gone for 1.5s or a new stone is clicked, otherwise we "resume cutting" a stone
            # on the far side of the river.
            if self._stale_panel:
                if target_status.locked and target_status.panel_alive:
                    self._stale_panel_gone_since = 0.0
                elif self._stale_panel_gone_since == 0.0:
                    self._stale_panel_gone_since = now
                elif (now - self._stale_panel_gone_since) >= 1.5:
                    self._stale_panel = False
            # Ironclad Rule #0: NEVER click another Metin or roam while the top HP bar is still visible
            # (only ignores the leftover panel of a stone we intentionally abandoned/skipped)
            if (
                self.config.use_hp_bar_detection
                and not self._stale_panel
                and target_status.locked
                and target_status.panel_alive
                and now >= self._abandoned_panel_ignore_until
            ):
                verdict_live = "UNKNOWN"
                if self.config.verify_target_name_ocr:
                    nc = self.hp_detector.extract_name_crop(captured.bgr)
                    rn = self.guard.ocr_small_crop(nc) if nc is not None else ""
                    verdict_live = classify_target_panel_name(rn)
                if verdict_live != "NON_METIN":
                    self._farm_state = "APPROACHING_AND_ATTACKING"
                    self._nohit_anchor = (None, 0.0)
                    self._arrived = True
                    self._stone_first_click_ts = now
                    self._attack_start_ts = now
                    self._hit_start_ts = now
                    self._hp_lost_ts = 0.0
                    self.sub_state = "Aktif Metin Kesimi Sürüyor (Üst Bar Açık)"
                    return
            self._active_screen_alpha = 0.0
            if chosen is not None:
                # Item 2 fix: NEVER click while horse/camera is still scrolling after roaming
                # "Scrolling" is judged from screen motion, which falling stones, spell effects and animated water
                # also produce. If the minimap coordinate says we are standing still (or we already braked several
                # times), stop waiting and click, otherwise the bot freezes in front of visible stones.
                if world_scrolling:
                    xy_b = self.navigator.player_xy
                    coords_fresh_b = xy_b is not None and (now - self.navigator._last_valid_xy_ts) <= 1.5
                    standing = False
                    if coords_fresh_b:
                        anc_b, anc_ts_b = self._brake_anchor
                        if anc_b is None or math.hypot(xy_b[0] - anc_b[0], xy_b[1] - anc_b[1]) >= 1.5:
                            self._brake_anchor = (xy_b, now)
                        elif (now - anc_ts_b) >= 0.6:
                            standing = True
                    self._brake_count += 1
                    if not standing and self._brake_count <= 8:
                        self.sub_state = "Frenleniyor (Nişan Alınıyor)"
                        self.input.hold_key("s", 0.07, hwnd)
                        time.sleep(0.18)
                        self.motion_tracker.reset()
                        return
                    if self._brake_count == 9 or (standing and self._brake_count == 1):
                        logger.info("Brake wait skipped (standing=%s, brakes=%d): screen motion is not our movement", standing, self._brake_count)
                else:
                    self._brake_count = 0
                    self._brake_anchor = (None, 0.0)

                # Pre-click fresh stationary frame confirmation (contested check + 0ms re-detect with horizon fallback)
                time.sleep(0.12)
                cap2 = self.capture.capture(hwnd)
                click_cap = captured
                if cap2 is not None:
                    if self.config.skip_contested_stones and is_stone_contested_by_motion(captured.bgr, cap2.bgr, chosen):
                        est_c, wxy_c = self.navigator.project_stone_world(chosen, captured.width, captured.height)
                        self.detector.add_blacklist_spot(*chosen.center, duration_sec=25.0)
                        self.navigator.add_world_blacklist(wxy_c, est_c, duration_sec=25.0, radius_world=10.0)
                        self.sub_state = "Başkası Kesiyor -> Atlandı!"
                        return
                    needs_tile_confirm = chosen.height < 64
                    dets2 = self.detector.detect(cap2.bgr, allow_horizon_zoom=False)
                    tol = max(36, int(chosen.width * 0.85))
                    matches = [
                        d2
                        for d2 in dets2
                        if math.hypot(d2.center[0] - chosen.center[0], d2.center[1] - chosen.center[1]) <= tol
                    ]
                    if not matches and needs_tile_confirm and self.config.use_horizon_zoom:
                        tile_dets2 = self.detector.detect_horizon_tiles(cap2.bgr)
                        matches = [
                            d2
                            for d2 in tile_dets2
                            if math.hypot(d2.center[0] - chosen.center[0], d2.center[1] - chosen.center[1]) <= tol
                        ]
                        if matches:
                            dets2 = tile_dets2
                    if matches:
                        matches.sort(
                            key=lambda d2: math.hypot(d2.center[0] - chosen.center[0], d2.center[1] - chosen.center[1])
                        )
                        chosen = matches[0]
                        click_cap = cap2
                        dets = dets2
                    else:
                        nearest_fresh = self.detector.select_nearest(
                            dets2, cap2.width, cap2.height, navigator=self.navigator, frame_bgr=cap2.bgr
                        )
                        if nearest_fresh is not None:
                            chosen = nearest_fresh
                            click_cap = cap2
                            dets = dets2
                        elif chosen.score < 0.65:
                            # A flickering low-confidence box (falling / half-hidden stone) can fail this check
                            # forever while still being "chosen", which stops both clicking and roaming.
                            self._unstable_count += 1
                            if self._unstable_count >= 4:
                                self._unstable_count = 0
                                self.detector.add_blacklist_spot(*chosen.center, duration_sec=12.0)
                                logger.info("Unstable target ignored for 12s at %s (score=%.2f)", chosen.center, chosen.score)
                                self.sub_state = "Kararsız Hedef 12sn Yok Sayılıyor -> Tarama Sürüyor"
                            else:
                                self.sub_state = "Kararsız / Hareketli Hedef Elendi"
                            return

                est, target_world_xy = self.navigator.project_stone_world(chosen, click_cap.width, click_cap.height)
                if self.config.record_training_samples:
                    self._preclick_frame_bgr = click_cap.bgr.copy()
                    self._preclick_dets = list(dets)
                    if chosen.score >= 0.68:
                        saved = self.dataset_recorder.maybe_record(click_cap.bgr, dets, self.navigator.player_xy)
                        if saved is not None:
                            self._cached_dataset_count = self.dataset_recorder.sample_count
                else:
                    self._preclick_frame_bgr = None
                    self._preclick_dets = []
                self._click_dist_px = math.hypot(chosen.center[0] - cx_screen, chosen.center[1] - cy_screen)
                self.sub_state = f"Taşa Tıklanıyor ({chosen.score:.2f} | ~{int(round(est.dist_3d))}m)"
                if not self._safe_frame_click(click_cap, *chosen.click_point, jitter_px=2, clicks=2, fast=True):
                    self.detector.add_blacklist_spot(*chosen.center, duration_sec=30.0)
                    return
                self.hp_detector.reset()
                self.motion_tracker.reset()
                click_ts = time.time()
                self._attack_start_ts = click_ts
                self._stone_first_click_ts = click_ts
                self._approach_pos_history = []
                self._approach_still_since_ts = 0.0
                self._hit_start_ts = click_ts
                self._arrived = False
                self._still_since_ts = 0.0
                self._reclicked_close = False
                self._reclick_stuck_done = False
                self._reclick_count = 0
                self._combat_quiet_since_ts = 0.0
                self._target_pos = chosen.center
                self._target_est = est
                self._target_world_xy = target_world_xy
                self._active_screen_alpha = est.bearing_offset_rad
                self._detour_attempts = 0
                self._target_name_checked = False
                self._target_name_verified_metin = False
                self._approach_progress_anchor = (self.navigator.player_xy, click_ts)
                self._approach_start_xy = self.navigator.player_xy
                self._stale_panel = False
                self._nohit_anchor = (None, 0.0)
                self._brake_count = 0
                self._brake_anchor = (None, 0.0)
                self._unstable_count = 0
                logger.info(
                    "Stone clicked: score=%.2f est=%.0fm player=%s target=%s",
                    chosen.score, est.dist_3d, self.navigator.player_xy, target_world_xy,
                )
                if self.navigator.player_xy is not None and target_world_xy is not None:
                    self._approach_best_dist = math.hypot(
                        target_world_xy[0] - self.navigator.player_xy[0],
                        target_world_xy[1] - self.navigator.player_xy[1],
                    )
                else:
                    self._approach_best_dist = None
                self._hp_lost_ts = 0.0
                self._roam_rotations = 0
                self._farm_state = "APPROACHING_AND_ATTACKING"
            else:
                self._brake_count = 0
                self._brake_anchor = (None, 0.0)
                self._unstable_count = 0
                self._farm_state = "ROAMING"
            return

        if self._farm_state == "APPROACHING_AND_ATTACKING":
            elapsed = now - self._attack_start_ts

            if target_status.locked:
                self._miss_spot = None
                self._miss_count = 0

            # Item 1/2 fix: Break infinite click-1cm -> backup loop with blacklist & stationary check
            is_far_target = self._target_est is not None and self._target_est.dist_3d > 28.0
            miss_timeout = 0.72 if self._click_dist_px < 135.0 else (1.70 if is_far_target else 1.20)
            if (
                elapsed >= miss_timeout
                and not target_status.locked
                and not self._arrived
                and not (is_far_target and world_scrolling)
            ):
                near_center = self._click_dist_px < 135.0
                same_spot = (
                    self._miss_spot is not None
                    and self._target_pos is not None
                    and math.hypot(self._target_pos[0] - self._miss_spot[0], self._target_pos[1] - self._miss_spot[1]) <= 95.0
                )
                if near_center or same_spot:
                    if self._target_pos is not None:
                        self.detector.add_blacklist_spot(*self._target_pos, duration_sec=22.0)
                    self.navigator.add_world_blacklist(
                        self._target_world_xy, self._target_est, duration_sec=35.0, radius_world=9.0
                    )
                    self._miss_spot = None
                    self._miss_count = 0
                    self.sub_state = "Hatalı/Kendi Hedef Engellendi -> Sıradaki Aranıyor"
                else:
                    self._miss_spot = self._target_pos
                    self._miss_count = 1
                    self.sub_state = "Taş Seçilmedi -> Tekrar Nişan Alınıyor"
                if world_scrolling:
                    self.input.hold_key("s", 0.06, hwnd)
                time.sleep(0.14)
                self.hp_detector.reset()
                self._active_screen_alpha = 0.0
                self._farm_state = "SEARCHING"
                return

            # 1A: Only exit on major panel shift if OCR confirms NON_METIN OR HP genuinely jumped from <50% to >=95%
            if target_status.locked and target_status.panel_alive and target_status.target_shifted and self._target_name_verified_metin:
                self._target_name_checked = False
                if self.config.verify_target_name_ocr:
                    nc_s = self.hp_detector.extract_name_crop(captured.bgr)
                    rn_s = self.guard.ocr_small_crop(nc_s) if nc_s is not None else ""
                    if classify_target_panel_name(rn_s) == "NON_METIN":
                        logger.info("Stone shattered / swapped to monster (%s); counting stone cleared.", rn_s)
                        self.stats.stones_broken += 1
                        self.stats.total_stone_kill_sec += max(0.5, now - self._hit_start_ts)
                        self._tap_loot_twice(hwnd)
                        self.hp_detector.reset()
                        self._active_screen_alpha = 0.0
                        self.sub_state = "Taş Kırıldı (Canavar Hedefi Geçildi)"
                        self._farm_state = "SEARCHING"
                        return
                min_seen = getattr(self.hp_detector, "_min_hp_pct", None)
                if (
                    min_seen is not None
                    and min_seen < 50.0
                    and target_status.hp_pct_ocr is not None
                    and target_status.hp_pct_ocr >= 95.0
                ):
                    self.stats.stones_broken += 1
                    self.stats.total_stone_kill_sec += max(0.5, now - self._hit_start_ts)
                    self._tap_loot_twice(hwnd)
                    self.hp_detector.reset()
                    self._active_screen_alpha = 0.0
                    self._farm_state = "SEARCHING"
                    return

            # A. Post-Click Target Panel Name & Contested HP (<95%) Verification
            if target_status.locked and target_status.panel_alive and not self._target_name_checked:
                self._target_name_checked = True
                raw_name = ""
                if self.config.verify_target_name_ocr:
                    name_crop = self.hp_detector.extract_name_crop(captured.bgr)
                    raw_name = self.guard.ocr_small_crop(name_crop) if name_crop is not None else ""
                    verdict = classify_target_panel_name(raw_name)
                    if verdict == "METIN":
                        self._target_name_verified_metin = True
                        if self.config.record_training_samples and self._preclick_frame_bgr is not None:
                            saved = self.dataset_recorder.maybe_record(
                                self._preclick_frame_bgr, self._preclick_dets, self.navigator.player_xy
                            )
                            if saved is not None:
                                self._cached_dataset_count = self.dataset_recorder.sample_count
                            self._preclick_frame_bgr = None
                    elif verdict == "NON_METIN":
                        logger.info("Non-Metin target rejected via panel OCR: %s", raw_name)
                        self.input.hold_key("s", 0.10, hwnd)
                        if self._target_pos is not None:
                            self.detector.add_blacklist_spot(*self._target_pos, duration_sec=10.0)
                        self.navigator.add_world_blacklist(
                            self._target_world_xy, self._target_est, duration_sec=10.0, radius_world=5.0
                        )
                        self.hp_detector.reset()
                        self._active_screen_alpha = 0.0
                        self.sub_state = f"Canavar Atlandı ({raw_name.strip()[:18]})"
                        self._farm_state = "SEARCHING"
                        return

                # 1C: Strictly check <95% HP ONLY ONCE on initial distant lock (before arrival/combat/own hit)
                if (
                    self.config.skip_contested_stones
                    and not self._arrived
                    and not center_combat_active
                    and self._click_dist_px >= 320.0
                    and not target_status.damage_progressed
                ):
                    pct_val = target_status.hp_pct_ocr
                    if pct_val is None and raw_name:
                        pct_val = parse_target_panel_hp_pct(raw_name)
                    contested_by_pct = pct_val is not None and pct_val < 95.0
                    contested_by_bar = pct_val is None and target_status.abs_hp_ratio < 0.945
                    if contested_by_pct or contested_by_bar:
                        shown_pct = pct_val if pct_val is not None else (target_status.abs_hp_ratio * 100.0)
                        logger.info("Contested Metin skipped (<95%% HP): %.1f%% (raw=%r)", shown_pct, raw_name)
                        self.input.hold_key("s", 0.14, hwnd)
                        if self._target_pos is not None:
                            self.detector.add_blacklist_spot(*self._target_pos, duration_sec=35.0)
                        self.navigator.add_world_blacklist(
                            self._target_world_xy, self._target_est, duration_sec=45.0, radius_world=12.0
                        )
                        self._abandoned_panel_ignore_until = time.time() + 5.5
                        self.hp_detector.reset()
                        self.motion_tracker.reset()
                        self._active_screen_alpha = 0.0
                        self._stone_first_click_ts = 0.0
                        self._approach_pos_history = []
                        self._approach_still_since_ts = 0.0
                        self.sub_state = f"Başkası Kesiyor (HP %{shown_pct:.0f} < %95) -> Başka Metin Aranıyor"
                        self._farm_state = "SEARCHING"
                        return

            # Update approach progress anchor BEFORE A2 so an actively galloping horse is never dropped
            if not target_status.damage_progressed and self.config.use_map_navigation and self.navigator.player_xy is not None:
                px_prog, py_prog = self.navigator.player_xy
                anc_xy_p, _anc_ts_p = self._approach_progress_anchor
                if self._target_world_xy is not None:
                    cur_d_p = math.hypot(self._target_world_xy[0] - px_prog, self._target_world_xy[1] - py_prog)
                    if self._approach_best_dist is None or cur_d_p <= self._approach_best_dist - 1.5:
                        self._approach_best_dist = cur_d_p
                        self._approach_progress_anchor = (self.navigator.player_xy, now)
                elif anc_xy_p is None:
                    self._approach_progress_anchor = (self.navigator.player_xy, now)
                elif math.hypot(px_prog - anc_xy_p[0], py_prog - anc_xy_p[1]) >= 1.5:
                    self._approach_progress_anchor = (self.navigator.player_xy, now)

            # A1. Motion-independent unreachable rule. Screen-motion signals (scrolling / swinging) are fooled by
            # animated water, glow effects or our own GUI preview overlapping the game, so this one relies only on
            # facts: target HP never dropped AND the minimap coordinate has not changed.
            if target_status.locked and target_status.panel_alive and not target_status.damage_progressed:
                xy_now = self.navigator.player_xy
                coords_fresh = (
                    self.config.use_map_navigation
                    and xy_now is not None
                    and (now - self.navigator._last_valid_xy_ts) <= 1.5
                )
                give_up = False
                if coords_fresh:
                    anc_xy_n, anc_ts_n = self._nohit_anchor
                    if anc_xy_n is None or math.hypot(xy_now[0] - anc_xy_n[0], xy_now[1] - anc_xy_n[1]) >= 3.0:
                        self._nohit_anchor = (xy_now, now)
                    elif (now - anc_ts_n) >= 6.0:
                        give_up = True
                elif elapsed >= 15.0:
                    give_up = True
                if give_up:
                    logger.info(
                        "Unreachable Metin abandoned (0 damage, not moving): elapsed=%.1fs player=%s target=%s",
                        elapsed, xy_now, self._target_world_xy,
                    )
                    self._nohit_anchor = (None, 0.0)
                    self._abandon_and_turn_away(
                        captured,
                        "Hasar Yok + Hareket Yok -> Metin Bırakıldı",
                        turn_deg=120.0,
                        cruise_sec=2.6,
                    )
                    return
            else:
                self._nohit_anchor = (None, 0.0)

            # A2. Unreachable Metin rule: ONLY while still approaching (not arrived, not swinging, 0 HP drop)
            stalled_3s = False
            if self.config.use_map_navigation and self.navigator.player_xy is not None:
                px_h, py_h = self.navigator.player_xy
                self._approach_pos_history.append((now, int(px_h), int(py_h)))
                self._approach_pos_history = [h for h in self._approach_pos_history if (now - h[0]) <= 4.0]
                ref_h = None
                for h in self._approach_pos_history:
                    if (now - h[0]) >= 3.0:
                        ref_h = h
                if ref_h is not None:
                    net_move_3s = math.hypot(px_h - ref_h[1], py_h - ref_h[2])
                    stalled_3s = net_move_3s < 8.0
            else:
                if world_scrolling:
                    self._approach_still_since_ts = 0.0
                elif self._approach_still_since_ts == 0.0:
                    self._approach_still_since_ts = now
                stalled_3s = self._approach_still_since_ts > 0.0 and (now - self._approach_still_since_ts) >= 3.0
            if not self._arrived and not target_status.damage_progressed and stalled_3s:
                self._abandon_and_turn_away(
                    captured,
                    "3sn İlerlenmedi -> Metin Bırakıldı",
                    turn_deg=120.0,
                    cruise_sec=2.6,
                )
                return

            # C. Fast (~0.90s) Mountain / River-Bank Collision Detection (ONLY while approaching, never when panel damaged or arrived)
            if not self._arrived and not target_status.damage_progressed and not center_combat_active:
                obstacle_hit = False
                if self.config.use_map_navigation and self.navigator.player_xy is not None:
                    px, py = self.navigator.player_xy
                    anchor_xy, anchor_ts = self._approach_progress_anchor
                    if self._target_world_xy is not None:
                        cur_dist = math.hypot(self._target_world_xy[0] - px, self._target_world_xy[1] - py)
                        if self._approach_best_dist is None or cur_dist <= self._approach_best_dist - 1.5:
                            self._approach_best_dist = cur_dist
                            self._approach_progress_anchor = (self.navigator.player_xy, now)
                        elif elapsed >= 0.55 and (now - anchor_ts) >= 0.90:
                            obstacle_hit = True
                    elif anchor_xy is None:
                        self._approach_progress_anchor = (self.navigator.player_xy, now)
                    else:
                        moved = math.hypot(px - anchor_xy[0], py - anchor_xy[1])
                        if moved >= 1.5:
                            self._approach_progress_anchor = (self.navigator.player_xy, now)
                        elif elapsed >= 0.55 and (now - anchor_ts) >= 0.90:
                            obstacle_hit = True
                elif elapsed >= 2.8 and not world_scrolling and (not target_status.locked or target_status.last_damage_age_sec >= 3.2):
                    obstacle_hit = True

                if obstacle_hit:
                    self.stats.obstacles_evaded += 1
                    self.navigator.record_collision(self._target_world_xy, self._active_screen_alpha)
                    water_ahead = self.navigator.is_minimap_water_ahead(captured.bgr) or self.navigator.is_minimap_water_near(captured.bgr)

                    if water_ahead:
                        bridge_wp = (
                            self.navigator.get_bridge_detour_waypoint(self._target_world_xy)
                            if self._detour_attempts == 0
                            else None
                        )
                        if bridge_wp is not None and self.navigator.player_xy is not None:
                            self._detour_attempts = 1
                            b_ang = math.atan2(
                                bridge_wp[1] - self.navigator.player_xy[1],
                                bridge_wp[0] - self.navigator.player_xy[0],
                            )
                            tk_b, td_b = self.navigator.compute_heading_turn(b_ang, captured.bgr)
                            self.sub_state = "Su Algılandı -> Köprüye Yöneliniyor"
                            self.input.hold_key("s", 0.22, hwnd)
                            if tk_b in ("q", "e"):
                                self.navigator.notify_camera_turn(tk_b)
                                self.input.hold_key(tk_b, td_b, hwnd)
                            self.input.hold_key("w", 2.2, hwnd)
                            self.hp_detector.reset()
                            self._active_screen_alpha = 0.0
                            self._farm_state = "SEARCHING"
                            return

                        # River without bridge detour -> blacklist 90s/16m and actively escape inland using minimap!
                        if self._target_pos is not None:
                            self.detector.add_blacklist_spot(*self._target_pos, duration_sec=30.0)
                        self.navigator.add_world_blacklist(
                            self._target_world_xy, self._target_est, duration_sec=90.0, radius_world=16.0, unreachable=True
                        )
                        self._mark_stale_panel()
                        if self.navigator.add_barrier(captured.bgr, self._target_world_xy) is not None:
                            logger.info("Barrier learned (water) at %s (%d active)", self.navigator.player_xy, len(self.navigator._barriers))
                        self._escape_water_zone(captured, escape_sec=2.8)
                        self._abandoned_panel_ignore_until = time.time() + 6.0
                        self._farm_state = "SEARCHING"
                        return

                    if self._detour_attempts == 0 and self.config.use_map_navigation:
                        self._detour_attempts = 1
                        side_key = self.navigator.choose_detour_side(captured.bgr, self._active_screen_alpha)
                        self.sub_state = "Engele Takıldı -> Yandan Dolanılıyor..."
                        self.input.hold_key("s", 0.22, hwnd)
                        self.input.hold_key(side_key, 1.30, hwnd)
                        self.input.hold_key("w", 0.35, hwnd)
                        cap_d = self.capture.capture(hwnd)
                        if cap_d is not None:
                            self.navigator.update_pose(cap_d.bgr, commanded_screen_alpha=0.0)
                            dets_d = self.detector.detect(cap_d.bgr, include_center=True)
                            chosen_d = self.detector.select_nearest(
                                dets_d, cap_d.width, cap_d.height, navigator=self.navigator, frame_bgr=cap_d.bgr
                            )
                            if chosen_d is not None:
                                est_d, wxy_d = self.navigator.project_stone_world(chosen_d, cap_d.width, cap_d.height)
                                if not self._safe_frame_click(cap_d, *chosen_d.click_point, jitter_px=2, clicks=2, fast=True):
                                    return
                                retry_ts = time.time()
                                self._target_pos = chosen_d.center
                                self._target_est = est_d
                                self._target_world_xy = wxy_d
                                self._active_screen_alpha = est_d.bearing_offset_rad
                                self._attack_start_ts = retry_ts
                                self._hit_start_ts = retry_ts
                                self._arrived = False
                                self._still_since_ts = 0.0
                                self._approach_progress_anchor = (self.navigator.player_xy, retry_ts)
                                self._approach_start_xy = self.navigator.player_xy
                                self._stale_panel = False
                                self._approach_best_dist = (
                                    math.hypot(wxy_d[0] - self.navigator.player_xy[0], wxy_d[1] - self.navigator.player_xy[1])
                                    if (self.navigator.player_xy is not None and wxy_d is not None)
                                    else None
                                )
                                return

                    # Second collision or unreachable stone behind mountain -> 120° turn & cruise away
                    self._abandon_and_turn_away(
                        captured,
                        "Dağ/Engel Arkası Metin Bırakıldı",
                        turn_deg=120.0,
                        cruise_sec=2.6,
                    )
                    return

            # Periodic loot tap while attacking
            if self.config.loot_key != "none" and (now - self._last_loot_ts) >= 1.8:
                self.input.tap_key(self.config.loot_key, hwnd)
                self._last_loot_ts = now

            # Track arrival (stop counting walk time against attack duration)
            if not self._arrived:
                if (target_status.damage_progressed and not world_scrolling) or elapsed >= 8.0:
                    self._arrived = True
                    self._hit_start_ts = now
                elif elapsed >= 1.2:
                    if not world_scrolling:
                        if self._still_since_ts == 0.0:
                            self._still_since_ts = now
                        elif (now - self._still_since_ts) >= 0.4:
                            # Standing still is NOT arrival if we stopped far short of the stone (river bank /
                            # cliff edge). Stay "approaching" so the obstacle + water checks above can fire.
                            if self._approach_stopped_short() and (now - self._still_since_ts) < 2.5:
                                self.sub_state = "Taşa Varmadan Durdu -> Engel Kontrol Ediliyor"
                            else:
                                self._arrived = True
                                self._hit_start_ts = now
                    else:
                        self._still_since_ts = 0.0

            # D. Ironclad Primary Path: While top HP bar is visible, NEVER switch to another Metin until it vanishes!
            if self.config.use_hp_bar_detection and target_status.locked:
                if target_status.panel_alive:
                    self._hp_lost_ts = 0.0
                    verb = "Taş Kesiliyor" if target_status.damage_progressed else "Taşa Gidiliyor / Vuruş Bekleniyor"
                    if target_status.hp_pct_ocr is not None:
                        self.sub_state = f"{verb} (HP %{target_status.hp_pct_ocr:.1f} | {elapsed:.1f}sn)"
                    else:
                        hp_pct = int(round(target_status.abs_hp_ratio * 100))
                        self.sub_state = f"{verb} (HP ~%{hp_pct} | {elapsed:.1f}sn)"

                    # Strictly NEVER click while swinging (center_combat_active) or moving (world_scrolling)!
                    # Only re-click if genuinely standing idle with zero HP drop:
                    # - Never damaged yet & idle for >= 3.5s (1 attempt)
                    # - Already damaged earlier, then stopped swinging & 0% drop for >= 7.5s (1 attempt)
                    not_damaging_close = (
                        not target_status.damage_progressed
                        and not center_combat_active
                        and self._arrived
                        and not world_scrolling
                        and self._reclick_count == 0
                        and target_status.last_damage_age_sec >= 3.5
                    )
                    reclick_due = not_damaging_close or (
                        target_status.damage_progressed
                        and not center_combat_active
                        and not world_scrolling
                        and self._reclick_count == 0
                        and target_status.last_damage_age_sec >= 7.5
                    )
                    if reclick_due:
                        self._reclick_count += 1
                        self._reclick_stuck_done = True
                        close_dets = self.detector.detect(captured.bgr, include_center=True, allow_horizon_zoom=False)
                        nearby = [
                            d
                            for d in close_dets
                            if d.score >= 0.48
                            and d.width >= 36
                            and d.height >= 40
                            and math.hypot(d.center[0] - cx_screen, d.center[1] - cy_screen) <= 215
                        ]
                        if nearby:
                            nearby.sort(key=lambda d: math.hypot(d.center[0] - cx_screen, d.center[1] - cy_screen))
                            self.sub_state = "Durdu -> Taşa Tekrar Kilitleniyor"
                            self._safe_frame_click(captured, *nearby[0].click_point, jitter_px=2, clicks=2, fast=False)

                    # ONLY abandon a visible HP bar if:
                    # - NEVER damaged AND idle (not swinging) for >= 7.0s, OR
                    # - Damaged previously, then LITERALLY 0.0% HP moved for >= 25.0s, OR elapsed >= 150s
                    no_dmg_stall = (
                        not target_status.damage_progressed
                        and not center_combat_active
                        and target_status.last_damage_age_sec >= 7.0
                        and (self._arrived or not world_scrolling)
                    )
                    dead_stall = target_status.damage_progressed and target_status.last_damage_age_sec >= 25.0
                    if no_dmg_stall and not dead_stall and elapsed < 150.0:
                        # Panel is locked but we never landed a single hit while standing idle: the stone is
                        # out of reach (river / cliff between). Rotating in place is not enough -> leave the area.
                        logger.info("Unreachable Metin abandoned (locked, 0 damage, idle %.1fs)", elapsed)
                        self._abandon_and_turn_away(
                            captured,
                            "Taşa Ulaşılamadı -> Metin Bırakıldı",
                            turn_deg=120.0,
                            cruise_sec=2.6,
                        )
                        return
                    if elapsed >= 150.0 or no_dmg_stall or dead_stall:
                        if self._target_pos is not None:
                            self.detector.add_blacklist_spot(*self._target_pos, duration_sec=35.0)
                        self.navigator.add_world_blacklist(
                            self._target_world_xy, self._target_est, duration_sec=60.0, radius_world=14.0
                        )
                        self._abandoned_panel_ignore_until = time.time() + 5.5
                        if target_status.damage_progressed:
                            self._tap_loot_twice(hwnd)
                        sidestep = random.choice(("a", "d"))
                        self.input.hold_key(sidestep, 0.35, hwnd)
                        self._rotate_camera(captured)
                        self._just_rotated_camera = True
                        self.hp_detector.reset()
                        self.motion_tracker.reset()
                        self._active_screen_alpha = 0.0
                        self._stone_first_click_ts = 0.0
                        self._approach_pos_history = []
                        self._approach_still_since_ts = 0.0
                        self.sub_state = "HP Azalmıyor -> Başka Metin Aranıyor"
                        self._farm_state = "SEARCHING"
                    return
                else:
                    # Target panel vanished -> confirm quickly (0.65s if [i][X]-anchored, 1.10s otherwise)
                    confirm_wait = 0.65 if getattr(self.hp_detector, "_locked_via_ix", False) else 1.10
                    if self._hp_lost_ts == 0.0:
                        self._hp_lost_ts = now
                    self.sub_state = f"Taş Kırıldı Doğrulanıyor ({now - self._hp_lost_ts:.1f}sn)"
                    if (now - self._hp_lost_ts) >= confirm_wait:
                        self.stats.stones_broken += 1
                        self.stats.total_stone_kill_sec += max(0.5, now - self._hit_start_ts)
                        self._tap_loot_twice(hwnd)
                        self.hp_detector.reset()
                        self._active_screen_alpha = 0.0
                        self._farm_state = "SEARCHING"
                    return

            # Fallback Path (no top HP bar locked yet)
            if not self._arrived:
                self.sub_state = f"Taşa Koşuluyor ({elapsed:.1f}sn)"
                return

            # Upon arrival, if HP bar still not locked AND character is NOT swinging, re-click a high-conf stone once
            if not self._reclicked_close and not center_combat_active:
                self._reclicked_close = True
                close_dets = self.detector.detect(captured.bgr, include_center=True)
                nearby = [
                    d
                    for d in close_dets
                    if d.score >= 0.48
                    and d.width >= 36
                    and d.height >= 40
                    and math.hypot(d.center[0] - cx_screen, d.center[1] - cy_screen) <= 190
                ]
                if nearby:
                    nearby.sort(key=lambda d: math.hypot(d.center[0] - cx_screen, d.center[1] - cy_screen))
                    self.sub_state = "Yakından Tekrar Kilitleniyor"
                    self._safe_frame_click(captured, *nearby[0].click_point, jitter_px=2, clicks=2, fast=False)
                    self._hit_start_ts = time.time()
                    return

            hit_elapsed = now - self._hit_start_ts
            # Fast bailout when panel never locked AND player is standing idle without swinging for >= 3.5s
            if not center_combat_active and not world_scrolling and hit_elapsed >= 3.5:
                if self._target_pos is not None:
                    self.detector.add_blacklist_spot(*self._target_pos, duration_sec=30.0)
                self.navigator.add_world_blacklist(
                    self._target_world_xy, self._target_est, duration_sec=50.0, radius_world=12.0
                )
                self._rotate_camera(captured)
                self._just_rotated_camera = True
                self.hp_detector.reset()
                self.motion_tracker.reset()
                self._active_screen_alpha = 0.0
                self.sub_state = "Vuruş Başlamadı -> Başka Metin Aranıyor"
                self._farm_state = "SEARCHING"
                return

            self.sub_state = f"Taş Kesiliyor ({hit_elapsed:.1f}/{self.config.attack_duration_sec:.0f}sn)"

            # Wait full attack_duration_sec after arrival (NEVER abort early)
            if hit_elapsed < self.config.attack_duration_sec:
                return

            # 1B: Extend past attack_duration_sec ONLY if a Metin stone is actually still detected near center!
            max_extended = self.config.attack_duration_sec * 1.6
            if center_combat_active and hit_elapsed < max_extended:
                still_near = self.detector.detect(captured.bgr, include_center=True, allow_horizon_zoom=False)
                if any(math.hypot(d.center[0] - cx_screen, d.center[1] - cy_screen) <= 210 for d in still_near):
                    self._combat_quiet_since_ts = 0.0
                    self.sub_state = f"Vuruş Sürüyor ({hit_elapsed:.1f}sn)"
                    return
            if not center_combat_active and hit_elapsed < max_extended:
                if self._combat_quiet_since_ts == 0.0:
                    self._combat_quiet_since_ts = now
                    return
                if (now - self._combat_quiet_since_ts) < 0.8:
                    return

            self.stats.stones_broken += 1
            self.stats.total_stone_kill_sec += max(0.5, now - self._hit_start_ts)
            self._tap_loot_twice(hwnd)
            self.hp_detector.reset()
            self._farm_state = "SEARCHING"
            return

        if self._farm_state == "ROAMING":
            if chosen is not None:
                self._farm_state = "SEARCHING"
                return
            if self._roam_rotations < 4:
                self.sub_state = f"360° Tarama ({self._roam_rotations + 1}/4)"
                self._rotate_camera(captured, duration=0.32)
                self._just_rotated_camera = True
                self._roam_rotations += 1
                time.sleep(0.20)
            else:
                self._roam_rotations = 0
                self._advance_across_map(captured)
            self._farm_state = "SEARCHING"

    def _step_mob_farming(
        self,
        captured: CapturedFrame,
        mobs: list[MobTarget],
        best_cluster: Optional[MobCluster],
        target_status: TargetStatus,
        world_scrolling: bool,
        center_combat_active: bool,
    ) -> None:
        """Approach-and-Cleave roving monster farming: single ground move-click to pack, Space cleave in range."""
        hwnd = captured.hwnd
        sx_scale = max(0.55, captured.width / 1920.0)
        cx_horse, cy_horse = captured.width * 0.50, captured.height * 0.56
        now = time.time()

        cleave_mobs = [
            m
            for m in mobs
            if m.dist_3d <= 4.2 or math.hypot(m.click_x - cx_horse, m.click_y - cy_horse) <= 175.0 * sx_scale
        ]
        mm_close_mobs = self.mob_detector.count_minimap_close_mobs(
            captured.bgr, self.navigator.minimap_center, radius_px=18
        )
        swarm_on_horse = (mm_close_mobs >= 2) or (mm_close_mobs >= 1 and center_combat_active)

        if self._mob_state == "MOB_SEARCH":
            # NEVER swing sword while searching!
            self._set_space_attack(False, hwnd)

            # Already in melee cleave range, surrounded on minimap, OR active target panel -> swing immediately!
            if (
                cleave_mobs
                or swarm_on_horse
                or (best_cluster is not None and (best_cluster.in_melee_range or best_cluster.dist_3d <= 3.6))
                or (target_status.locked and target_status.panel_alive)
            ):
                self._mob_state = "MOB_FIGHTING"
                self._mob_state_ts = now
                self._mob_panel_lost_ts = 0.0
                self._mob_knockback_reclicks = 0
                self._mob_w_nudge_count = 0
                self._maintain_space_attack(hwnd, refresh_sec=0.45)
                self.sub_state = "Canavar Yakında -> Kılıç Sallanıyor"
                return

            if best_cluster is not None:
                tx, ty = best_cluster.nearest_click_x, best_cluster.nearest_click_y
                self.hp_detector.reset()
                self.sub_state = f"Slota Gidiliyor ({best_cluster.member_count}'li | ~{best_cluster.dist_3d:.1f}m)"
                if not self._safe_frame_click(captured, tx, ty, jitter_px=3, clicks=1, fast=True):
                    return
                click_ts = time.time()
                self._mob_clicked_pos = (tx, ty)
                self._mob_state_ts = click_ts
                self._mob_approach_anchor = (self.navigator.player_xy, click_ts)
                self._mob_panel_seen = False
                self._mob_panel_lost_ts = 0.0
                self._mob_knockback_reclicks = 0
                self._mob_w_nudge_count = 0
                self._mob_last_reclick_ts = click_ts
                self._roam_rotations = 0
                self._mob_state = "MOB_APPROACHING"
                return

            # No visible mobs -> try Cesaret Pelerini pull if configured
            if self.config.mob_pull_key != "none" and (now - self._last_pull_ts) >= max(2.5, float(self.config.mob_pull_interval_sec)):
                self.input.tap_key(self.config.mob_pull_key, hwnd)
                self._last_pull_ts = now
                self.sub_state = "Cesaret Pelerini Basıldı (Slot Çekiliyor)"
                time.sleep(0.45)
                return

            # If minimap shows red monster dots and we already checked front once, ride directly toward them
            if (
                self._roam_rotations >= 1
                and not (self.config.use_patrol_route and self.config.patrol_waypoints)
            ):
                mm_ang = self.mob_detector.find_minimap_mob_heading(
                    captured.bgr, self.navigator.minimap_center, self.navigator
                )
                if mm_ang is not None and self.navigator.heading_rad is not None:
                    tk_m, td_m = self.navigator.compute_heading_turn(mm_ang, captured.bgr)
                    if tk_m in ("q", "e"):
                        self.navigator.notify_camera_turn(tk_m)
                        self.input.hold_key(tk_m, td_m, hwnd)
                    self._roam_rotations = 0
                    self.sub_state = "Minimap'teki Slota İlerleniyor"
                    self._advance_across_map(captured, stop_on_mobs=True)
                    return

            if self._roam_rotations < 3:
                self.sub_state = f"Slot Aranıyor ({self._roam_rotations + 1}/3)"
                self._rotate_camera(captured)
                self._roam_rotations += 1
                time.sleep(0.18)
            else:
                self._roam_rotations = 0
                if not (self.config.use_patrol_route and self.config.patrol_waypoints):
                    mm_ang = self.mob_detector.find_minimap_mob_heading(
                        captured.bgr, self.navigator.minimap_center, self.navigator
                    )
                    if mm_ang is not None and self.navigator.heading_rad is not None:
                        tk_m, td_m = self.navigator.compute_heading_turn(mm_ang, captured.bgr)
                        if tk_m in ("q", "e"):
                            self.navigator.notify_camera_turn(tk_m)
                            self.input.hold_key(tk_m, td_m, hwnd)
                self._advance_across_map(captured, stop_on_mobs=True)
            return

        if self._mob_state == "MOB_APPROACHING":
            # STRICTLY keep Space OFF while riding to the pack so movement is never cancelled!
            self._set_space_attack(False, hwnd)
            el = now - self._mob_state_ts

            arrived_mob = any(
                m.dist_3d <= 3.6 or math.hypot(m.click_x - cx_horse, m.click_y - cy_horse) <= 155.0 * sx_scale
                for m in mobs
            )
            if (
                arrived_mob
                or swarm_on_horse
                or (best_cluster is not None and (best_cluster.in_melee_range or best_cluster.dist_3d <= 3.4))
                or (target_status.locked and target_status.panel_alive)
            ):
                self._mob_state = "MOB_FIGHTING"
                self._mob_state_ts = now
                self._mob_panel_lost_ts = 0.0
                self._mob_w_nudge_count = 0
                self._maintain_space_attack(hwnd, refresh_sec=0.45)
                self.sub_state = "Slota Varıldı -> Kılıç Sallanıyor"
                return

            if el >= 0.45 and not world_scrolling:
                if best_cluster is None:
                    self.hp_detector.reset()
                    self._mob_state = "MOB_SEARCH"
                    return
                if best_cluster.dist_3d <= 4.2:
                    self._mob_state = "MOB_FIGHTING"
                    self._mob_state_ts = now
                    self._mob_panel_lost_ts = 0.0
                    self._mob_w_nudge_count = 0
                    self._maintain_space_attack(hwnd, refresh_sec=0.45)
                    self.sub_state = "Slota Yaklaşıldı -> Kılıç Sallanıyor"
                    return
                if el >= 0.75 and self._mob_w_nudge_count < 2 and (now - self._mob_last_reclick_ts) >= 0.65:
                    self._mob_w_nudge_count += 1
                    self._mob_last_reclick_ts = now
                    dx_pack = best_cluster.click_x - cx_horse
                    if abs(dx_pack) > captured.width * 0.16:
                        tk_p = "e" if dx_pack > 0 else "q"
                        self.navigator.notify_camera_turn(tk_p)
                        self.input.hold_key(tk_p, 0.16, hwnd)
                    self.sub_state = "Slota Sürülüyor (W)"
                    self.input.hold_key("w", 0.65, hwnd)
                    return
                if (now - self._mob_last_reclick_ts) >= 0.65 and self._mob_knockback_reclicks < 2:
                    self._mob_knockback_reclicks += 1
                    self._mob_last_reclick_ts = now
                    self._safe_frame_click(captured, best_cluster.click_x, best_cluster.click_y, jitter_px=3, clicks=1, fast=True)
                    return

            self.sub_state = f"Slota Koşuluyor ({el:.1f}sn)"

            # Water / obstacle check (1.15s coord progress or minimap water ahead)
            if self.config.use_map_navigation and self.navigator.is_minimap_water_ahead(captured.bgr):
                self._escape_water_zone(captured, escape_sec=2.2)
                self._mob_state = "MOB_SEARCH"
                return

            if self.config.use_map_navigation and self.navigator.player_xy is not None:
                anc_xy, anc_ts = self._mob_approach_anchor
                if anc_xy is None:
                    self._mob_approach_anchor = (self.navigator.player_xy, now)
                elif math.hypot(self.navigator.player_xy[0] - anc_xy[0], self.navigator.player_xy[1] - anc_xy[1]) >= 1.6:
                    self._mob_approach_anchor = (self.navigator.player_xy, now)
                elif el >= 0.65 and (now - anc_ts) >= 1.15:
                    self.navigator.record_collision(None, 0.0)
                    self.stats.obstacles_evaded += 1
                    side = self.navigator.choose_detour_side(captured.bgr, 0.0)
                    self.sub_state = "Slotta Engele Takıldı -> Yandan Geçiliyor"
                    self.input.hold_key("s", 0.20, hwnd)
                    self.input.hold_key(side, 0.85, hwnd)
                    self.hp_detector.reset()
                    self._mob_state = "MOB_SEARCH"
                    return

            # Hard approach timeout (3.8s without reaching pack)
            if el >= 3.8:
                self.hp_detector.reset()
                self._mob_state = "MOB_SEARCH"
            return

        if self._mob_state == "MOB_FIGHTING":
            fight_el = now - self._mob_state_ts
            panel_live = target_status.locked and target_status.panel_alive
            enemies_present = bool(cleave_mobs) or panel_live or swarm_on_horse

            # 1. Instant Death Stop: release Space on frame 0 when no panel, melee mobs, or close minimap swarm exist
            if not enemies_present:
                self._set_space_attack(False, hwnd)
                if self._mob_panel_lost_ts == 0.0:
                    self._mob_panel_lost_ts = now
                    self.sub_state = "Slot Temizlendi -> Durduruldu"
                    return
                if (now - self._mob_panel_lost_ts) >= 0.18:
                    self._tap_loot_twice(hwnd)
                    self._last_loot_ts = now
                    self.stats.mobs_cleared += 1
                    self.hp_detector.reset()
                    self._mob_state = "MOB_SEARCH"
                return

            self._mob_panel_lost_ts = 0.0

            # 2. Knockback / Out-of-Reach Chase: only when locked target took zero damage for >=1.55s
            if panel_live and target_status.last_damage_age_sec >= 1.55:
                self._set_space_attack(False, hwnd)
                if (
                    self._mob_knockback_reclicks < 3
                    and (now - self._mob_last_reclick_ts) >= 0.70
                    and best_cluster is not None
                    and best_cluster.dist_3d <= 14.0
                ):
                    self._mob_knockback_reclicks += 1
                    self._mob_last_reclick_ts = now
                    hp_pct = int(round(target_status.hp_ratio * 100))
                    self.sub_state = f"Savrulan Slota Yaklaşılıyor (HP ~%{hp_pct})"
                    self._safe_frame_click(
                        captured, best_cluster.nearest_click_x, best_cluster.nearest_click_y, jitter_px=3, clicks=1, fast=True
                    )
                    self._mob_state = "MOB_APPROACHING"
                    self._mob_state_ts = now
                    self._mob_approach_anchor = (self.navigator.player_xy, now)
                    return
                if target_status.last_damage_age_sec >= 3.2 or fight_el >= 14.0:
                    self._set_space_attack(False, hwnd)
                    self.hp_detector.reset()
                    self._mob_state = "MOB_SEARCH"
                return

            # 3. Active Cleave: hold Space with periodic typematic refresh until pack drops
            self._maintain_space_attack(hwnd, refresh_sec=0.45)
            if panel_live:
                hp_pct = int(round(target_status.hp_ratio * 100))
                self.sub_state = f"Slot Kesiliyor (HP ~%{hp_pct} | {fight_el:.1f}sn)"
            elif swarm_on_horse and not cleave_mobs:
                self.sub_state = f"Slot Kesiliyor (Minimap {mm_close_mobs} yakın | {fight_el:.1f}sn)"
            else:
                self.sub_state = f"Slot Kesiliyor ({len(cleave_mobs)} yakın | {fight_el:.1f}sn)"

            # Periodic Cesaret Pelerini pull while cleaving
            if self.config.mob_pull_key != "none" and (now - self._last_pull_ts) >= max(2.5, float(self.config.mob_pull_interval_sec)):
                self.input.tap_key(self.config.mob_pull_key, hwnd)
                self._last_pull_ts = now

            # Periodic AoE / Buff skill key
            if self.config.mob_skill_key != "none" and (now - self._last_skill_ts) >= max(3.0, float(self.config.mob_skill_interval_sec)):
                self.input.tap_key(self.config.mob_skill_key, hwnd)
                self._last_skill_ts = now

            # Periodic loot pickup while clearing
            if self.config.loot_key != "none" and (now - self._last_loot_ts) >= 1.5:
                self.input.tap_key(self.config.loot_key, hwnd)
                self._last_loot_ts = now

            if fight_el >= 18.0:
                self._set_space_attack(False, hwnd)
                self.hp_detector.reset()
                self._mob_state = "MOB_SEARCH"
            return

    def _step_mob_stationary(self, captured: CapturedFrame) -> None:
        """Stationary horseback mode (for in-game Oto-Pelerin): zero movement, zero mouse clicks, continuous Space."""
        hwnd = captured.hwnd
        now = time.time()
        self._maintain_space_attack(hwnd, refresh_sec=0.45)

        if self.config.mob_pull_key != "none" and (now - self._last_pull_ts) >= max(2.5, float(self.config.mob_pull_interval_sec)):
            self.input.tap_key(self.config.mob_pull_key, hwnd)
            self._last_pull_ts = now
            self.input.key_down("space", hwnd)
            self._last_space_refresh_ts = time.time()

        if self.config.mob_skill_key != "none" and (now - self._last_skill_ts) >= max(3.0, float(self.config.mob_skill_interval_sec)):
            self.input.tap_key(self.config.mob_skill_key, hwnd)
            self._last_skill_ts = now
            self.input.key_down("space", hwnd)
            self._last_space_refresh_ts = time.time()

        if self.config.loot_key != "none" and (now - self._last_loot_ts) >= 1.6:
            self.input.tap_key(self.config.loot_key, hwnd)
            self._last_loot_ts = now
            self.input.key_down("space", hwnd)
            self._last_space_refresh_ts = time.time()

        self.sub_state = "Sabit Kesim Aktif (At Üstü Space | Oto-Pelerin)"

    def _advance_across_map(self, captured: CapturedFrame, stop_on_mobs: bool = False) -> None:
        # Never roam away if top target HP bar is still open
        if (
            self.config.farm_target_mode in ("metin", "hybrid")
            and self.config.use_hp_bar_detection
            and self.hp_detector._locked
            and self.hp_detector.update(captured.bgr).panel_alive
        ):
            self._farm_state = "APPROACHING_AND_ATTACKING"
            self._arrived = True
            self.sub_state = "Aktif Metin Kesimi Sürüyor (Üst Bar Açık)"
            return
        hwnd = captured.hwnd
        cx_screen, cy_screen = captured.width // 2, captured.height // 2
        walk_sec = max(5.0, float(self.config.roam_walk_duration_sec))
        target_disp = 65.0
        roam_start_xy = self.navigator.player_xy

        # 1. Multi-point Patrol Route steering (highest priority when enabled)
        patrol_active = False
        patrol_label = ""
        patrol_start_idx = -1
        if self.config.use_patrol_route and self.config.patrol_waypoints:
            p_info = self.navigator.current_patrol_target()
            if p_info is not None:
                patrol_active = True
                patrol_start_idx = p_info[2]
                t_key, t_dur, p_walk_sec, patrol_label = self.navigator.compute_patrol_step(captured.bgr)
                walk_sec = max(1.1, p_walk_sec)
                if t_key in ("q", "e"):
                    self._roam_dir = t_key
                    self.sub_state = f"{patrol_label} Yöneliniyor"
                    self.navigator.notify_camera_turn(t_key)
                    self.input.hold_key(t_key, t_dur, hwnd)
        else:
            # 2. Road-aware, forward-biased minimap steering (NO random 45% back-and-forth flipping!)
            roam_ang = (
                self.navigator.find_best_roam_heading(captured.bgr) if self.config.use_map_navigation else None
            )
            if roam_ang is not None and self.navigator.heading_rad is not None:
                err = wrap_angle(roam_ang - self.navigator.heading_rad)
                if abs(err) > 0.24:
                    t_key = "e" if (err * self.navigator._e_yaw_sign) > 0 else "q"
                    t_dur = min(1.05, max(0.16, abs(err) * 0.32))
                    self._roam_dir = t_key
                    self.sub_state = "Yola / Açık Alana Yöneliniyor"
                    self.navigator.notify_camera_turn(t_key)
                    self.input.hold_key(t_key, t_dur, hwnd)
            else:
                turn_key = self.navigator.should_turn_before_roam(captured.bgr) if self.config.use_map_navigation else None
                if turn_key in ("q", "e"):
                    self._roam_dir = turn_key
                    self.sub_state = "Dağ/Sınır Algılandı -> Açık Alana Dönülüyor"
                    self.navigator.notify_camera_turn(turn_key)
                    self.input.hold_key(turn_key, 0.42, hwnd)

        if self.config.roam_move_mode == "w_key":
            self.sub_state = (
                f"{patrol_label} İlerleniyor"
                if patrol_active
                else f"Konum Değiştiriliyor (+0/{int(target_disp)}m | 0.0sn)"
            )
            self.motion_tracker.reset()
            start_ts = time.perf_counter()
            last_zoom_ts = start_ts
            last_steer_ts = start_ts
            stuck_streak = 0
            mid_detours = 0
            water_turns = 0
            walk_anchor_xy = self.navigator.player_xy
            walk_anchor_ts = time.perf_counter()

            spotted_during_walk = False
            water_stop = False
            self.input.key_down("w", hwnd)
            try:
                while (time.perf_counter() - start_ts) < walk_sec:
                    self.input.check_safety(hwnd)
                    time.sleep(0.24)
                    live = self.capture.capture(hwnd)
                    if live is None:
                        break
                    self.last_raw_frame = live.bgr
                    self.navigator.update_pose(live.bgr, commanded_screen_alpha=0.0)
                    if self._should_check_alarm(live) and self.guard.check_frame_async(live.bgr):
                        self._enter_alarm_state()
                        break

                    now_loop = time.perf_counter()
                    elapsed_walk = now_loop - start_ts

                    if self.config.use_map_navigation and self.navigator.is_minimap_water_ahead(live.bgr):
                        if water_turns < 2:
                            water_turns += 1
                            inland_ang = self.navigator.find_safest_inland_heading(live.bgr)
                            if inland_ang is not None and self.navigator.heading_rad is not None:
                                err_w = wrap_angle(inland_ang - self.navigator.heading_rad)
                                if abs(err_w) > 0.22:
                                    tk_w = "e" if (err_w * self.navigator._e_yaw_sign) > 0 else "q"
                                    td_w = min(0.95, max(0.18, abs(err_w) * 0.34))
                                    self.input.key_up("w")
                                    self.navigator.notify_camera_turn(tk_w)
                                    self.input.hold_key(tk_w, td_w, hwnd)
                                    self.input.key_down("w", hwnd)
                                    last_steer_ts = time.perf_counter()
                                    continue
                        self.sub_state = "Önde Su Algılandı -> Duruldu"
                        water_stop = True
                        break

                    # Periodic live road steering every 2.2s while galloping across the map
                    if (
                        not patrol_active
                        and self.config.use_map_navigation
                        and (now_loop - last_steer_ts) >= 2.2
                    ):
                        last_steer_ts = now_loop
                        steer_ang = self.navigator.find_best_roam_heading(live.bgr)
                        if steer_ang is not None and self.navigator.heading_rad is not None:
                            err_s = wrap_angle(steer_ang - self.navigator.heading_rad)
                            if abs(err_s) > 0.35:
                                tk_s = "e" if (err_s * self.navigator._e_yaw_sign) > 0 else "q"
                                td_s = min(0.45, max(0.12, abs(err_s) * 0.25))
                                self.navigator.notify_camera_turn(tk_s)
                                self.input.hold_key(tk_s, td_s, hwnd)

                    # Check real world displacement across minimap
                    disp = 0.0
                    if roam_start_xy is not None and self.navigator.player_xy is not None:
                        disp = math.hypot(
                            self.navigator.player_xy[0] - roam_start_xy[0],
                            self.navigator.player_xy[1] - roam_start_xy[1],
                        )
                    if not patrol_active:
                        self.sub_state = f"Konum Değiştiriliyor (+{int(round(disp))}/{int(target_disp)}m | {elapsed_walk:.1f}sn)"

                    # Periodically scan distant horizon (adaptive to CUDA GPU vs CPU-only laptops)
                    walk_zoom_interval = 0.65 if self.detector.using_cuda else 1.25
                    do_zoom = self.config.use_horizon_zoom and (now_loop - last_zoom_ts) >= walk_zoom_interval
                    if do_zoom:
                        last_zoom_ts = now_loop

                    dets: list[Detection] = []
                    spotted: Optional[Detection] = None
                    if self.config.farm_target_mode in ("metin", "hybrid"):
                        dets = self.detector.detect(live.bgr, allow_horizon_zoom=False)
                        spotted = self.detector.select_nearest(
                            dets, live.width, live.height, navigator=self.navigator, frame_bgr=live.bgr
                        )
                        if spotted is None and do_zoom:
                            tile_dets = self.detector.detect_horizon_tiles(live.bgr)
                            spotted = self.detector.select_nearest(
                                tile_dets, live.width, live.height, navigator=self.navigator, frame_bgr=live.bgr
                            )
                            if tile_dets:
                                dets = tile_dets

                    mobs_w: list[MobTarget] = []
                    cl_w: Optional[MobCluster] = None
                    if stop_on_mobs or self.config.farm_target_mode == "mob":
                        mobs_w, cl_w = self.mob_detector.detect_mobs(live.bgr, navigator=self.navigator)

                    self._emit_snapshot(live.bgr, dets, spotted, False, 0.0, 0.0, mobs=mobs_w, best_cluster=cl_w)
                    if spotted is not None:
                        self.sub_state = "Koşarken Metin Bulundu! (Frenleniyor)"
                        spotted_during_walk = True
                        break
                    if stop_on_mobs and (
                        cl_w is not None
                        or self.mob_detector.count_minimap_close_mobs(
                            live.bgr, self.navigator.minimap_center, radius_px=18
                        )
                        >= 2
                    ):
                        self.sub_state = (
                            f"Koşarken Slot Bulundu ({cl_w.member_count}'li grup)!"
                            if cl_w is not None
                            else "Koşarken Yakın Slot Algılandı!"
                        )
                        break

                    if patrol_active:
                        p_now = self.navigator.current_patrol_target()
                        if p_now is not None and p_now[2] != patrol_start_idx:
                            self.sub_state = f"Devriye Noktasına Ulaşıldı -> P{p_now[2] + 1}/{p_now[3]}"
                            break
                    elif elapsed_walk >= 4.0 and disp >= target_disp:
                        self.sub_state = f"Yeni Bölgeye Ulaşıldı (+{int(round(disp))}m)"
                        break

                    # Real (X, Y) coordinate obstacle check (MotionTracker fallback ONLY when coords unreadable)
                    now_walk = time.perf_counter()
                    stuck_now = False
                    if self.config.use_map_navigation and self.navigator.player_xy is not None:
                        if walk_anchor_xy is None:
                            walk_anchor_xy = self.navigator.player_xy
                            walk_anchor_ts = now_walk
                        elif math.hypot(
                            self.navigator.player_xy[0] - walk_anchor_xy[0],
                            self.navigator.player_xy[1] - walk_anchor_xy[1],
                        ) >= 1.4:
                            walk_anchor_xy = self.navigator.player_xy
                            walk_anchor_ts = now_walk
                        elif elapsed_walk > 0.85 and (now_walk - walk_anchor_ts) >= 1.00:
                            stuck_now = True
                    else:
                        scrolling, _ = self.motion_tracker.update(live.bgr)
                        if elapsed_walk > 0.7:
                            if not scrolling:
                                stuck_streak += 1
                                if stuck_streak >= 3:
                                    stuck_now = True
                            else:
                                stuck_streak = 0

                    if stuck_now:
                        if mid_detours < 2 and elapsed_walk < (walk_sec - 0.8):
                            mid_detours += 1
                            stuck_streak = 0
                            self.input.key_up("w")
                            side = self.navigator.choose_detour_side(live.bgr, 0.0)
                            self.input.hold_key(side, 0.45, hwnd)
                            self.navigator.notify_camera_turn(self._roam_dir)
                            self.input.hold_key(self._roam_dir, 0.35, hwnd)
                            self.input.key_down("w", hwnd)
                            walk_anchor_xy = self.navigator.player_xy
                            walk_anchor_ts = time.perf_counter()
                        else:
                            self.navigator.record_collision(None, 0.0)
                            stuck_streak = 3
                            break
            finally:
                self.input.key_up("w")

            if spotted_during_walk and self.mode == "FARMING":
                self.input.hold_key("s", 0.07, hwnd)
                time.sleep(0.20)
                self.motion_tracker.reset()
                self._just_rotated_camera = True
            elif water_stop and self.mode == "FARMING":
                self._escape_water_zone(captured, escape_sec=2.8)
            elif stuck_streak >= 3 and self.mode == "FARMING":
                self.sub_state = "Engelden Kaçılıyor"
                side = self.navigator.choose_detour_side(captured.bgr, 0.0)
                self.input.hold_key(side, 0.45, hwnd)
                self.input.hold_key(self._roam_dir, 0.45, hwnd)
            elif self.mode == "FARMING":
                # Clean ~3s cruise completed -> brake briefly and immediately trigger a crisp 360° scan
                self.input.hold_key("s", 0.06, hwnd)
                time.sleep(0.12)
                self._just_rotated_camera = True

        elif self.config.roam_move_mode == "click_ground":
            self.sub_state = "Haritada İlerleniyor (Tıklama)"
            for _ in range(2):
                angle = random.uniform(-0.7, 0.7)
                rx = int(cx_screen + math.sin(angle) * min(380, captured.width * 0.36))
                ry = int(cy_screen - math.cos(angle) * min(240, captured.height * 0.32))
                self._safe_frame_click(captured, rx, ry, jitter_px=10, clicks=1, fast=False)
                time.sleep(min(2.2, walk_sec * 0.5))
                live = self.capture.capture(hwnd)
                if live is not None:
                    self.navigator.update_pose(live.bgr, commanded_screen_alpha=0.0)
                    dets = self.detector.detect(live.bgr)
                    if self.detector.select_nearest(dets, live.width, live.height, navigator=self.navigator, frame_bgr=live.bgr) is not None:
                        break
        else:
            self.sub_state = "Sabit Tarama (Beklemede)"
            time.sleep(0.5)

    def _rotate_camera(self, captured: CapturedFrame, duration: Optional[float] = None) -> None:
        if self.config.camera_rotate_mode == "right_drag":
            sx, sy = captured.frame_to_screen(captured.width // 2, captured.height // 2)
            dx = random.randint(140, 190) * (1 if self._roam_dir == "e" else -1)
            self.input.right_drag_camera(sx, sy, dx, captured.hwnd, duration=random.uniform(0.20, 0.28))
        else:
            self.navigator.notify_camera_turn(self._roam_dir)
            hold_dur = duration if duration is not None else random.uniform(0.21, 0.26)
            self.input.hold_key(self._roam_dir, hold_dur, captured.hwnd)

    def _run_loop(self) -> None:
        fps = 0.0
        last_ts = time.perf_counter()

        while not self._stop_flag.is_set():
            loop_start = time.perf_counter()
            mode = self.mode
            if mode in ("IDLE", "PAUSED_ALARM"):
                self.grabber.pause()
                time.sleep(0.10)
                continue

            use_async = self.detector.using_cuda
            captured: Optional[CapturedFrame] = None
            raw_bgra: Optional[np.ndarray] = None
            if use_async:
                self.grabber.set_target_hwnd(self.target_hwnd)
                self.grabber.start()
                pkt = self.grabber.get_latest(wait_new_sec=0.055)
                if pkt is not None:
                    captured, raw_bgra = pkt
            else:
                self.grabber.pause()
                captured = self.capture.capture(self.target_hwnd)

            if captured is None:
                self.status_text = "Hedef pencere bulunamadı veya simge durumunda! Pencereyi açıp tekrar seçin."
                self.input.release_all()
                self._emit_snapshot(None, [], None, False, 0.0, 0.0)
                time.sleep(0.30)
                continue

            self.last_raw_frame = captured.bgr
            self.navigator.update_pose(captured.bgr, commanded_screen_alpha=self._active_screen_alpha)
            if self._atlas_was_loaded and self.navigator.atlas is None:
                self._atlas_was_loaded = False
                self._atlas_scan_attempted = False

            # Highest Priority: Bot Check Stop-and-Alarm Guard (runs even in background, skipping only if our GUI covers center)
            if self._should_check_alarm(captured) and self.guard.check_frame_async(captured.bgr):
                self._enter_alarm_state()
                self._emit_snapshot(captured.bgr, [], None, False, fps, 0.0)
                continue

            # One-time in-game 'M' Big Map (Atlas) scan at start of Metin farming (NEVER mid-fight!)
            if (
                mode == "FARMING"
                and self.config.farm_target_mode == "metin"
                and self._farm_state != "APPROACHING_AND_ATTACKING"
                and self.config.use_atlas_map_scan
                and self.navigator.atlas is None
                and not self._atlas_scan_attempted
            ):
                try:
                    self._try_scan_atlas_map(captured)
                    refreshed = self.capture.capture(self.target_hwnd)
                    if refreshed is not None:
                        captured = refreshed
                        self.last_raw_frame = captured.bgr
                except FailsafeTriggered as exc:
                    self.input.release_all()
                    with self._lock:
                        self.mode = "IDLE"
                        self.sub_state = "Güvenlik Durdurması"
                        self.status_text = str(exc)
                    continue

            # Read player own HP/SP vitals (<0.15ms) and fire Auto-Potion when below threshold
            vitals = self.vitals_reader.read(captured.bgr)
            if (
                mode == "FARMING"
                and self.config.auto_pot_enabled
                and self.config.hp_pot_key != "none"
                and vitals.bars_visible
                and (vitals.hp_ratio * 100.0) <= float(self.config.auto_pot_hp_threshold)
                and (time.time() - self._last_pot_ts) >= 0.85
            ):
                try:
                    self.input.tap_key(self.config.hp_pot_key, captured.hwnd)
                    self._last_pot_ts = time.time()
                    if self._space_held:
                        self.input.key_down("space", captured.hwnd)
                        self._last_space_refresh_ts = time.time()
                except FailsafeTriggered:
                    pass

            target_mode = self.config.farm_target_mode

            # Skip YOLO completely in pure mob / stationary mob modes OR while actively breaking a Metin stone
            skip_yolo = (target_mode in ("mob", "mob_stationary")) or (
                mode == "FARMING"
                and self._farm_state == "APPROACHING_AND_ATTACKING"
                and self.config.use_hp_bar_detection
                and self.hp_detector._locked
            )

            t0 = time.perf_counter()
            if skip_yolo:
                dets = []
                chosen = None
            else:
                force_zoom = self._just_rotated_camera
                if self._just_rotated_camera:
                    self.detector.reset_temporal_tracker()
                self._just_rotated_camera = False
                cand_conf = max(0.24, self.config.confidence_threshold - 0.08)
                high_conf = max(0.48, self.config.confidence_threshold + 0.14)
                raw_dets = self.detector.detect(captured.bgr, conf_thresh=cand_conf, allow_horizon_zoom=False)
                dets = self.detector.filter_temporal_confirmed(
                    raw_dets, high_conf=high_conf, min_hits=2, max_age_sec=0.55
                )
                chosen = self.detector.select_nearest(
                    dets, captured.width, captured.height, navigator=self.navigator, frame_bgr=captured.bgr
                )
                # Continuous 1 full + 3 horizon tiles on CUDA GPU (25.8ms overlapped with async capture); throttled on CPU
                zoom_interval = 0.0 if self.detector.using_cuda else 0.95
                if (
                    chosen is None
                    and self.config.use_horizon_zoom
                    and (force_zoom or (time.time() - self.detector._last_horizon_zoom_ts) >= zoom_interval)
                ):
                    self.detector._last_horizon_zoom_ts = time.time()
                    raw_tiles = self.detector.detect_horizon_tiles(captured.bgr, conf_thresh=cand_conf)
                    tile_dets = self.detector.filter_temporal_confirmed(
                        raw_tiles, high_conf=high_conf, min_hits=2, max_age_sec=0.65
                    )
                    chosen = self.detector.select_nearest(
                        tile_dets, captured.width, captured.height, navigator=self.navigator, frame_bgr=captured.bgr
                    )
                    if tile_dets:
                        dets = tile_dets

            # Detect monster packs only in roving 'mob' or 'hybrid' (skip completely in 'mob_stationary' for ~0% CPU!)
            mobs: list[MobTarget] = []
            best_cluster: Optional[MobCluster] = None
            if target_mode == "mob" or (
                target_mode == "hybrid"
                and not (mode == "FARMING" and self._farm_state == "APPROACHING_AND_ATTACKING")
                and chosen is None
            ):
                mobs, best_cluster = self.mob_detector.detect_mobs(captured.bgr, navigator=self.navigator)

            if self.config.use_hp_bar_detection or target_mode in ("mob", "mob_stationary", "hybrid"):
                target_status = self.hp_detector.update(captured.bgr)
                if mode == "WATCH_ONLY" and target_status.locked and not target_status.panel_alive:
                    self.hp_detector.reset()
                elif mode == "FARMING" and target_mode == "mob_stationary" and target_status.locked and not target_status.panel_alive:
                    self.stats.mobs_cleared += 1
                    self.hp_detector.reset()
            else:
                target_status = TargetStatus()
            world_scrolling, center_combat_active = self.motion_tracker.update(captured.bgr)
            hp_visible = target_status.panel_alive
            infer_ms = (time.perf_counter() - t0) * 1000.0

            now_perf = time.perf_counter()
            dt = max(1e-4, now_perf - last_ts)
            fps = 0.8 * fps + 0.2 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            last_ts = now_perf
            if mode == "FARMING":
                self.stats.active_farm_sec += min(2.0, dt)

            try:
                self.debug_events.note_state(mode, self._farm_state, self.sub_state)
                if self.debug_enabled:
                    self.debug_rows = collect_debug_rows(
                        self, captured, dets, chosen, target_status, world_scrolling, center_combat_active, fps, infer_ms
                    )
            except Exception as dbg_exc:
                self.debug_rows = [("HATA", "Debug verisi toplanamadı", repr(dbg_exc), True)]

            self._emit_snapshot(
                captured.bgr, dets, chosen, hp_visible, fps, infer_ms, mobs=mobs, best_cluster=best_cluster, vitals=vitals
            )

            if mode == "FARMING":
                try:
                    if target_mode == "metin":
                        self._set_space_attack(False, captured.hwnd)
                        self._step_farming(captured, dets, chosen, target_status, world_scrolling, center_combat_active)
                    elif target_mode == "mob":
                        self._step_mob_farming(captured, mobs, best_cluster, target_status, world_scrolling, center_combat_active)
                    elif target_mode == "mob_stationary":
                        self._step_mob_stationary(captured)
                    else:
                        # Hybrid mode: prioritize Metin stone whenever detected or actively breaking; else farm mobs
                        if self._farm_state == "APPROACHING_AND_ATTACKING" or chosen is not None:
                            self._set_space_attack(False, captured.hwnd)
                            self._mob_state = "MOB_SEARCH"
                            self._step_farming(captured, dets, chosen, target_status, world_scrolling, center_combat_active)
                        else:
                            self._step_mob_farming(captured, mobs, best_cluster, target_status, world_scrolling, center_combat_active)
                except FailsafeTriggered as exc:
                    self.input.release_all()
                    self._space_held = False
                    with self._lock:
                        self.mode = "IDLE"
                        self.sub_state = "Güvenlik Durdurması"
                        self.status_text = str(exc)
                except Exception as exc:
                    logger.exception("Farming loop error")
                    self.input.release_all()
                    self._space_held = False
                    with self._lock:
                        self.mode = "IDLE"
                        self.sub_state = "Hata"
                        self.status_text = f"Hata nedeniyle durduruldu: {exc}"

            # Lock quiet 20 FPS budget on CUDA GPU (overlapped with ~22 Hz async mss capture); light pacing on CPU-only PCs
            if self.detector.using_cuda:
                target_interval = 0.050
                min_sleep = 0.005
            else:
                if mode == "FARMING" and target_mode == "mob":
                    target_interval = 0.10
                elif mode == "FARMING" and target_mode == "metin" and not skip_yolo:
                    target_interval = 0.13
                else:
                    target_interval = 0.16
                min_sleep = 0.015
            loop_elapsed = time.perf_counter() - loop_start
            time.sleep(max(min_sleep, target_interval - loop_elapsed))
