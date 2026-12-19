"""Monster nameplate & pack detector (player/horse immune), own HP/SP vitals reader, and minimap mob radar."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import AppConfig
from .detectors import detect_right_inventory_left_x, is_in_top_right_hud
from .navigator import MapNavigator, Stone3DEstimate, wrap_angle


@dataclass
class PlayerVitals:
    hp_ratio: float = 1.0
    sp_ratio: float = 1.0
    bars_visible: bool = False


class PlayerVitalsReader:
    """Fast (<0.15 ms) reader for the bottom-left player HP (red) and SP (blue) status bars."""

    def __init__(self) -> None:
        self._max_bar_cols: int = 61

    def read(self, frame_bgr: Optional[np.ndarray]) -> PlayerVitals:
        if frame_bgr is None or frame_bgr.size == 0:
            return PlayerVitals()
        h, w = frame_bgr.shape[:2]
        if w < 400 or h < 300:
            return PlayerVitals()

        sy = h / 1032.0
        sx = w / 1920.0
        y1 = max(0, h - int(round(48 * sy)))
        y2 = max(y1 + 8, h - max(4, int(round(5 * sy))))
        x1 = max(0, int(round(16 * sx)))
        x2 = min(w, int(round(125 * sx)))
        if (x2 - x1) < 20 or (y2 - y1) < 8:
            return PlayerVitals()

        patch = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)

        ph = patch.shape[0]
        mid = ph // 2

        red_mask = (((H <= 12) | (H >= 166)) & (S >= 100) & (V >= 80))
        blue_mask = ((H >= 95) & (H <= 135) & (S >= 100) & (V >= 80))

        top_red = red_mask[: min(ph, mid + 4), :]
        bot_blue = blue_mask[max(0, mid - 2) :, :]

        red_cols = int(np.max(np.sum(top_red, axis=1))) if top_red.size > 0 else 0
        blue_cols = int(np.max(np.sum(bot_blue, axis=1))) if bot_blue.size > 0 else 0

        expected_full = max(24, int(round(61 * sx)))
        self._max_bar_cols = max(expected_full, self._max_bar_cols, red_cols, blue_cols)
        bars_visible = (red_cols >= 4) or (blue_cols >= 6)

        return PlayerVitals(
            hp_ratio=min(1.0, red_cols / float(max(1, self._max_bar_cols))),
            sp_ratio=min(1.0, blue_cols / float(max(1, self._max_bar_cols))),
            bars_visible=bars_visible,
        )


@dataclass
class MobTarget:
    tag_x: int
    tag_y: int
    tag_w: int
    tag_h: int
    click_x: int
    click_y: int
    dist_3d: float
    is_aggressive: bool = False


@dataclass
class MobCluster:
    click_x: int
    click_y: int
    nearest_click_x: int
    nearest_click_y: int
    member_count: int
    dist_3d: float
    in_melee_range: bool


class MonsterPackDetector:
    """Detects Alfa2 monster nameplates/bodies with strict other-player & horse exclusion and pack clustering."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._ignore_spots: list[tuple[int, int, float]] = []  # (x, y, expire_ts)
        self._k3 = np.ones((3, 3), np.uint8)
        self._k_pg = np.ones((3, 9), np.uint8)
        self._k_mob = np.ones((3, 11), np.uint8)

    def add_ignore_spot(self, x: int, y: int, duration_sec: float = 4.5) -> None:
        self._ignore_spots.append((int(x), int(y), time.time() + max(0.5, duration_sec)))

    def clear_ignore_spots(self) -> None:
        self._ignore_spots.clear()

    def is_spot_ignored(self, x: int, y: int, radius_px: float = 52.0) -> bool:
        now = time.time()
        self._ignore_spots = [(ix, iy, exp) for (ix, iy, exp) in self._ignore_spots if exp > now]
        for ix, iy, _ in self._ignore_spots:
            if math.hypot(x - ix, y - iy) <= radius_px:
                return True
        return False

    @staticmethod
    def _detect_right_inventory_left_x(frame_bgr: np.ndarray, _sx_hud: float = 1.0, _sy_hud: float = 1.0) -> Optional[int]:
        """Delegate to shared central detector in src/detectors.py (zero duplication)."""
        return detect_right_inventory_left_x(frame_bgr)

    @staticmethod
    def _has_two_text_rows(sub_bool: np.ndarray) -> bool:
        """Return True if a taller stacked mob-name component contains >= 2 distinct horizontal text rows."""
        if sub_bool.shape[0] < 14 or sub_bool.shape[1] < 20:
            return False
        row_sums = np.sum(sub_bool, axis=1).astype(np.float32)
        max_r = float(np.max(row_sums))
        if max_r < 4.0:
            return False
        active = row_sums >= max(2.0, 0.25 * max_r)
        # Count transitions from inactive -> active rows
        runs = 0
        in_run = False
        for flag in active:
            if flag and not in_run:
                runs += 1
                in_run = True
            elif not flag and in_run:
                in_run = False
        if runs >= 2:
            return True
        # Also detect two peaks separated by a clear horizontal valley (<52% of weaker peak)
        h_s = len(row_sums)
        mid1 = max(1, h_s // 3)
        mid2 = max(mid1 + 1, (2 * h_s) // 3)
        p1 = float(np.max(row_sums[:mid1]))
        p2 = float(np.max(row_sums[mid2:]))
        valley = float(np.min(row_sums[mid1:mid2]))
        return p1 >= 4.0 and p2 >= 4.0 and valley <= 0.52 * min(p1, p2)

    def detect_mobs(
        self, frame_bgr: Optional[np.ndarray], navigator: Optional[MapNavigator] = None
    ) -> tuple[list[MobTarget], Optional[MobCluster]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return [], None
        h, w = frame_bgr.shape[:2]
        if w < 400 or h < 300:
            return [], None

        sx_hud = max(0.55, w / 1920.0)
        sy_hud = max(0.55, h / 1032.0)
        top_ex = max(45, int(self.config.top_exclude_px), int(118 * sy_hud))
        bot_ex = max(115, int(self.config.bottom_exclude_px))
        y_off = min(h - 100, top_ex)
        y_end = max(y_off + 100, h - bot_ex)
        play_bgr = frame_bgr[y_off:y_end, :]

        gray = cv2.cvtColor(play_bgr, cv2.COLOR_BGR2GRAY)
        eroded = cv2.erode(gray, self._k3)
        outlined_gold = cv2.threshold(eroded, 56, 255, cv2.THRESH_BINARY_INV)[1]
        outlined_red = cv2.threshold(eroded, 72, 255, cv2.THRESH_BINARY_INV)[1]

        hsv = cv2.cvtColor(play_bgr, cv2.COLOR_BGR2HSV)
        gold_u8 = cv2.inRange(hsv, (15, 45, 152), (26, 210, 255))
        red1_u8 = cv2.inRange(hsv, (0, 88, 120), (13, 255, 255))
        red2_u8 = cv2.inRange(hsv, (165, 88, 120), (180, 255, 255))
        red_u8 = cv2.bitwise_or(red1_u8, red2_u8)
        mob_px = cv2.bitwise_or(
            cv2.bitwise_and(gold_u8, outlined_gold),
            cv2.bitwise_and(red_u8, outlined_red),
        )

        ph = play_bgr.shape[0]
        # Mask out Alfa2 top-right HUD (icon bar + Discord/Instagram + minimap + coords) inside play band
        # Alfa2's right social/minimap HUD stays ~310x265 px even on 1280x976 windows
        hud_rw = max(310, int(325 * sx_hud))
        hud_rh = max(265, int(272 * sy_hud))
        right_y = max(0, min(ph, hud_rh - y_off))
        if right_y > 0:
            mob_px[:right_y, max(0, w - hud_rw) :] = 0
        bar_y = max(0, min(ph, max(120, int(128 * sy_hud)) - y_off))
        if bar_y > 0:
            mob_px[:bar_y, max(0, w - max(650, int(835 * sx_hud))) :] = 0
        # Mask out left-side quest/horse icons ("Görevler", "Binicilik")
        ql_y1 = max(0, min(ph, int(210 * sy_hud) - y_off))
        ql_y2 = max(ql_y1, min(ph, int(480 * sy_hud) - y_off))
        if ql_y2 > ql_y1:
            mob_px[ql_y1:ql_y2, : int(95 * sx_hud)] = 0
        # Mask out open right-edge Envanter window (auto-detected, zero cost/loss when closed)
        inv_left = self._detect_right_inventory_left_x(frame_bgr, sx_hud, sy_hud)
        if inv_left is not None:
            inv_y1 = max(0, min(ph, int(225 * sy_hud) - y_off))
            mob_px[inv_y1:, max(0, inv_left - 24) :] = 0
        corner_y = max(0, min(ph, h - 180 - y_off))
        if corner_y < ph:
            mob_px[corner_y:, :150] = 0
            mob_px[corner_y:, max(0, w - 150) :] = 0
        # Mask out own character nameplate right above screen center
        self_y1 = max(0, min(ph, int(h * 0.49) - 22 - y_off))
        self_y2 = max(self_y1, min(ph, int(h * 0.49) + 22 - y_off))
        if self_y2 > self_y1:
            mob_px[self_y1:self_y2, max(0, w // 2 - int(72 * sx_hud)) : min(w, w // 2 + int(72 * sx_hud))] = 0

        # Neon-green "Lv. XX" detector:
        # - For OTHER players: exclude BOTH nameplate AND full player/horse body below (+145 px).
        # - For the USER's OWN character at screen center: mask ONLY the nameplate text row so melee mobs around the horse are NEVER erased!
        player_green = cv2.bitwise_and(cv2.inRange(hsv, (42, 115, 145), (78, 255, 255)), outlined_gold)
        pg_closed = cv2.morphologyEx(player_green, cv2.MORPH_CLOSE, self._k_pg)
        n_pg, _, pg_stats, _ = cv2.connectedComponentsWithStats(pg_closed)
        player_zones: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_pg):
            px, py, pw, p_bh, p_area = pg_stats[idx]
            if p_area >= 7 and pw >= 9:
                py_full = int(py) + y_off
                pg_cx = int(px) + int(pw) // 2
                pg_cy = py_full + int(p_bh) // 2
                is_own_player = (abs(pg_cx - w * 0.50) <= 110.0 * sx_hud) and (h * 0.40 <= pg_cy <= h * 0.56)
                if is_own_player:
                    player_zones.append((int(px) - 20, py_full - 10, int(px + pw) + 140, py_full + int(p_bh) + 10))
                else:
                    player_zones.append((int(px) - 40, py_full - 12, int(px + pw) + 165, py_full + int(p_bh) + 145))

        closed = cv2.morphologyEx(mob_px, cv2.MORPH_CLOSE, self._k_mob)
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(closed)

        min_bw = max(14, int(18 * sx_hud))
        max_bw = max(220, int(380 * sx_hud))
        min_bh = max(6, int(7 * sy_hud))
        single_bh_cap = max(16, int(18 * sy_hud))
        max_bh = max(28, int(34 * sy_hud))
        # Inner body/horse/damage-number exclusion ellipse (rejects compact self glitches, keeps surrounding packs)
        self_cx = w * 0.50
        self_cy = h * 0.525
        self_rx = 58.0 * sx_hud
        self_ry = 66.0 * sy_hud

        mobs: list[MobTarget] = []
        for idx in range(1, num_l):
            x, y, bw, bh, _area = stats[idx]
            x, y, bw, bh = int(x), int(y), int(bw), int(bh)
            if not (min_bw <= bw <= max_bw and min_bh <= bh <= max_bh):
                continue
            aspect = bw / float(max(1, bh))
            y_full = y + y_off
            cx_tag = x + bw // 2
            cy_mid = y_full + bh // 2
            if any(zx1 <= cx_tag <= zx2 and zy1 <= cy_mid <= zy2 for (zx1, zy1, zx2, zy2) in player_zones):
                continue

            # Reject compact red armor / horse-saddle / floating damage-number blobs right on the player
            if bw < int(115 * sx_hud):
                if ((cx_tag - self_cx) / self_rx) ** 2 + ((cy_mid - self_cy) / self_ry) ** 2 <= 1.0:
                    continue

            sub = mob_px[y : y + bh, x : x + bw] > 0
            if bh <= single_bh_cap:
                if aspect < 1.65:
                    continue
            else:
                if bw < int(32 * sx_hud) or aspect < 1.45:
                    continue
                if not self._has_two_text_rows(sub):
                    continue

            glyph_cnt = int(np.sum(sub))
            fill_ratio = glyph_cnt / float(max(1, bw * bh))
            if glyph_cnt < 10 or not (0.08 <= fill_ratio <= 0.62):
                continue
            horiz_trans = int(np.sum(sub[:, 1:] != sub[:, :-1]))
            if horiz_trans < max(7, int(bw * 0.30)):
                continue

            y_tag_bot = y_full + bh
            body_offset = int(round(16 + 34 * (y_tag_bot / float(h))))
            click_x = cx_tag
            click_y = min(h - bot_ex - 4, y_tag_bot + body_offset)
            if is_in_top_right_hud(click_x, click_y, w, h):
                continue

            if self.is_spot_ignored(click_x, click_y):
                continue

            # Calibrated ground-plane 3D distance relative to mounted player center (1m ≈ 31 px at player depth)
            cx_horse = w * 0.50
            cy_horse = h * 0.56
            y_horizon = 0.11 * h
            z_rel = max(0.35, min(6.0, (cy_horse - y_horizon) / max(18.0, float(click_y) - y_horizon)))
            px_per_meter = max(8.0, 31.0 * (w / 1920.0))
            fwd_m = 14.5 * (z_rel - 1.0)
            lat_m = ((click_x - cx_horse) / px_per_meter) * z_rel
            dist_3d = max(0.5, math.hypot(lat_m, fwd_m))
            alpha = math.atan2(click_x - cx_horse, 0.675 * w)
            est = Stone3DEstimate(dist_3d=dist_3d, forward_z=fwd_m, lateral_x=lat_m, bearing_offset_rad=alpha)

            if navigator is not None:
                if navigator.player_xy is not None and navigator.heading_rad is not None:
                    rel_b = math.atan2(lat_m, max(1.0, fwd_m + 5.0))
                    ang_w = wrap_angle(navigator.heading_rad + rel_b)
                    wxy: Optional[tuple[int, int]] = (
                        int(round(navigator.player_xy[0] + dist_3d * math.cos(ang_w))),
                        int(round(navigator.player_xy[1] + dist_3d * math.sin(ang_w))),
                    )
                else:
                    wxy = None
                if navigator.is_stone_blacklisted(wxy, est):
                    continue
                if navigator.is_outside_zone(wxy):
                    continue
                if dist_3d > 8.0 and navigator.is_ray_blocked(wxy):
                    continue

            is_agg = bool(
                cv2.countNonZero(red_u8[y : y + bh, x : x + bw]) > cv2.countNonZero(gold_u8[y : y + bh, x : x + bw])
            )
            mobs.append(
                MobTarget(
                    tag_x=x,
                    tag_y=y_full,
                    tag_w=bw,
                    tag_h=bh,
                    click_x=click_x,
                    click_y=click_y,
                    dist_3d=float(dist_3d),
                    is_aggressive=is_agg,
                )
            )

        if not mobs:
            return [], None

        # Cluster nearby mobs (<= 165 px) into monster packs and rank by density + calibrated 3D closeness
        cx_horse, cy_horse = w * 0.50, h * 0.56
        melee_px_limit = 88.0 * (w / 1920.0)
        best_cluster: Optional[MobCluster] = None
        best_score = 1e9

        for m in mobs:
            members = [o for o in mobs if math.hypot(o.click_x - m.click_x, o.click_y - m.click_y) <= 165.0]
            members.sort(key=lambda o: o.dist_3d)
            nearest = members[0]
            avg_x = int(round(sum(o.click_x for o in members) / len(members)))
            avg_y = int(round(sum(o.click_y for o in members) / len(members)))
            min_d = nearest.dist_3d
            in_melee = (min_d <= 2.4) and (math.hypot(nearest.click_x - cx_horse, nearest.click_y - cy_horse) <= melee_px_limit)
            score = min_d - min(5, len(members) - 1) * 2.4
            if score < best_score:
                best_score = score
                best_cluster = MobCluster(
                    click_x=avg_x,
                    click_y=avg_y,
                    nearest_click_x=nearest.click_x,
                    nearest_click_y=nearest.click_y,
                    member_count=len(members),
                    dist_3d=min_d,
                    in_melee_range=in_melee,
                )

        return mobs, best_cluster

    @staticmethod
    def count_minimap_close_mobs(
        frame_bgr: Optional[np.ndarray],
        minimap_center: Optional[tuple[int, int]],
        radius_px: int = 18,
    ) -> int:
        """Count red monster dot components clustered tightly around the player on the minimap."""
        if frame_bgr is None or frame_bgr.size == 0 or minimap_center is None:
            return 0
        h, w = frame_bgr.shape[:2]
        mcx, mcy = minimap_center
        rad = max(8, int(radius_px))
        if not (rad <= mcx < w - rad and rad <= mcy < h - rad):
            return 0
        patch = frame_bgr[mcy - rad : mcy + rad, mcx - rad : mcx + rad]
        b, g, r = cv2.split(patch)
        yy, xx = np.ogrid[: 2 * rad, : 2 * rad]
        dist_sq = (xx - rad) ** 2 + (yy - rad) ** 2
        in_ring = (dist_sq <= rad * rad) & (dist_sq >= 3.5 * 3.5)
        red_mask = (in_ring & (r > 145) & (g < 62) & (b < 62)).astype(np.uint8)
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(red_mask)
        count = 0
        for idx in range(1, num_l):
            if int(stats[idx, 4]) >= 2:
                count += 1
        return count

    @staticmethod
    def find_minimap_mob_heading(
        frame_bgr: Optional[np.ndarray],
        minimap_center: Optional[tuple[int, int]],
        navigator: Optional[MapNavigator] = None,
    ) -> Optional[float]:
        """Return world bearing angle (rad) toward the densest unblocked red-dot monster cluster on the minimap."""
        if frame_bgr is None or frame_bgr.size == 0 or minimap_center is None:
            return None
        h, w = frame_bgr.shape[:2]
        mcx, mcy = minimap_center
        rad = 50
        if not (rad <= mcx < w - rad and rad <= mcy < h - rad):
            return None

        patch = frame_bgr[mcy - rad : mcy + rad, mcx - rad : mcx + rad]
        b, g, r = cv2.split(patch)
        yy, xx = np.ogrid[: 2 * rad, : 2 * rad]
        dist_sq = (xx - rad) ** 2 + (yy - rad) ** 2
        in_ring = (dist_sq <= 47**2) & (dist_sq >= 7**2)
        red_mask = (in_ring & (r > 145) & (g < 62) & (b < 62)).astype(np.uint8)

        num_l, _, stats, centroids = cv2.connectedComponentsWithStats(red_mask)
        dots: list[tuple[float, float, float]] = []  # (angle, dist_px, weight)
        for idx in range(1, num_l):
            area = int(stats[idx, 4])
            if area < 2:
                continue
            dx = float(centroids[idx][0] - rad)
            dy = float(centroids[idx][1] - rad)
            dist = math.hypot(dx, dy)
            if dist < 6.0:
                continue
            ang = math.atan2(dy, dx)
            dots.append((ang, dist, float(area)))

        if not dots:
            return None

        best_ang: Optional[float] = None
        best_weight = -1.0
        for cand_ang, _d, _w in dots:
            if navigator is not None and navigator.player_xy is not None:
                px, py = navigator.player_xy
                tx = int(round(px + math.cos(cand_ang) * 20.0))
                ty = int(round(py + math.sin(cand_ang) * 20.0))
                if navigator.is_ray_blocked((tx, ty)) or navigator.is_outside_zone((tx, ty)):
                    continue
            sector_w = 0.0
            for ang_i, dist_i, area_i in dots:
                if abs(wrap_angle(cand_ang - ang_i)) <= 0.40:
                    sector_w += area_i / max(8.0, dist_i)
            if sector_w > best_weight:
                best_weight = sector_w
                best_ang = cand_ang

        return best_ang
