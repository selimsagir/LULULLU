"""3D ground-plane distance estimation, live minimap (X,Y) reader, and persistent NavGrid obstacle navigator."""
from __future__ import annotations

import heapq
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .config import AppConfig, MAPS_DIR


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def bresenham_cells(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Integer grid ray traversal from (x0, y0) to (x1, y1) inclusive."""
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0
    while True:
        cells.append((cx, cy))
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return cells


@dataclass
class Stone3DEstimate:
    dist_3d: float
    forward_z: float
    lateral_x: float
    bearing_offset_rad: float


def estimate_stone_3d(det: Any, frame_w: int, frame_h: int) -> Stone3DEstimate:
    """Estimate player-to-stone 3D ground-plane distance and bearing from a 2D bounding box."""
    w = max(1, int(frame_w))
    h = max(1, int(frame_h))
    scale_h = max(0.5, h / 1032.0)

    eff_h = max(float(det.height), float(det.width) * 1.15)
    d_size = (1150.0 * scale_h) / max(10.0, eff_h)

    y_horizon = 0.11 * h
    d_ground = (4370.0 * scale_h) / max(18.0, float(det.y2) - y_horizon)

    d_cam = 0.70 * d_size + 0.30 * d_ground
    fx = 0.675 * w
    alpha = math.atan2(det.center[0] - w * 0.5, fx)

    d_cam_player = 9.0
    lateral_x = d_cam * math.sin(alpha)
    forward_z = d_cam * math.cos(alpha) - d_cam_player
    dist_3d = max(1.0, math.hypot(lateral_x, forward_z))

    # Slight penalty for tiny horizon-tile stones so clear close/mid stones always take priority
    if det.height < 28.0 * scale_h:
        dist_3d += 6.0

    return Stone3DEstimate(
        dist_3d=dist_3d,
        forward_z=forward_z,
        lateral_x=lateral_x,
        bearing_offset_rad=alpha,
    )


_RAW_DIGITS: dict[str, list[str]] = {
    "0": ["###.", "#..#", "#..#", "#..#", "#..#", "#..#", "#..#", "###."],
    "1": ["..#.", "###.", "..#.", "..#.", "..#.", "..#.", "..#.", "####"],
    "2a": ["###.", "...#", "...#", "...#", "..#.", ".#..", "#...", "####"],
    "2b": [".###.", "....#", "....#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3a": ["####", "...#", "...#", ".##.", "...#", "...#", "...#", "###."],
    "3b": [".###.", "....#", "...#.", "..#..", "...##", "....#", "...##", "####."],
    "3c": ["####.", "...#.", "...#.", "..#..", "...#.", "....#", "...#.", "####."],
    "4": ["...##.", "..###.", ".#..#.", "#...#.", "######", "....#.", "....#.", "....#."],
    "5": ["#####", "#....", "#....", "####.", "...##", "....#", "...#.", "####."],
    "6": [".###", "#...", "#...", "####", "#..#", "#..#", "#..#", ".##."],
    "7": ["#####", "...#.", "...#.", "..#..", "..#..", ".#...", ".#...", "#...."],
    "8": [".###.", ".#..#", ".#..#", ".###.", ".#.##", "#...#", "##..#", ".###."],
    "9a": [".##.", "#..#", "#..#", "#..#", "####", "...#", "...#", "###."],
    "9b": [".###.", ".#..#", "##..#", ".#..#", ".####", "....#", "...##", ".###."],
    "9c": [".###.", "#..#.", "#...#", "#...#", ".####", "...#.", "...#.", ".##.."],
}


class MinimapCoordReader:
    """Fast (~1 ms) auto-anchoring bitmap reader for Alfa2 top-right world coordinates (X, Y)."""

    def __init__(self) -> None:
        self._templates: list[tuple[str, np.ndarray]] = []
        for key, rows in _RAW_DIGITS.items():
            arr = np.array([[1.0 if ch == "#" else 0.0 for ch in r] for r in rows], dtype=np.float32)
            norm = cv2.resize(arr, (6, 8), interpolation=cv2.INTER_LINEAR)
            self._templates.append((key[0], norm))

    def _match_digit(self, mask_u8: np.ndarray) -> tuple[str, float]:
        resized = cv2.resize(mask_u8.astype(np.float32), (6, 8), interpolation=cv2.INTER_LINEAR)
        best_d = "?"
        best_err = 999.0
        for digit, tmpl in self._templates:
            err = float(np.mean(np.abs(resized - tmpl)))
            if err < best_err:
                best_err = err
                best_d = digit
        return best_d, best_err

    def read(
        self, frame_bgr: np.ndarray
    ) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
        """Return ((world_x, world_y), (minimap_cx, minimap_cy)) or (None, None) if unreadable."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None, None
        h, w = frame_bgr.shape[:2]
        if w < 400 or h < 300:
            return None, None

        x1 = max(0, w - max(185, int(215 * (w / 1920.0))))
        x2 = max(x1 + 1, w - 6)
        y1 = max(60, int(h * 0.08))
        y2 = min(h, max(275, int(h * 0.30)))
        if (x2 - x1) < 40 or (y2 - y1) < 20:
            return None, None

        roi = frame_bgr[y1:y2, x1:x2]
        b, g, r = cv2.split(roi)
        min_c = np.minimum(np.minimum(r, g), b)
        max_c = np.maximum(np.maximum(r, g), b)
        white = ((min_c >= 200) & ((max_c - min_c) <= 38)).astype(np.uint8)

        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(white)
        if num_l <= 3:
            return None, None

        comps: list[tuple[int, int, int, int, int]] = []
        for idx in range(1, num_l):
            cx, cy, cw, ch, area = stats[idx]
            if area >= 2:
                comps.append((int(cx), int(cy), int(cw), int(ch), idx))

        commas = [c for c in comps if 1 <= c[2] <= 3 and 2 <= c[3] <= 5]
        commas.sort(key=lambda c: c[1], reverse=True)

        min_dh = max(5, int(round(7 * (h / 1032.0))))
        max_dh = max(10, int(round(11 * (h / 1032.0))))
        for cx, cy, _cw, _ch, _idx in commas:
            line_digits = [
                c
                for c in comps
                if min_dh <= c[3] <= max_dh and 3 <= c[2] <= 7 and abs((c[1] + c[3]) - (cy + 2)) <= 2
            ]
            left_d = sorted([c for c in line_digits if (cx - 34) <= c[0] < cx], key=lambda c: c[0])
            right_d = sorted([c for c in line_digits if cx < c[0] <= (cx + 38)], key=lambda c: c[0])
            if not (1 <= len(left_d) <= 4 and 1 <= len(right_d) <= 4):
                continue

            lx_chars: list[str] = []
            rx_chars: list[str] = []
            errs: list[float] = []
            for d in left_d:
                glyph = (labels[d[1] : d[1] + d[3], d[0] : d[0] + d[2]] == d[4]).astype(np.uint8)
                ch_d, err = self._match_digit(glyph)
                lx_chars.append(ch_d)
                errs.append(err)
            for d in right_d:
                glyph = (labels[d[1] : d[1] + d[3], d[0] : d[0] + d[2]] == d[4]).astype(np.uint8)
                ch_d, err = self._match_digit(glyph)
                rx_chars.append(ch_d)
                errs.append(err)

            if not errs or (sum(errs) / len(errs)) > 0.34:
                continue
            sx, sy = "".join(lx_chars), "".join(rx_chars)
            if not (sx.isdigit() and sy.isdigit()):
                continue
            wx, wy = int(sx), int(sy)
            if 0 <= wx <= 1536 and 0 <= wy <= 1536:
                mm_cx = x1 + cx
                mm_cy = max(45, y1 + cy - 110)
                return (wx, wy), (mm_cx, mm_cy)

        return None, None


def _sanitize_map_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw_id or "").strip().lower()).strip("_")
    return cleaned[:48] or "default"


class AtlasMapModel:
    """Walkability mask extracted from Alfa2's in-game 'M' Big Map (Atlas) with bridge A* routing."""

    GRID_STEP = 4

    def __init__(
        self,
        walkable_mask: np.ndarray,
        map_id: str = "default",
        world_w: int = 1024,
        world_h: int = 1024,
    ) -> None:
        self.map_id = _sanitize_map_id(map_id)
        self.world_w = max(64, int(world_w))
        self.world_h = max(64, int(world_h))
        self.walkable_mask = (walkable_mask > 0).astype(np.uint8)
        self.grid_h, self.grid_w = self.walkable_mask.shape[:2]

    def save_mask(self, directory: Path = MAPS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / f"atlas_{self.map_id}_mask.png"
        cv2.imwrite(str(out), self.walkable_mask * 255)
        return out

    @classmethod
    def build_from_atlas_image(
        cls,
        atlas_bgr: np.ndarray,
        map_id: str = "default",
        world_w: int = 1024,
        world_h: int = 1024,
        save: bool = True,
    ) -> "AtlasMapModel":
        b = atlas_bgr[:, :, 0].astype(np.int16)
        g = atlas_bgr[:, :, 1].astype(np.int16)
        r = atlas_bgr[:, :, 2].astype(np.int16)
        max_c = np.maximum(np.maximum(r, g), b)

        # Detect rivers / lakes (blue-dominant) and dark cliffs/voids
        is_water = (b > r + 18) & (b > g + 8) & (b >= 45)
        is_cliff = max_c < 38

        # Rescue brown wooden / dirt bridges and neutral gray stone bridges over rivers
        is_brown_bridge = (r >= 75) & (r >= g - 4) & (g >= b - 4) & ((r - b) >= 18) & (max_c <= 220)
        is_stone_bridge = (np.abs(r - g) <= 18) & (np.abs(g - b) <= 18) & (g >= 95) & (g <= 200)
        is_bridge = is_brown_bridge | is_stone_bridge

        walkable_full = ((~(is_water | is_cliff)) | is_bridge).astype(np.uint8)

        gw = max(16, world_w // cls.GRID_STEP)
        gh = max(16, world_h // cls.GRID_STEP)
        # Area downsample so thin 1-2px bridge lines survive while wide rivers remain blocked
        small = cv2.resize(walkable_full.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        mask = (small >= 0.45).astype(np.uint8)

        # Ensure bridge continuity isn't broken by single-pixel antialiasing
        bridge_small = cv2.resize(is_bridge.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        mask[bridge_small >= 0.25] = 1

        model = cls(mask, map_id=map_id, world_w=world_w, world_h=world_h)
        if save:
            try:
                model.save_mask()
            except Exception:
                pass
        return model

    @classmethod
    def extract_from_before_after(
        cls,
        before_bgr: np.ndarray,
        after_bgr: np.ndarray,
        ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
        map_id: Optional[str] = None,
        world_w: int = 1024,
        world_h: int = 1024,
    ) -> Optional["AtlasMapModel"]:
        if before_bgr is None or after_bgr is None or before_bgr.shape != after_bgr.shape:
            return None
        h, w = after_bgr.shape[:2]
        diff = cv2.absdiff(before_bgr, after_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        changed = (diff_gray > 22).astype(np.uint8)
        kernel = np.ones((7, 7), dtype=np.uint8)
        closed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        best_rect: Optional[tuple[int, int, int, int]] = None
        best_area = 0
        min_area = int(w * h * 0.08)
        for cnt in contours:
            x, y, rw, rh = cv2.boundingRect(cnt)
            area = rw * rh
            if area < min_area or rw < int(w * 0.22) or rh < int(h * 0.22):
                continue
            aspect = rw / float(max(1, rh))
            if not (0.65 <= aspect <= 1.55):
                continue
            if area > best_area:
                best_area = area
                best_rect = (x, y, rw, rh)
        if best_rect is None:
            return None

        x, y, rw, rh = best_rect
        crop = after_bgr[y : y + rh, x : x + rw]
        if crop.size == 0:
            return None

        detected_id = map_id or "default"
        if map_id is None and ocr_fn is not None and rh >= 80:
            try:
                title_crop = crop[: max(24, int(rh * 0.09)), :]
                raw_title = ocr_fn(title_crop)
                if raw_title and raw_title.strip():
                    detected_id = _sanitize_map_id(raw_title)
            except Exception:
                pass

        # Crop inner map slightly inside the decorative title bar/frame border
        pad_t = int(rh * 0.07)
        pad_s = int(rw * 0.03)
        inner = crop[pad_t : max(pad_t + 32, rh - pad_s), pad_s : max(pad_s + 32, rw - pad_s)]
        if inner.size == 0:
            inner = crop
        return cls.build_from_atlas_image(inner, map_id=detected_id, world_w=world_w, world_h=world_h, save=True)

    def _world_to_grid(self, wx: int, wy: int) -> tuple[int, int]:
        gx = max(0, min(self.grid_w - 1, int(wx) // self.GRID_STEP))
        gy = max(0, min(self.grid_h - 1, int(wy) // self.GRID_STEP))
        return gx, gy

    def _grid_to_world(self, gx: int, gy: int) -> tuple[int, int]:
        return gx * self.GRID_STEP + self.GRID_STEP // 2, gy * self.GRID_STEP + self.GRID_STEP // 2

    def is_cell_walkable(self, gx: int, gy: int) -> bool:
        if 0 <= gx < self.grid_w and 0 <= gy < self.grid_h:
            return bool(self.walkable_mask[gy, gx])
        return False

    def is_ray_blocked(self, start_xy: tuple[int, int], end_xy: tuple[int, int]) -> bool:
        sx, sy = self._world_to_grid(*start_xy)
        ex, ey = self._world_to_grid(*end_xy)
        if (sx, sy) == (ex, ey):
            return False
        cells = bresenham_cells(sx, sy, ex, ey)
        if len(cells) <= 2:
            return False
        for gx, gy in cells[1:-1]:
            if not self.is_cell_walkable(gx, gy):
                return True
        return False

    def find_bridge_waypoint(
        self,
        start_xy: tuple[int, int],
        end_xy: tuple[int, int],
        max_path_world: float = 95.0,
    ) -> Optional[tuple[int, int]]:
        """Bounded 8-connected A* returning an intermediate walkable waypoint across a bridge."""
        sg = self._world_to_grid(*start_xy)
        eg = self._world_to_grid(*end_xy)
        if sg == eg:
            return None

        # Snap start/end gently to nearest walkable cell if sitting right on shoreline edge
        def _nearest_walkable(pt: tuple[int, int]) -> Optional[tuple[int, int]]:
            if self.is_cell_walkable(*pt):
                return pt
            for rad in (1, 2):
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        cand = (pt[0] + dx, pt[1] + dy)
                        if self.is_cell_walkable(*cand):
                            return cand
            return None

        s_node = _nearest_walkable(sg)
        e_node = _nearest_walkable(eg)
        if s_node is None or e_node is None:
            return None

        max_cost = max_path_world / float(self.GRID_STEP)
        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        heapq.heappush(open_heap, (math.hypot(e_node[0] - s_node[0], e_node[1] - s_node[1]), 0.0, s_node))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {s_node: 0.0}
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414),
        )
        expansions = 0
        found = False
        while open_heap and expansions < 4500:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur == e_node:
                found = True
                break
            if cur_g > g_score.get(cur, 1e9) + 1e-6:
                continue
            expansions += 1
            for dx, dy, step_c in neighbors:
                nx, ny = cur[0] + dx, cur[1] + dy
                if not self.is_cell_walkable(nx, ny):
                    continue
                ng = cur_g + step_c
                if ng > max_cost:
                    continue
                if ng < g_score.get((nx, ny), 1e9):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = cur
                    f = ng + math.hypot(e_node[0] - nx, e_node[1] - ny)
                    heapq.heappush(open_heap, (f, ng, (nx, ny)))

        if not found:
            return None

        path: list[tuple[int, int]] = [e_node]
        cur = e_node
        while cur in came_from:
            cur = came_from[cur]
            path.append(cur)
        path.reverse()
        if len(path) <= 2:
            return None

        # Pick the first waypoint that bends significantly away from the blocked straight line (bridge entry)
        sx, sy = s_node
        ex, ey = e_node
        line_len = max(1e-6, math.hypot(ex - sx, ey - sy))
        best_idx = min(len(path) - 2, max(1, len(path) // 3))
        max_dev = -1.0
        for idx in range(1, len(path) - 1):
            px, py = path[idx]
            dev = abs((ey - sy) * px - (ex - sx) * py + ex * sy - ey * sx) / line_len
            if dev > max_dev:
                max_dev = dev
                best_idx = idx
        return self._grid_to_world(*path[best_idx])


class MapNavigator:
    """Persistent self-learning obstacle/walkable grid, camera yaw tracker, and world-space blacklist."""

    CELL_SIZE = 3
    MAX_CELLS = 25000

    def __init__(self, config: AppConfig, save_path: Optional[Path] = None) -> None:
        self.config = config
        self._explicit_save_path = save_path is not None
        self.current_map_id: str = "default"
        self.save_path = Path(save_path) if save_path is not None else (MAPS_DIR / "nav_default.json")
        self.coord_reader = MinimapCoordReader()
        self.atlas: Optional[AtlasMapModel] = None

        self.player_xy: Optional[tuple[int, int]] = None
        self.minimap_center: Optional[tuple[int, int]] = None
        self.heading_rad: Optional[float] = None
        self._last_valid_xy_ts: float = 0.0
        self._pending_jump_samples: list[tuple[int, int]] = []

        self._prev_horizon_strip: Optional[np.ndarray] = None
        self._move_anchor: Optional[tuple[int, int, float, float]] = None  # (wx, wy, ts, alpha)
        self._patrol_idx: int = 0
        self._patrol_snapped: bool = False
        self._last_turn_key: Optional[str] = None
        self._e_yaw_sign: float = 1.0
        self._recent_positions: list[tuple[int, int, float]] = []
        self._cruise_heading_rad: Optional[float] = None

        self.walkable: dict[tuple[int, int], int] = {}
        self.blocked: dict[tuple[int, int], int] = {}
        self._world_blacklist: list[tuple[float, float, float, float]] = []  # (wx, wy, radius, expire_ts)
        self._bearing_blacklist: list[tuple[float, float, float]] = []  # (world_bearing, dist_3d, expire_ts)
        self._unreachable_strikes: list[list[float]] = []  # [wx, wy, strike_count, last_ts]
        self._blocked_sectors: list[tuple[float, float, float, float, float]] = []  # (px, py, bearing, dist, expire_ts)
        self._barriers: list[tuple[float, float, float, float, float]] = []  # (px, py, nx, ny, expire_ts)

        self._dirty: bool = False
        self._last_save_ts: float = time.time()
        self._blue_dungeon_cache: tuple[float, Optional[tuple[int, int]], bool] = (0.0, None, False)
        self._load()

    @property
    def walkable_count(self) -> int:
        return len(self.walkable)

    @property
    def blocked_count(self) -> int:
        return len(self.blocked)

    def _to_cell(self, wx: int, wy: int) -> tuple[int, int]:
        return wx // self.CELL_SIZE, wy // self.CELL_SIZE

    def _load(self) -> None:
        if not self.save_path.exists():
            return
        max_cell = 1536 // self.CELL_SIZE
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            for key, val in data.get("walkable", {}).items():
                parts = key.split(",")
                if len(parts) == 2:
                    cx, cy = int(parts[0]), int(parts[1])
                    if 0 <= cx <= max_cell and 0 <= cy <= max_cell:
                        self.walkable[(cx, cy)] = int(val)
            for key, val in data.get("blocked", {}).items():
                parts = key.split(",")
                if len(parts) == 2:
                    cx, cy = int(parts[0]), int(parts[1])
                    if 0 <= cx <= max_cell and 0 <= cy <= max_cell:
                        self.blocked[(cx, cy)] = int(val)
        except Exception:
            pass

    def switch_map_profile(self, map_id: str) -> None:
        safe_id = _sanitize_map_id(map_id)
        if safe_id == self.current_map_id:
            return
        self.save(force=True)
        self.current_map_id = safe_id
        self.walkable.clear()
        self.blocked.clear()
        self.clear_blacklists()
        if not self._explicit_save_path:
            self.save_path = MAPS_DIR / f"nav_{safe_id}.json"
            self._load()

    def learn_atlas_from_pair(
        self,
        before_bgr: np.ndarray,
        after_bgr: np.ndarray,
        ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
    ) -> Optional[AtlasMapModel]:
        model = AtlasMapModel.extract_from_before_after(before_bgr, after_bgr, ocr_fn=ocr_fn)
        if model is not None:
            if model.map_id and model.map_id != self.current_map_id:
                self.switch_map_profile(model.map_id)
            self.atlas = model
        return model

    def get_bridge_detour_waypoint(self, target_xy: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
        if self.atlas is None or self.player_xy is None or target_xy is None:
            return None
        return self.atlas.find_bridge_waypoint(self.player_xy, target_xy, max_path_world=95.0)

    def save(self, force: bool = False) -> None:
        if not force and (not self._dirty or (time.time() - self._last_save_ts) < 12.0):
            return
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            # Prune oldest/lowest-weight entries if exceeding MAX_CELLS
            if len(self.walkable) > self.MAX_CELLS:
                keep = sorted(self.walkable.items(), key=lambda kv: kv[1], reverse=True)[: self.MAX_CELLS]
                self.walkable = dict(keep)
            if len(self.blocked) > self.MAX_CELLS:
                keep = sorted(self.blocked.items(), key=lambda kv: kv[1], reverse=True)[: self.MAX_CELLS]
                self.blocked = dict(keep)
            payload = {
                "walkable": {f"{k[0]},{k[1]}": int(v) for k, v in self.walkable.items()},
                "blocked": {f"{k[0]},{k[1]}": int(v) for k, v in self.blocked.items()},
            }
            self.save_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            self._dirty = False
            self._last_save_ts = time.time()
        except Exception:
            pass

    def clear_memory(self) -> None:
        self.walkable.clear()
        self.blocked.clear()
        self._world_blacklist.clear()
        self._bearing_blacklist.clear()
        self._dirty = True
        self.save(force=True)

    def clear_blacklists(self) -> None:
        self._world_blacklist.clear()
        self._bearing_blacklist.clear()
        self._unreachable_strikes.clear()
        self._blocked_sectors.clear()
        self._barriers.clear()

    def reset_tracking(self) -> None:
        self._prev_horizon_strip = None
        self._move_anchor = None
        self._pending_jump_samples.clear()
        self._patrol_snapped = False
        self._last_turn_key = None
        self._recent_positions.clear()
        self._cruise_heading_rad = None

    def notify_camera_turn(self, key: str) -> None:
        if key in ("q", "e"):
            self._last_turn_key = key

    def reset_patrol(self) -> None:
        self._patrol_snapped = False

    def add_patrol_waypoint_here(self) -> Optional[tuple[int, int]]:
        if self.player_xy is None:
            return None
        wx, wy = int(self.player_xy[0]), int(self.player_xy[1])
        if self.config.patrol_waypoints:
            lx, ly = self.config.patrol_waypoints[-1]
            if math.hypot(wx - lx, wy - ly) < 4.0:
                return (wx, wy)
        self.config.patrol_waypoints.append([wx, wy])
        return (wx, wy)

    def clear_patrol_waypoints(self) -> None:
        self.config.patrol_waypoints.clear()
        self._patrol_idx = 0
        self._patrol_snapped = False

    def current_patrol_target(self) -> Optional[tuple[int, int, int, int]]:
        if not self.config.use_patrol_route or not self.config.patrol_waypoints:
            return None
        wps = self.config.patrol_waypoints
        n = len(wps)
        if self.player_xy is not None:
            px, py = self.player_xy
            if not self._patrol_snapped:
                self._patrol_idx = min(range(n), key=lambda i: math.hypot(wps[i][0] - px, wps[i][1] - py))
                self._patrol_snapped = True
            self._patrol_idx %= n
            tx, ty = int(wps[self._patrol_idx][0]), int(wps[self._patrol_idx][1])
            arrive_r = max(5.0, float(self.config.patrol_arrival_radius))
            if math.hypot(tx - px, ty - py) <= arrive_r and n > 1:
                self._patrol_idx = (self._patrol_idx + 1) % n
                tx, ty = int(wps[self._patrol_idx][0]), int(wps[self._patrol_idx][1])
            return (tx, ty, self._patrol_idx, n)
        self._patrol_idx %= n
        return (int(wps[self._patrol_idx][0]), int(wps[self._patrol_idx][1]), self._patrol_idx, n)

    def compute_heading_turn(
        self, target_angle_rad: float, frame_bgr: Optional[np.ndarray] = None
    ) -> tuple[Optional[str], float]:
        """Compute camera turn key ('q'/'e') and duration to face target_angle_rad while avoiding obstacles."""
        if self.heading_rad is None:
            return None, 0.0
        if self.player_xy is not None:
            px, py = self.player_xy
            probe_xy = (
                int(round(px + math.cos(target_angle_rad) * 16.0)),
                int(round(py + math.sin(target_angle_rad) * 16.0)),
            )
            mm_sc = self._minimap_wedge_openness(frame_bgr, target_angle_rad) if frame_bgr is not None else 0.0
            if self.is_ray_blocked(probe_xy) or mm_sc < -0.25:
                l_ang = wrap_angle(target_angle_rad - 0.85)
                r_ang = wrap_angle(target_angle_rad + 0.85)
                l_sc = self._navgrid_direction_score(l_ang, 16.0) + (
                    2.0 * self._minimap_wedge_openness(frame_bgr, l_ang) if frame_bgr is not None else 0.0
                )
                r_sc = self._navgrid_direction_score(r_ang, 16.0) + (
                    2.0 * self._minimap_wedge_openness(frame_bgr, r_ang) if frame_bgr is not None else 0.0
                )
                target_angle_rad = l_ang if l_sc >= r_sc else r_ang
        err = wrap_angle(target_angle_rad - self.heading_rad)
        if abs(err) <= 0.24:
            return None, 0.0
        turn_key = "e" if (err * self._e_yaw_sign) > 0 else "q"
        turn_dur = min(0.65, max(0.12, abs(err) * 0.28))
        return turn_key, turn_dur

    def compute_patrol_step(
        self, frame_bgr: Optional[np.ndarray] = None
    ) -> tuple[Optional[str], float, float, str]:
        """Return (turn_key, turn_duration, walk_seconds, status_label) toward active patrol waypoint."""
        info = self.current_patrol_target()
        if info is None:
            return None, 0.0, 0.0, ""
        tx, ty, idx, total = info
        label = f"Rota P{idx + 1}/{total} ({tx},{ty})"
        if self.player_xy is None:
            return None, 0.0, 2.0, label
        dx = tx - self.player_xy[0]
        dy = ty - self.player_xy[1]
        dist = math.hypot(dx, dy)
        if self.heading_rad is None:
            return None, 0.0, min(1.6, max(1.0, dist * 0.15)), f"{label} [Yön Kalibrasyonu]"
        desired = math.atan2(dy, dx)
        t_key, t_dur = self.compute_heading_turn(desired, frame_bgr)
        walk_sec = min(4.5, max(1.1, dist * 0.16))
        return t_key, t_dur, walk_sec, label

    def _update_optical_yaw(self, frame_bgr: np.ndarray) -> bool:
        """Update camera heading via horizon phase correlation; returns True if a large rotation occurred."""
        h, w = frame_bgr.shape[:2]
        if w < 400 or h < 300:
            return False
        y1, y2 = int(h * 0.14), int(h * 0.26)
        x1, x2 = int(w * 0.18), int(w * 0.82)
        if (y2 - y1) < 20 or (x2 - x1) < 100:
            return False

        strip = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(strip, (320, 48), interpolation=cv2.INTER_AREA).astype(np.float32)

        rotated_big = False
        if self._prev_horizon_strip is not None and self._prev_horizon_strip.shape == small.shape:
            try:
                (shift_x, shift_y), response = cv2.phaseCorrelate(self._prev_horizon_strip, small)
                if response >= 0.25 and abs(shift_y) < 8.0 and abs(shift_x) >= 0.6:
                    scale_back_x = (x2 - x1) / 320.0
                    fx = 0.675 * w
                    delta_yaw = -(shift_x * scale_back_x) / fx
                    if abs(shift_x) >= 2.5 and self._last_turn_key in ("q", "e") and abs(delta_yaw) >= 0.02:
                        self._e_yaw_sign = (
                            (1.0 if delta_yaw > 0 else -1.0)
                            if self._last_turn_key == "e"
                            else (-1.0 if delta_yaw > 0 else 1.0)
                        )
                        self._last_turn_key = None
                    if self.heading_rad is not None:
                        self.heading_rad = wrap_angle(self.heading_rad + delta_yaw)
                    if abs(shift_x) >= 4.0:
                        rotated_big = True
            except Exception:
                pass

        self._prev_horizon_strip = small
        return rotated_big

    def update_pose(
        self, frame_bgr: np.ndarray, commanded_screen_alpha: float = 0.0
    ) -> Optional[tuple[int, int]]:
        """Update live world (X,Y), walkable NavGrid cell, and calibrated camera heading."""
        if frame_bgr is None or frame_bgr.size == 0:
            return self.player_xy

        rotated_big = self._update_optical_yaw(frame_bgr)
        if rotated_big:
            self._move_anchor = None

        coords, mm_center = self.coord_reader.read(frame_bgr)
        if mm_center is not None:
            self.minimap_center = mm_center

        now = time.time()
        if coords is None:
            return self.player_xy

        wx, wy = coords
        # Outlier / warp filter: large sudden jumps require 3 consistent frames
        if self.player_xy is not None and (now - self._last_valid_xy_ts) < 1.5:
            jump = math.hypot(wx - self.player_xy[0], wy - self.player_xy[1])
            if jump > 90.0:
                self._pending_jump_samples.append((wx, wy))
                if len(self._pending_jump_samples) < 3:
                    return self.player_xy
                recent = self._pending_jump_samples[-3:]
                spread = max(
                    math.hypot(recent[i][0] - recent[j][0], recent[i][1] - recent[j][1])
                    for i in range(3)
                    for j in range(i + 1, 3)
                )
                if spread > 25.0:
                    self._pending_jump_samples = self._pending_jump_samples[-2:]
                    return self.player_xy
                # Confirmed map teleport / warp (keep existing atlas to prevent repeated M flashes on OCR glitches)
                self._pending_jump_samples.clear()
                self._move_anchor = None
                self._recent_positions.clear()
                self._cruise_heading_rad = None
                self.clear_blacklists()
            else:
                self._pending_jump_samples.clear()

        self.player_xy = (wx, wy)
        self._last_valid_xy_ts = now

        # Breadcrumb trail for anti-loop / anti-backtracking roaming
        if not self._recent_positions or math.hypot(wx - self._recent_positions[-1][0], wy - self._recent_positions[-1][1]) >= 4.0:
            self._recent_positions.append((wx, wy, now))
        self._recent_positions = [(rx, ry, rt) for (rx, ry, rt) in self._recent_positions if (now - rt) <= 90.0][-24:]

        # Record traversed walkable cell
        if self.config.use_map_navigation:
            cell = self._to_cell(wx, wy)
            self.walkable[cell] = self.walkable.get(cell, 0) + 1
            if self.blocked.get(cell, 0) <= 1 and cell in self.blocked:
                del self.blocked[cell]
            self._dirty = True
            self.save(force=False)

        # Ground-truth camera heading calibration from actual world movement
        if self._move_anchor is None:
            self._move_anchor = (wx, wy, now, commanded_screen_alpha)
        else:
            ax, ay, _ats, a_alpha = self._move_anchor
            if abs(commanded_screen_alpha - a_alpha) > 0.12:
                self._move_anchor = (wx, wy, now, commanded_screen_alpha)
            else:
                dist = math.hypot(wx - ax, wy - ay)
                if dist >= 3.0:
                    move_angle = math.atan2(wy - ay, wx - ax)
                    cal_heading = wrap_angle(move_angle - commanded_screen_alpha)
                    if self.heading_rad is None:
                        self.heading_rad = cal_heading
                    else:
                        sx = 0.75 * math.cos(cal_heading) + 0.25 * math.cos(self.heading_rad)
                        sy = 0.75 * math.sin(cal_heading) + 0.25 * math.sin(self.heading_rad)
                        self.heading_rad = math.atan2(sy, sx)
                    self._move_anchor = (wx, wy, now, commanded_screen_alpha)

        return self.player_xy

    def project_stone_world(
        self, det: Any, frame_w: int, frame_h: int
    ) -> tuple[Stone3DEstimate, Optional[tuple[int, int]]]:
        """Compute 3D estimate and projected world (X, Y) coordinates for a detected stone."""
        est = estimate_stone_3d(det, frame_w, frame_h)
        if self.player_xy is None or self.heading_rad is None:
            return est, None
        px, py = self.player_xy
        rel_bearing = math.atan2(est.lateral_x, max(1.0, est.forward_z))
        stone_angle = wrap_angle(self.heading_rad + rel_bearing)
        sx = int(round(px + est.dist_3d * math.cos(stone_angle)))
        sy = int(round(py + est.dist_3d * math.sin(stone_angle)))
        return est, (sx, sy)

    def _prune_blacklists(self) -> None:
        now = time.time()
        self._world_blacklist = [b for b in self._world_blacklist if b[3] > now]
        self._bearing_blacklist = [b for b in self._bearing_blacklist if b[2] > now]
        self._blocked_sectors = [b for b in self._blocked_sectors if b[4] > now]
        self._barriers = [b for b in self._barriers if b[4] > now]

    def add_world_blacklist(
        self,
        world_xy: Optional[tuple[int, int]],
        det_est: Optional[Stone3DEstimate] = None,
        duration_sec: float = 75.0,
        radius_world: float = 13.0,
        unreachable: bool = False,
    ) -> None:
        # A stone we failed to reach is still standing there when the blacklist expires, so every repeat
        # failure at the same spot triples the ban (95s -> ~5min -> 15min cap) instead of looping forever.
        if unreachable and world_xy is not None:
            now_s = time.time()
            self._unreachable_strikes = [s for s in self._unreachable_strikes if (now_s - s[3]) <= 1800.0]
            strike = None
            for s in self._unreachable_strikes:
                if math.hypot(world_xy[0] - s[0], world_xy[1] - s[1]) <= 18.0:
                    strike = s
                    break
            if strike is None:
                self._unreachable_strikes.append([float(world_xy[0]), float(world_xy[1]), 1.0, now_s])
            else:
                strike[2] += 1.0
                strike[3] = now_s
                duration_sec = min(900.0, duration_sec * (3.0 ** (strike[2] - 1.0)))
        exp = time.time() + max(1.0, duration_sec)
        # The distance estimate of a far stone is rough, so its projected world point shifts every time it is
        # re-detected and can fall outside the radius above. The DIRECTION is reliable though: remember
        # "from here, that way is blocked" so the same stone across the river is not picked again.
        if unreachable and world_xy is not None and self.player_xy is not None:
            dxs = world_xy[0] - self.player_xy[0]
            dys = world_xy[1] - self.player_xy[1]
            dist_s = math.hypot(dxs, dys)
            if dist_s >= 8.0:
                self._blocked_sectors.append(
                    (float(self.player_xy[0]), float(self.player_xy[1]), math.atan2(dys, dxs), dist_s, exp)
                )
        if world_xy is not None:
            self._world_blacklist.append((float(world_xy[0]), float(world_xy[1]), float(radius_world), exp))
        if self.heading_rad is not None and det_est is not None:
            rel_bearing = math.atan2(det_est.lateral_x, max(1.0, det_est.forward_z))
            wb = wrap_angle(self.heading_rad + rel_bearing)
            self._bearing_blacklist.append((wb, float(det_est.dist_3d), exp))

    # A river / cliff is a LINE, not a point: once we are stopped by it, every stone on the far side is equally
    # unreachable. A barrier is the point where we got stuck plus the direction that is blocked; everything beyond
    # that line (within BARRIER_HALF_WIDTH to either side) is skipped until it expires.
    BARRIER_MARGIN = 6.0
    BARRIER_HALF_WIDTH = 80.0
    BARRIER_DEPTH = 220.0

    def add_barrier(
        self,
        frame_bgr: Optional[np.ndarray],
        target_world_xy: Optional[tuple[int, int]],
        duration_sec: float = 300.0,
    ) -> Optional[float]:
        """Remember the obstacle line we were just stopped by. Returns the blocked world direction (rad) or None."""
        if self.player_xy is None:
            return None
        px, py = float(self.player_xy[0]), float(self.player_xy[1])
        tgt_ang: Optional[float] = None
        if target_world_xy is not None:
            dx, dy = target_world_xy[0] - px, target_world_xy[1] - py
            if math.hypot(dx, dy) >= 4.0:
                tgt_ang = math.atan2(dy, dx)
        # Prefer the real orientation of the water on the minimap (opposite of the safest inland heading);
        # fall back to the direction of the stone we could not reach.
        ang: Optional[float] = None
        try:
            if frame_bgr is not None and (self.is_minimap_water_near(frame_bgr) or self.is_minimap_water_ahead(frame_bgr)):
                inland = self.find_safest_inland_heading(frame_bgr)
                if inland is not None:
                    ang = wrap_angle(inland + math.pi)
        except Exception:
            ang = None
        if ang is None or (tgt_ang is not None and abs(wrap_angle(ang - tgt_ang)) > 1.2):
            ang = tgt_ang
        if ang is None:
            return None
        self._prune_blacklists()
        # One barrier per spot/direction: refresh instead of stacking duplicates
        self._barriers = [
            b for b in self._barriers
            if not (math.hypot(b[0] - px, b[1] - py) <= 10.0 and abs(wrap_angle(math.atan2(b[3], b[2]) - ang)) <= 0.5)
        ]
        self._barriers.append((px, py, math.cos(ang), math.sin(ang), time.time() + max(10.0, duration_sec)))
        # Roam away from the obstacle instead of along it
        self._cruise_heading_rad = wrap_angle(ang + math.pi)
        return ang

    def is_beyond_barrier(self, world_xy: Optional[tuple[float, float]]) -> bool:
        """True if world_xy lies on the far side of a remembered obstacle line (and we are still on the near side)."""
        if world_xy is None or not self._barriers:
            return False
        wx, wy = float(world_xy[0]), float(world_xy[1])
        for bx, by, nx, ny, _ in self._barriers:
            if self.player_xy is not None:
                p_along = (self.player_xy[0] - bx) * nx + (self.player_xy[1] - by) * ny
                if p_along > self.BARRIER_MARGIN:
                    continue  # we crossed it ourselves (bridge / ford) -> no longer a barrier for us
            along = (wx - bx) * nx + (wy - by) * ny
            lateral = abs(-(wx - bx) * ny + (wy - by) * nx)
            if self.BARRIER_MARGIN < along <= self.BARRIER_DEPTH and lateral <= self.BARRIER_HALF_WIDTH:
                return True
        return False

    def is_stone_blacklisted(
        self,
        world_xy: Optional[tuple[int, int]],
        det_est: Optional[Stone3DEstimate] = None,
    ) -> bool:
        self._prune_blacklists()
        if world_xy is not None:
            wx, wy = float(world_xy[0]), float(world_xy[1])
            if self.is_beyond_barrier((wx, wy)):
                return True
            for bx, by, rad, _ in self._world_blacklist:
                if math.hypot(wx - bx, wy - by) <= rad:
                    return True
            if self.player_xy is not None:
                px_s, py_s = float(self.player_xy[0]), float(self.player_xy[1])
                dist_now = math.hypot(wx - px_s, wy - py_s)
                ang_now = math.atan2(wy - py_s, wx - px_s)
                for sx, sy, s_ang, s_dist, _ in self._blocked_sectors:
                    if (
                        math.hypot(px_s - sx, py_s - sy) <= 14.0
                        and dist_now >= 0.6 * s_dist
                        and abs(wrap_angle(ang_now - s_ang)) <= 0.30
                    ):
                        return True
        elif self.heading_rad is not None and det_est is not None:
            rel_bearing = math.atan2(det_est.lateral_x, max(1.0, det_est.forward_z))
            wb = wrap_angle(self.heading_rad + rel_bearing)
            for b_ang, b_dist, _ in self._bearing_blacklist:
                ang_diff = abs(wrap_angle(wb - b_ang))
                if ang_diff < 0.22 and abs(det_est.dist_3d - b_dist) < max(8.0, 0.30 * b_dist):
                    return True
        return False

    def record_collision(
        self, target_world_xy: Optional[tuple[int, int]], screen_alpha: float = 0.0
    ) -> None:
        """Mark mountain/wall cells ahead of the player in NavGrid so future rays avoid them."""
        if not self.config.use_map_navigation or self.player_xy is None:
            return
        px, py = self.player_xy
        dir_angle: Optional[float] = None
        if target_world_xy is not None:
            dx = target_world_xy[0] - px
            dy = target_world_xy[1] - py
            if math.hypot(dx, dy) >= 2.0:
                dir_angle = math.atan2(dy, dx)
        if dir_angle is None and self.heading_rad is not None:
            dir_angle = wrap_angle(self.heading_rad + screen_alpha)
        if dir_angle is None:
            return

        cos_a, sin_a = math.cos(dir_angle), math.sin(dir_angle)
        perp_x, perp_y = -sin_a, cos_a

        marked_cells: set[tuple[int, int]] = set()
        for dist_ahead in (3.5, 6.0):
            bx = px + cos_a * dist_ahead
            by = py + sin_a * dist_ahead
            for lateral in (-float(self.CELL_SIZE), 0.0, float(self.CELL_SIZE)):
                cx = int(round(bx + perp_x * lateral))
                cy = int(round(by + perp_y * lateral))
                marked_cells.add(self._to_cell(cx, cy))

        player_cell = self._to_cell(px, py)
        for cell in marked_cells:
            if cell == player_cell:
                continue
            if self.walkable.get(cell, 0) >= 3:
                continue
            self.blocked[cell] = min(20, self.blocked.get(cell, 0) + 2)
        self._dirty = True
        self.save(force=False)

    def is_ray_blocked(self, target_world_xy: Optional[tuple[int, int]]) -> bool:
        """Return True if straight-line path from player to target crosses confirmed blocked cells or atlas water."""
        if not self.config.use_map_navigation or self.player_xy is None or target_world_xy is None:
            return False
        if self.atlas is not None and self.atlas.is_ray_blocked(self.player_xy, target_world_xy):
            return True
        start_c = self._to_cell(*self.player_xy)
        end_c = self._to_cell(*target_world_xy)
        if start_c == end_c:
            return False
        cells = bresenham_cells(start_c[0], start_c[1], end_c[0], end_c[1])
        if len(cells) <= 2:
            return False
        for cell in cells[1:-1]:
            if self.blocked.get(cell, 0) >= 2 and self.walkable.get(cell, 0) < 3:
                return True
        return False

    @staticmethod
    def _is_minimap_water_pixel(b_v: int, g_v: int, r_v: int) -> bool:
        return (b_v > r_v + 14) and (b_v >= g_v + 4) and (b_v >= 45)

    @staticmethod
    def _is_minimap_road_pixel(b_v: int, g_v: int, r_v: int) -> bool:
        if r_v > 140 and g_v < 58 and b_v < 58:
            return False
        return (r_v >= 82) and (g_v >= 65) and (r_v >= g_v - 8) and ((r_v - b_v) >= 16)

    def find_best_roam_heading(self, frame_bgr: np.ndarray) -> Optional[float]:
        """Choose a forward-biased, road-preferring, non-backtracking roam heading from minimap + NavGrid + Atlas."""
        if frame_bgr is None or self.minimap_center is None:
            return None
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return None

        ref_ang = self._cruise_heading_rad if self._cruise_heading_rad is not None else self.heading_rad
        now = time.time()
        zone_active = (
            self.config.use_zone_lock
            and self.config.zone_radius > 0
            and (self.config.zone_center_x != 0 or self.config.zone_center_y != 0)
            and self.player_xy is not None
        )
        zone_to_center: Optional[float] = None
        if zone_active and self.player_xy is not None:
            dx_z = self.config.zone_center_x - self.player_xy[0]
            dy_z = self.config.zone_center_y - self.player_xy[1]
            if math.hypot(dx_z, dy_z) > float(self.config.zone_radius) * 0.80:
                zone_to_center = math.atan2(dy_z, dx_z)

        raw_scores: list[float] = []
        angles: list[float] = []
        for k in range(16):
            ang = wrap_angle(k * (2.0 * math.pi / 16.0))
            angles.append(ang)
            score = 0.0
            for da in (-0.18, 0.0, 0.18):
                ca, sa = math.cos(ang + da), math.sin(ang + da)
                for r in range(10, 45, 3):
                    px = int(round(mcx + ca * r))
                    py = int(round(mcy + sa * r))
                    if not (0 <= px < w and 0 <= py < h):
                        break
                    b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
                    is_red = r_v > 140 and g_v < 58 and b_v < 58
                    if is_red:
                        score += 1.4
                    elif self._is_minimap_road_pixel(b_v, g_v, r_v):
                        score += 2.8
                    elif self._is_minimap_water_pixel(b_v, g_v, r_v):
                        score -= 5.0
                        if r <= 24:
                            score -= 6.0
                    else:
                        v = max(r_v, g_v, b_v)
                        if v < 38:
                            score -= 3.0
                        elif v >= 48:
                            score += 1.2

            # Forward momentum / anti-backtracking bonus
            if ref_ang is not None:
                diff = abs(wrap_angle(ang - ref_ang))
                if diff <= 1.25:
                    score += 18.0 * math.cos(diff)
                elif diff > 2.2:
                    score -= 22.0

            # Recent breadcrumb trail penalty (avoid revisiting exact same spot within 75s)
            if self.player_xy is not None:
                px_w, py_w = self.player_xy
                probe_18 = (px_w + math.cos(ang) * 18.0, py_w + math.sin(ang) * 18.0)
                if any(
                    3.0 <= (now - rt) <= 75.0 and math.hypot(probe_18[0] - rx, probe_18[1] - ry) <= 14.0
                    for (rx, ry, rt) in self._recent_positions
                ):
                    score -= 15.0

            # NavGrid & Atlas penalties
            score += self._navgrid_direction_score(ang, 22.0)
            # Never roam toward / across a remembered river line
            if self.player_xy is not None and self._barriers:
                bpx, bpy = self.player_xy
                if self.is_beyond_barrier((bpx + math.cos(ang) * 24.0, bpy + math.sin(ang) * 24.0)):
                    score -= 30.0
            if self.atlas is not None and self.player_xy is not None:
                px_w, py_w = self.player_xy
                probe_24 = (
                    int(round(px_w + math.cos(ang) * 24.0)),
                    int(round(py_w + math.sin(ang) * 24.0)),
                )
                score += -25.0 if self.atlas.is_ray_blocked(self.player_xy, probe_24) else 2.0

            if zone_to_center is not None:
                score += 30.0 * math.cos(wrap_angle(ang - zone_to_center))

            raw_scores.append(score)

        best_ang: Optional[float] = None
        best_score = -1e9
        for k in range(16):
            smooth_sc = 0.55 * raw_scores[k] + 0.225 * (raw_scores[(k - 1) % 16] + raw_scores[(k + 1) % 16])
            if smooth_sc > best_score:
                best_score = smooth_sc
                best_ang = angles[k]

        if best_ang is not None:
            self._cruise_heading_rad = best_ang
        return best_ang

    def is_blue_dungeon_minimap(self, frame_bgr: Optional[np.ndarray]) -> bool:
        """Return True if >=65% of the non-dark minimap disk is blue-tinted (e.g. Sürgün Mağarası ice cave)."""
        if frame_bgr is None or self.minimap_center is None:
            return False
        now = time.time()
        c_ts, c_mc, c_val = self._blue_dungeon_cache
        if c_mc == self.minimap_center and (now - c_ts) < 2.0:
            return c_val
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return False
        non_dark = 0
        blue_px = 0
        for k in range(16):
            ang = k * (2.0 * math.pi / 16.0)
            ca, sa = math.cos(ang), math.sin(ang)
            for r in range(8, 43, 4):
                px = int(round(mcx + ca * r))
                py = int(round(mcy + sa * r))
                if not (0 <= px < w and 0 <= py < h):
                    break
                b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
                if r_v > 140 and g_v < 58 and b_v < 58:
                    continue
                if max(r_v, g_v, b_v) >= 38:
                    non_dark += 1
                    if self._is_minimap_water_pixel(b_v, g_v, r_v):
                        blue_px += 1
        is_dungeon = (non_dark >= 36) and ((blue_px / float(non_dark)) >= 0.65)
        self._blue_dungeon_cache = (now, self.minimap_center, is_dungeon)
        return is_dungeon

    def is_minimap_ray_water_or_cliff(
        self, frame_bgr: np.ndarray, angle_rad: float, dist_world: float
    ) -> bool:
        """Return True if >= 3 consecutive minimap samples along angle_rad hit water (clamped inside rim)."""
        if frame_bgr is None or self.minimap_center is None:
            return False
        if self.is_blue_dungeon_minimap(frame_bgr):
            return False
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return False
        max_r = min(38, max(12, int(round(dist_world * 1.0))))
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        streak = 0
        for r in range(8, max_r + 1, 2):
            px = int(round(mcx + ca * r))
            py = int(round(mcy + sa * r))
            if not (0 <= px < w and 0 <= py < h):
                break
            b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
            if r_v > 140 and g_v < 58 and b_v < 58:
                streak = 0
                continue
            if self._is_minimap_water_pixel(b_v, g_v, r_v):
                streak += 1
                if streak >= 3:
                    return True
            else:
                streak = 0
        return False

    def is_minimap_water_ahead(self, frame_bgr: np.ndarray) -> bool:
        """Return True if >= 2 consecutive minimap samples ahead along heading_rad hit water (out to ~16m)."""
        if frame_bgr is None or self.minimap_center is None or self.heading_rad is None:
            return False
        if self.is_blue_dungeon_minimap(frame_bgr):
            return False
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return False
        ca, sa = math.cos(self.heading_rad), math.sin(self.heading_rad)
        streak = 0
        for r in range(6, 21, 2):
            px = int(round(mcx + ca * r))
            py = int(round(mcy + sa * r))
            if not (0 <= px < w and 0 <= py < h):
                break
            b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
            if r_v > 140 and g_v < 58 and b_v < 58:
                streak = 0
                continue
            if self._is_minimap_water_pixel(b_v, g_v, r_v):
                streak += 1
                if streak >= 2:
                    return True
            else:
                streak = 0
        return False

    def is_minimap_water_near(self, frame_bgr: np.ndarray, radius_px: int = 24) -> bool:
        """Return True if any of 16 directions around minimap center has >= 2 consecutive water pixels nearby."""
        if frame_bgr is None or self.minimap_center is None:
            return False
        if self.is_blue_dungeon_minimap(frame_bgr):
            return False
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return False
        max_r = max(12, min(44, int(radius_px)))
        for k in range(16):
            ang = k * (2.0 * math.pi / 16.0)
            ca, sa = math.cos(ang), math.sin(ang)
            streak = 0
            for r in range(6, max_r + 1, 3):
                px = int(round(mcx + ca * r))
                py = int(round(mcy + sa * r))
                if not (0 <= px < w and 0 <= py < h):
                    break
                b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
                if r_v > 140 and g_v < 58 and b_v < 58:
                    streak = 0
                    continue
                if self._is_minimap_water_pixel(b_v, g_v, r_v):
                    streak += 1
                    if streak >= 2:
                        return True
                else:
                    streak = 0
        return False

    def find_safest_inland_heading(self, frame_bgr: np.ndarray) -> Optional[float]:
        """360-degree minimap + NavGrid + Atlas scan returning the safest open inland world heading (rad)."""
        if frame_bgr is None or self.minimap_center is None:
            return None
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return None

        raw_scores: list[float] = []
        angles: list[float] = []
        for k in range(16):
            ang = wrap_angle(k * (2.0 * math.pi / 16.0))
            angles.append(ang)
            score = 0.0
            for da in (-0.18, 0.0, 0.18):
                ca, sa = math.cos(ang + da), math.sin(ang + da)
                for r in range(8, 45, 3):
                    px = int(round(mcx + ca * r))
                    py = int(round(mcy + sa * r))
                    if not (0 <= px < w and 0 <= py < h):
                        break
                    b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
                    is_red = r_v > 140 and g_v < 58 and b_v < 58
                    if is_red:
                        score += 1.5
                        continue
                    if self._is_minimap_water_pixel(b_v, g_v, r_v):
                        score -= 4.0
                        if r <= 24:
                            score -= 6.0
                    else:
                        v = max(r_v, g_v, b_v)
                        if v < 38:
                            score -= 2.5
                        elif v >= 48:
                            score += 1.5
            score += self._navgrid_direction_score(ang, 22.0)
            if self.atlas is not None and self.player_xy is not None:
                px_w, py_w = self.player_xy
                probe = (
                    int(round(px_w + math.cos(ang) * 24.0)),
                    int(round(py_w + math.sin(ang) * 24.0)),
                )
                score += -4.0 if self.atlas.is_ray_blocked(self.player_xy, probe) else 1.2
            raw_scores.append(score)

        # Circular smoothing picks the CENTER of the widest open inland arc (perpendicular away from water)
        best_ang: Optional[float] = None
        best_score = -1e9
        for k in range(16):
            smooth_sc = (
                0.40 * raw_scores[k]
                + 0.20 * (raw_scores[(k - 1) % 16] + raw_scores[(k + 1) % 16])
                + 0.08 * (raw_scores[(k - 2) % 16] + raw_scores[(k + 2) % 16])
                + 0.02 * (raw_scores[(k - 3) % 16] + raw_scores[(k + 3) % 16])
            )
            if smooth_sc > best_score:
                best_score = smooth_sc
                best_ang = angles[k]
        return best_ang

    def is_outside_zone(self, world_xy: Optional[tuple[int, int]]) -> bool:
        """Return True if Zone Lock is enabled and world_xy lies outside the user's farming radius."""
        if not self.config.use_zone_lock or self.config.zone_radius <= 0:
            return False
        if self.config.zone_center_x == 0 and self.config.zone_center_y == 0:
            return False
        if world_xy is None:
            return False
        dist = math.hypot(
            world_xy[0] - self.config.zone_center_x,
            world_xy[1] - self.config.zone_center_y,
        )
        return dist > float(self.config.zone_radius)

    def _minimap_wedge_openness(self, frame_bgr: np.ndarray, angle_rad: float) -> float:
        """Sample circular minimap along angle_rad to score open walkable terrain vs dark cliffs/water."""
        if frame_bgr is None or self.minimap_center is None:
            return 0.0
        h, w = frame_bgr.shape[:2]
        mcx, mcy = self.minimap_center
        if not (55 <= mcx < w - 10 and 55 <= mcy < h - 10):
            return 0.0

        open_px = 0
        cliff_or_water_px = 0
        red_dot_px = 0
        total = 0
        for da in (-0.28, -0.14, 0.0, 0.14, 0.28):
            a = angle_rad + da
            ca, sa = math.cos(a), math.sin(a)
            for r in range(10, 44, 3):
                px = int(round(mcx + ca * r))
                py = int(round(mcy + sa * r))
                if 0 <= px < w and 0 <= py < h:
                    b_v, g_v, r_v = int(frame_bgr[py, px, 0]), int(frame_bgr[py, px, 1]), int(frame_bgr[py, px, 2])
                    total += 1
                    if r_v > 140 and g_v < 58 and b_v < 58:
                        red_dot_px += 1
                        open_px += 1
                    else:
                        v = max(r_v, g_v, b_v)
                        is_water = self._is_minimap_water_pixel(b_v, g_v, r_v)
                        if v < 40 or is_water:
                            cliff_or_water_px += 1
                        elif v >= 48:
                            open_px += 1
        if total == 0:
            return 0.0
        return (open_px / total) + 0.35 * (red_dot_px / total) - 1.5 * (cliff_or_water_px / total)

    def _navgrid_direction_score(self, angle_rad: float, max_dist: float = 18.0) -> float:
        if self.player_xy is None:
            return 0.0
        px, py = self.player_xy
        tx = int(round(px + math.cos(angle_rad) * max_dist))
        ty = int(round(py + math.sin(angle_rad) * max_dist))
        cells = bresenham_cells(px // self.CELL_SIZE, py // self.CELL_SIZE, tx // self.CELL_SIZE, ty // self.CELL_SIZE)
        score = 0.0
        for c in cells[1:]:
            b_sc = self.blocked.get(c, 0)
            w_sc = self.walkable.get(c, 0)
            if b_sc >= 2 and w_sc < 3:
                score -= 3.0
            elif w_sc > 0:
                score += 0.45
        return score

    def choose_detour_side(self, frame_bgr: np.ndarray, screen_alpha: float = 0.0) -> str:
        """Choose 'a' (left) or 'd' (right) lateral detour based on NavGrid + minimap + 3D openness."""
        left_score = 0.0
        right_score = 0.0

        if self.heading_rad is not None:
            base_ang = wrap_angle(self.heading_rad + screen_alpha)
            left_ang = wrap_angle(base_ang - math.pi * 0.5)
            right_ang = wrap_angle(base_ang + math.pi * 0.5)
            left_score += self._navgrid_direction_score(left_ang, max_dist=16.0)
            right_score += self._navgrid_direction_score(right_ang, max_dist=16.0)
            left_score += 2.0 * self._minimap_wedge_openness(frame_bgr, left_ang)
            right_score += 2.0 * self._minimap_wedge_openness(frame_bgr, right_ang)

        # Also check 3D screen left vs right lower terrain brightness (steep shadow slopes are darker)
        if frame_bgr is not None and frame_bgr.size > 0:
            h, w = frame_bgr.shape[:2]
            y1, y2 = int(h * 0.40), int(h * 0.72)
            left_roi = frame_bgr[y1:y2, int(w * 0.06) : int(w * 0.34)]
            right_roi = frame_bgr[y1:y2, int(w * 0.66) : int(w * 0.94)]
            if left_roi.size > 0 and right_roi.size > 0:
                left_score += float(np.mean(left_roi)) / 120.0
                right_score += float(np.mean(right_roi)) / 120.0

        return "a" if left_score >= right_score else "d"

    def should_turn_before_roam(self, frame_bgr: np.ndarray) -> Optional[str]:
        """Return 'q' (left) or 'e' (right) if heading leads into zone edge, mountain wall, or dark cliff."""
        if not self.config.use_map_navigation or self.heading_rad is None:
            return None

        # 1. Zone Lock return steering
        if (
            self.config.use_zone_lock
            and self.config.zone_radius > 0
            and (self.config.zone_center_x != 0 or self.config.zone_center_y != 0)
            and self.player_xy is not None
        ):
            px, py = self.player_xy
            dx = self.config.zone_center_x - px
            dy = self.config.zone_center_y - py
            dist = math.hypot(dx, dy)
            if dist > float(self.config.zone_radius) * 0.88:
                to_center = math.atan2(dy, dx)
                diff = wrap_angle(to_center - self.heading_rad)
                if abs(diff) > 0.45:
                    return "e" if diff > 0 else "q"

        # 2. Check forward NavGrid ray (18 units ahead) & minimap openness
        fwd_blocked = False
        if self.player_xy is not None:
            px, py = self.player_xy
            fx = int(round(px + math.cos(self.heading_rad) * 18.0))
            fy = int(round(py + math.sin(self.heading_rad) * 18.0))
            if self.is_ray_blocked((fx, fy)):
                fwd_blocked = True

        fwd_mm = self._minimap_wedge_openness(frame_bgr, self.heading_rad)
        if not fwd_blocked and fwd_mm > -0.15:
            return None

        left_ang = wrap_angle(self.heading_rad - 1.0)
        right_ang = wrap_angle(self.heading_rad + 1.0)
        left_sc = self._navgrid_direction_score(left_ang, 18.0) + 2.0 * self._minimap_wedge_openness(frame_bgr, left_ang)
        right_sc = self._navgrid_direction_score(right_ang, 18.0) + 2.0 * self._minimap_wedge_openness(frame_bgr, right_ang)
        return "q" if left_sc >= right_sc else "e"
