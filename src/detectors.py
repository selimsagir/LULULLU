"""YOLOv8 ONNX (CUDA GPU / CPU) & optional PyTorch detectors plus Target HP Bar detector."""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Register PyTorch's bundled CUDA 12 + cuDNN 9 DLL directory BEFORE importing onnxruntime
try:
    import torch  # type: ignore

    _torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if _torch_lib.is_dir():
        os.add_dll_directory(str(_torch_lib))
        os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass

import onnxruntime as ort

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

from .config import AppConfig, MODELS_DIR, TEMPLATES_DIR
from .navigator import MapNavigator, estimate_stone_3d, wrap_angle


def is_in_top_right_hud(x: int, y: int, w: int, h: int) -> bool:
    """Return True if frame-space point (x, y) hits Alfa2's clickable top-right icon bar, Discord/Instagram, or minimap."""
    sx = max(0.55, w / 1920.0)
    sy = max(0.55, h / 1032.0)
    # Top icon bar (Çark..EVENT)
    if x >= w - max(650, int(835 * sx)) and y <= max(112, int(120 * sy)):
        return True
    # Right social column (Discord, Instagram) + Minimap + Coords (stays ~315x268 px on 1280x976 too)
    if x >= w - max(315, int(325 * sx)) and y <= max(268, int(272 * sy)):
        return True
    return False


def detect_right_inventory_left_x(frame_bgr: Optional[np.ndarray]) -> Optional[int]:
    """Auto-detect Alfa2's open right-edge Envanter panel left X coordinate (returns None if closed)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if w < 640 or h < 400:
        return None
    sx_hud = max(0.55, w / 1920.0)
    sy_hud = max(0.55, h / 1032.0)
    y1 = int(285 * sy_hud)
    y2 = min(h - int(115 * sy_hud), int(760 * sy_hud))
    strip_w_min = max(140, int(175 * sx_hud))
    strip_w_max = min(w // 3, int(235 * sx_hud))
    if (y2 - y1) < 160 or strip_w_max <= strip_w_min:
        return None
    roi = frame_bgr[y1:y2, w - strip_w_max : w - 12]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    col_dark = np.mean(gray < 60, axis=0)
    col_mean = np.mean(gray, axis=0)
    right_check = col_dark[-int(strip_w_min * 0.72) :]
    if right_check.size < 40 or float(np.mean(right_check > 0.58)) < 0.75:
        return None
    rw = gray.shape[1]
    left_rel = rw - 1
    bright_run = 0
    for cx in range(rw - 1, -1, -1):
        if float(col_dark[cx]) >= 0.42 or float(col_mean[cx]) < 78.0:
            left_rel = cx
            bright_run = 0
        else:
            bright_run += 1
            if bright_run >= 6:
                break
    panel_w = (rw - left_rel) + 12
    if panel_w < int(145 * sx_hud):
        return None
    abs_left = max(0, (w - strip_w_max) + left_rel)
    ex1 = max(0, abs_left - 8)
    ex2 = min(w, abs_left + 10)
    if (ex2 - ex1) < 6:
        return None
    edge_roi = cv2.cvtColor(frame_bgr[y1:y2, ex1:ex2], cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(edge_roi, cv2.CV_16S, 1, 0, ksize=3))
    if float(np.max(np.mean(gx > 45, axis=0))) < 0.45:
        return None
    return abs_left


def is_in_blocked_hud(
    x: int,
    y: int,
    w: int,
    h: int,
    inv_left: Optional[int] = None,
) -> bool:
    """Central pixel-fixed Alfa2 HUD shield covering ALL non-clickable borders, bars, icons, chat, and Envanter."""
    if is_in_top_right_hud(x, y, w, h):
        return True
    # Title bar across full width
    if y <= 28:
        return True
    # Top-left buff icons
    if x <= 415 and y <= 74:
        return True
    # Top-center Target HP Panel (pixel-fixed height across 1280x976 and 1920x1032)
    if (w // 2 - 225) <= x <= (w // 2 + 215) and y <= 78:
        return True
    # Left quest / horse icons (Görevler, Binicilik)
    if x <= 105 and 240 <= y <= 465:
        return True
    # Open right-edge Envanter + left tab strip
    if inv_left is not None and x >= max(0, inv_left - 24) and y >= 225:
        return True
    # Bottom-left Statü Geliştir + HP/SP orb
    if x <= 145 and y >= h - 130:
        return True
    # Bottom quickslot bar
    if y >= h - 56:
        return True
    # Bottom-center chat area (so clicks never hit whisper/item links)
    if (w // 2 - 365) <= x <= (w // 2 + 365) and y >= h - 138:
        return True
    return False


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    model_name: str

    @property
    def center(self) -> tuple[int, int]:
        return int((self.x1 + self.x2) // 2), int((self.y1 + self.y2) // 2)

    @property
    def click_point(self) -> tuple[int, int]:
        """Target 62% down the box to hit the solid 3D Metin base rather than top glow aura."""
        return int((self.x1 + self.x2) // 2), int(round(self.y1 + (self.y2 - self.y1) * 0.62))

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


class OnnxYoloDetector:
    """Ultralytics YOLOv8 ONNX detector matching wakopik & exported .onnx specs (class_index=0)."""

    def __init__(self, model_path: Path, class_index: int = 0) -> None:
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.class_index = class_index

        avail = ort.get_available_providers()
        use_cuda = "CUDAExecutionProvider" in avail
        preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not preferred:
            preferred = ["CPUExecutionProvider"]

        cpu_threads = min(6, max(2, (os.cpu_count() or 4) // 2))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2 if use_cuda else cpu_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=preferred)
        except Exception:
            if preferred != ["CPUExecutionProvider"]:
                cpu_opts = ort.SessionOptions()
                cpu_opts.intra_op_num_threads = cpu_threads
                cpu_opts.inter_op_num_threads = 1
                cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    str(self.model_path), sess_options=cpu_opts, providers=["CPUExecutionProvider"]
                )
            else:
                raise

        self.active_providers = self.session.get_providers()
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name

        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.input_size = int(shape[2])
        else:
            self.input_size = 800

        # Preallocated letterbox & preprocessing buffers (eliminates per-frame allocations)
        s = self.input_size
        self._canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        self._rgb_buf = np.empty((s, s, 3), dtype=np.uint8)
        self._f32_buf = np.empty((s, s, 3), dtype=np.float32)
        self._chw_buf = np.empty((1, 3, s, s), dtype=np.float32)
        self._inv255 = np.float32(1.0 / 255.0)
        self._last_pad: tuple[int, int, int, int] = (-1, -1, -1, -1)

        # Reusable CUDA GPU preprocessing + ONNX Runtime IOBinding state (auto-fallback to CPU if unavailable)
        self._gpu_io_ready: bool = False
        self._gpu_io_failed: bool = False
        self._io_binding = None
        self._gpu_inp = None
        self._gpu_out = None
        self._gpu_out_shape: Optional[tuple[int, ...]] = None
        self._gpu_cls_idx: int = 0
        self._gpu_init_tried: bool = False

    @property
    def using_cuda(self) -> bool:
        return "CUDAExecutionProvider" in self.active_providers

    def _ensure_gpu_io(self) -> bool:
        if self._gpu_init_tried:
            return self._gpu_io_ready
        self._gpu_init_tried = True
        if not self.using_cuda:
            return False
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                return False
            out_shape = self.session.get_outputs()[0].shape
            # Determine exact output tensor shape dynamically (e.g. (1, 5, 13125) for 800px)
            if len(out_shape) == 3 and all(isinstance(d, int) and d > 0 for d in out_shape):
                os_tup = (int(out_shape[0]), int(out_shape[1]), int(out_shape[2]))
            else:
                dummy = self.session.run([self.output_name], {self.input_name: self._chw_buf})
                os_tup = tuple(int(x) for x in dummy[0].shape)
            s = self.input_size
            self._gpu_inp = torch.empty((1, 3, s, s), dtype=torch.float32, device="cuda")
            self._gpu_out = torch.empty(os_tup, dtype=torch.float32, device="cuda")
            self._gpu_out_shape = os_tup
            self._gpu_cls_idx = max(0, min(self.class_index, os_tup[1] - 5))
            self._io_binding = self.session.io_binding()
            self._gpu_io_ready = True
            return True
        except Exception:
            self._gpu_io_ready = False
            self._gpu_io_failed = True
            return False

    def _postprocess_candidates(
        self,
        cx: np.ndarray,
        cy: np.ndarray,
        bw: np.ndarray,
        bh: np.ndarray,
        sel_scores: np.ndarray,
        src_w: int,
        src_h: int,
        scale: float,
        pad_x: int,
        pad_y: int,
        conf_thresh: float,
        nms_thresh: float,
    ) -> list[Detection]:
        if sel_scores.size == 0:
            return []
        x0 = (cx - bw * 0.5 - pad_x) / scale
        y0 = (cy - bh * 0.5 - pad_y) / scale
        w0 = bw / scale
        h0 = bh / scale
        boxes_xywh = [
            [int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))]
            for x, y, w, h in zip(x0, y0, w0, h0)
        ]
        keep = cv2.dnn.NMSBoxes(boxes_xywh, sel_scores.astype(float).tolist(), conf_thresh, nms_thresh)
        if keep is None or len(keep) == 0:
            return []
        dets: list[Detection] = []
        for k in np.asarray(keep).flatten().tolist():
            bx, by, w, h = boxes_xywh[k]
            x1 = max(0, min(src_w - 1, bx))
            y1 = max(0, min(src_h - 1, by))
            x2 = max(x1 + 1, min(src_w, bx + w))
            y2 = max(y1 + 1, min(src_h, by + h))
            dets.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(sel_scores[k]),
                    model_name=self.model_name,
                )
            )
        return dets

    def _detect_gpu_io(
        self, frame_img: np.ndarray, conf_thresh: float, nms_thresh: float
    ) -> list[Detection]:
        """Run GPU letterbox/BGR->RGB/normalize + ORT CUDA IOBinding + GPU confidence filter (~6.5 ms)."""
        import torch  # type: ignore

        src_h, src_w = frame_img.shape[:2]
        size = self.input_size
        scale = min(size / src_w, size / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2

        arr = np.ascontiguousarray(frame_img) if not frame_img.flags["C_CONTIGUOUS"] else frame_img
        t_img = torch.from_numpy(arr).to("cuda", non_blocking=True)
        # Works seamlessly for both 3-ch BGR and 4-ch BGRA (slices [2,1,0] directly on GPU -> 0 CPU copy!)
        t_f = t_img[:, :, [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
        rs = torch.nn.functional.interpolate(t_f, size=(new_h, new_w), mode="bilinear", align_corners=False)
        self._gpu_inp.fill_(114.0 / 255.0)
        self._gpu_inp[:, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = rs

        self._io_binding.bind_input(
            self.input_name, "cuda", 0, np.float32, tuple(self._gpu_inp.shape), self._gpu_inp.data_ptr()
        )
        self._io_binding.bind_output(
            self.output_name, "cuda", 0, np.float32, self._gpu_out_shape, self._gpu_out.data_ptr()
        )
        torch.cuda.synchronize()
        self.session.run_with_iobinding(self._io_binding)

        scores_t = self._gpu_out[0, 4 + self._gpu_cls_idx, :]
        keep_t = scores_t >= float(conf_thresh)
        if not bool(keep_t.any()):
            return []
        cand = self._gpu_out[0, : 5 + self._gpu_cls_idx, keep_t].cpu().numpy()
        return self._postprocess_candidates(
            cand[0], cand[1], cand[2], cand[3], cand[4 + self._gpu_cls_idx],
            src_w, src_h, scale, pad_x, pad_y, conf_thresh, nms_thresh,
        )

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.38, nms_thresh: float = 0.45) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if self._ensure_gpu_io() and not self._gpu_io_failed:
            try:
                return self._detect_gpu_io(frame_bgr, conf_thresh, nms_thresh)
            except Exception:
                self._gpu_io_failed = True

        src_h, src_w = frame_bgr.shape[:2]
        size = self.input_size
        scale = min(size / src_w, size / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized = cv2.resize(frame_bgr[:, :, :3], (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2

        pad_key = (pad_x, pad_y, new_w, new_h)
        if pad_key != self._last_pad:
            self._canvas.fill(114)
            self._last_pad = pad_key
        self._canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        cv2.cvtColor(self._canvas, cv2.COLOR_BGR2RGB, dst=self._rgb_buf)
        np.multiply(self._rgb_buf, self._inv255, out=self._f32_buf, casting="unsafe")
        np.copyto(self._chw_buf[0], np.transpose(self._f32_buf, (2, 0, 1)))

        outputs = self.session.run([self.output_name], {self.input_name: self._chw_buf})
        if not outputs:
            return []

        out = outputs[0]
        if out.ndim != 3 or out.shape[0] != 1:
            return []

        dims, num_preds = out.shape[1], out.shape[2]
        num_classes = dims - 4
        if num_classes < 1 or num_preds < 1:
            return []

        cls_idx = max(0, min(self.class_index, num_classes - 1))
        scores = out[0, 4 + cls_idx, :]
        mask = scores >= conf_thresh
        if not np.any(mask):
            return []

        idxs = np.nonzero(mask)[0]
        return self._postprocess_candidates(
            out[0, 0, idxs], out[0, 1, idxs], out[0, 2, idxs], out[0, 3, idxs], scores[idxs],
            src_w, src_h, scale, pad_x, pad_y, conf_thresh, nms_thresh,
        )


class PtYoloDetector:
    """Optional Ultralytics PyTorch .pt detector (used if .pt model has no .onnx export)."""

    def __init__(self, model_path: Path) -> None:
        import torch
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(self.model_path))

    def detect(self, frame_bgr: np.ndarray, conf_thresh: float = 0.38, nms_thresh: float = 0.45) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        results = self.model.predict(
            frame_bgr,
            conf=conf_thresh,
            iou=nms_thresh,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        dets: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu().numpy())
                dets.append(
                    Detection(
                        x1=int(round(xyxy[0])),
                        y1=int(round(xyxy[1])),
                        x2=int(round(xyxy[2])),
                        y2=int(round(xyxy[3])),
                        score=score,
                        model_name=self.model_name,
                    )
                )
        return dets


class MultiModelDetector:
    """Loads selected ONNX/PT models, runs cross-model NMS, applies HUD filters & anti-stuck blacklist."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._detectors: dict[str, OnnxYoloDetector | PtYoloDetector] = {}
        self._blacklist: list[tuple[int, int, float]] = []  # (cx, cy, expire_ts)
        self._last_horizon_zoom_ts: float = 0.0
        self._pending_tracks: list[list[float | int]] = []  # [cx, cy, width, last_ts, hits]
        self.sync_models(config.active_models)

    def reset_temporal_tracker(self) -> None:
        """Clear 2-frame temporal confirmation tracks (call right after rotating camera)."""
        self._pending_tracks.clear()

    def filter_temporal_confirmed(
        self,
        detections: list[Detection],
        high_conf: float = 0.48,
        min_hits: int = 2,
        max_age_sec: float = 0.55,
    ) -> list[Detection]:
        """Confirm detections seen in >= min_hits recent frames (or immediately if score >= high_conf)."""
        now = time.time()
        self._pending_tracks = [t for t in self._pending_tracks if (now - float(t[3])) <= max_age_sec]
        if not detections:
            return []

        confirmed: list[Detection] = []
        used_idx: set[int] = set()
        for d in detections:
            cx, cy = float(d.center[0]), float(d.center[1])
            dw = float(max(12, d.width))
            best_i = -1
            best_dist = 1e9
            for i, tr in enumerate(self._pending_tracks):
                if i in used_idx:
                    continue
                tol = max(40.0, 0.75 * max(dw, float(tr[2])))
                dist = math.hypot(cx - float(tr[0]), cy - float(tr[1]))
                if dist <= tol and dist < best_dist:
                    best_dist = dist
                    best_i = i

            if best_i >= 0:
                tr = self._pending_tracks[best_i]
                hits = int(tr[4]) + 1
                # 3D: smooth box coordinates over 2 frames to halve click jitter
                if hits >= 2 and len(tr) >= 9:
                    sx1 = int(round(0.55 * d.x1 + 0.45 * float(tr[5])))
                    sy1 = int(round(0.55 * d.y1 + 0.45 * float(tr[6])))
                    sx2 = int(round(0.55 * d.x2 + 0.45 * float(tr[7])))
                    sy2 = int(round(0.55 * d.y2 + 0.45 * float(tr[8])))
                    d_out = Detection(x1=sx1, y1=sy1, x2=max(sx1 + 1, sx2), y2=max(sy1 + 1, sy2), score=d.score, model_name=d.model_name)
                else:
                    d_out = d
                tr[0] = cx
                tr[1] = cy
                tr[2] = dw
                tr[3] = now
                tr[4] = hits
                if len(tr) >= 9:
                    tr[5], tr[6], tr[7], tr[8] = float(d.x1), float(d.y1), float(d.x2), float(d.y2)
                used_idx.add(best_i)
            else:
                self._pending_tracks.append([cx, cy, dw, now, 1, float(d.x1), float(d.y1), float(d.x2), float(d.y2)])
                used_idx.add(len(self._pending_tracks) - 1)
                hits = 1
                d_out = d

            if d.score >= high_conf or hits >= min_hits:
                confirmed.append(d_out)
        return confirmed

    def sync_models(self, model_names: list[str]) -> list[str]:
        loaded: list[str] = []
        keep_set = set(model_names)
        for existing in list(self._detectors.keys()):
            if existing not in keep_set:
                del self._detectors[existing]
        for name in model_names:
            path = MODELS_DIR / name
            if not path.exists():
                continue
            if name not in self._detectors:
                if path.suffix.lower() == ".onnx":
                    self._detectors[name] = OnnxYoloDetector(path, class_index=0)
                elif path.suffix.lower() == ".pt":
                    self._detectors[name] = PtYoloDetector(path)
            if name in self._detectors:
                loaded.append(name)
        return loaded

    @property
    def loaded_model_names(self) -> list[str]:
        return list(self._detectors.keys())

    @property
    def using_cuda(self) -> bool:
        return any(getattr(d, "using_cuda", False) for d in self._detectors.values())

    def add_blacklist_spot(self, cx: int, cy: int, duration_sec: float = 18.0) -> None:
        self._blacklist.append((int(cx), int(cy), time.time() + duration_sec))

    def clear_blacklist(self) -> None:
        self._blacklist.clear()

    def _prune_blacklist(self) -> None:
        now = time.time()
        self._blacklist = [(x, y, exp) for (x, y, exp) in self._blacklist if exp > now]

    def is_blacklisted(self, cx: int, cy: int, radius_px: int = 85) -> bool:
        self._prune_blacklist()
        for bx, by, _ in self._blacklist:
            if math.hypot(cx - bx, cy - by) <= radius_px:
                return True
        return False

    @staticmethod
    def _is_plausible_stone_box(d: Detection, w: int, h: int) -> bool:
        """Perspective-aware size and aspect-ratio filter to reject tiny noise & non-stone boxes."""
        if d.width <= 0 or d.height <= 0:
            return False
        sh = max(0.55, h / 1032.0)
        ar = d.height / float(max(1, d.width))
        if ar < 0.52 or ar > 2.55:
            return False
        if d.width > int(w * 0.34) or d.height > int(h * 0.45):
            return False
        if d.y2 >= int(h * 0.52):
            return d.width >= int(22 * sh) and d.height >= int(24 * sh) and d.area >= int(600 * sh * sh)
        if d.y2 >= int(h * 0.34):
            return d.width >= int(15 * sh) and d.height >= int(17 * sh) and d.area >= int(300 * sh * sh)
        return (
            d.width >= max(9, int(10 * sh))
            and d.height >= max(11, int(12 * sh))
            and d.area >= max(120, int(130 * sh * sh))
        )

    def _apply_spatial_filters(
        self,
        merged: list[Detection],
        w: int,
        h: int,
        include_center: bool,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> list[Detection]:
        cx_screen, cy_screen = w * 0.5, h * 0.5
        top_ex = self.config.top_exclude_px
        bot_ex = h - self.config.bottom_exclude_px
        deadzone = max(38.0, float(self.config.center_deadzone_px))
        sx = max(0.55, w / 1920.0)
        sy = max(0.55, h / 1032.0)
        # Mounted player/horse body ellipse at screen center (always excluded unless include_center=True)
        horse_cy = h * 0.535
        horse_rx = 52.0 * sx
        horse_ry = 76.0 * sy

        filtered: list[Detection] = []
        inv_left = detect_right_inventory_left_x(frame_bgr) if frame_bgr is not None and frame_bgr.size > 0 else None
        for d in merged:
            if not self._is_plausible_stone_box(d, w, h):
                continue
            dx, dy = d.center
            if dy < top_ex or dy > bot_ex:
                continue
            px, py = d.click_point
            # Exclude ALL Alfa2 non-clickable HUD zones (title, buffs, target panel, icons, Discord/Instagram, minimap, chat, open Envanter)
            if is_in_blocked_hud(dx, dy, w, h, inv_left=inv_left) or is_in_blocked_hud(px, py, w, h, inv_left=inv_left):
                continue
            if not include_center:
                if math.hypot(dx - cx_screen, dy - cy_screen) < deadzone:
                    continue
                if ((dx - cx_screen) / horse_rx) ** 2 + ((dy - horse_cy) / horse_ry) ** 2 <= 1.0:
                    continue
                if abs(px - cx_screen) <= 36.0 * sx and abs(py - (h * 0.54)) <= 54.0 * sy:
                    continue
            filtered.append(d)
        return filtered

    def detect_horizon_tiles(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        nms_thresh: Optional[float] = None,
        apply_filters: bool = True,
        include_center: bool = False,
    ) -> list[Detection]:
        """High-zoom 3-tile horizon scan for distant Metin stones that shrink below YOLO resolution on 1080p."""
        if not self._detectors or frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        if w < 1100 or h < 650:
            return []

        conf = self.config.confidence_threshold if conf_thresh is None else conf_thresh
        nms = self.config.nms_threshold if nms_thresh is None else nms_thresh
        tile_conf = max(0.22, conf - 0.06)

        ty1 = max(0, self.config.top_exclude_px - 10)
        ty2 = min(h - self.config.bottom_exclude_px, int(h * 0.58))
        if ty2 - ty1 < 120:
            return []

        tile_spans = [
            (0, int(w * 0.40)),
            (int(w * 0.30), int(w * 0.70)),
            (int(w * 0.60), w),
        ]
        max_tile_box_h = int(h * 0.25)

        raw_dets: list[Detection] = []
        for tx1, tx2 in tile_spans:
            crop = frame_bgr[ty1:ty2, tx1:tx2]
            if crop.size == 0:
                continue
            for det_obj in self._detectors.values():
                for d in det_obj.detect(crop, conf_thresh=tile_conf, nms_thresh=nms):
                    if d.height > max_tile_box_h:
                        continue
                    raw_dets.append(
                        Detection(
                            x1=tx1 + d.x1,
                            y1=ty1 + d.y1,
                            x2=tx1 + d.x2,
                            y2=ty1 + d.y2,
                            score=d.score,
                            model_name=d.model_name,
                        )
                    )

        if not raw_dets:
            return []

        boxes_xywh = [[d.x1, d.y1, max(1, d.width), max(1, d.height)] for d in raw_dets]
        scores = [d.score for d in raw_dets]
        keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, tile_conf, nms)
        if keep is None or len(keep) == 0:
            return []

        merged = [raw_dets[i] for i in np.asarray(keep).flatten().tolist()]
        if not apply_filters:
            return merged
        return self._apply_spatial_filters(merged, w, h, include_center=include_center, frame_bgr=frame_bgr)

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        nms_thresh: Optional[float] = None,
        apply_filters: bool = True,
        include_center: bool = False,
        allow_horizon_zoom: Optional[bool] = None,
        force_horizon_zoom: bool = False,
    ) -> list[Detection]:
        if not self._detectors or frame_bgr is None or frame_bgr.size == 0:
            return []

        conf = self.config.confidence_threshold if conf_thresh is None else conf_thresh
        nms = self.config.nms_threshold if nms_thresh is None else nms_thresh
        h, w = frame_bgr.shape[:2]

        all_dets: list[Detection] = []
        for det_obj in self._detectors.values():
            all_dets.extend(det_obj.detect(frame_bgr, conf_thresh=conf, nms_thresh=nms))

        filtered: list[Detection] = []
        if all_dets:
            boxes_xywh = [[d.x1, d.y1, max(1, d.width), max(1, d.height)] for d in all_dets]
            scores = [d.score for d in all_dets]
            keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf, nms)
            if keep is not None and len(keep) > 0:
                merged = [all_dets[i] for i in np.asarray(keep).flatten().tolist()]
                filtered = (
                    self._apply_spatial_filters(merged, w, h, include_center=include_center, frame_bgr=frame_bgr)
                    if apply_filters
                    else merged
                )

        # If no usable (non-blacklisted) stone was found full-frame, run high-zoom 3-tile horizon scan (throttled to 1.1s unless forced)
        use_zoom = (self.config.use_horizon_zoom and apply_filters) if allow_horizon_zoom is None else allow_horizon_zoom
        if use_zoom:
            usable = [d for d in filtered if not self.is_blacklisted(*d.center)]
            now = time.time()
            if not usable and (force_horizon_zoom or (now - self._last_horizon_zoom_ts) >= 1.1):
                self._last_horizon_zoom_ts = now
                tile_dets = self.detect_horizon_tiles(
                    frame_bgr,
                    conf_thresh=conf,
                    nms_thresh=nms,
                    apply_filters=apply_filters,
                    include_center=include_center,
                )
                if tile_dets:
                    return tile_dets
        return filtered

    def select_nearest(
        self,
        detections: list[Detection],
        frame_w: int,
        frame_h: int,
        navigator: Optional[MapNavigator] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> Optional[Detection]:
        if not detections:
            return None
        scale_h = max(0.5, float(frame_h) / 1032.0)
        ranked: list[tuple[int, float, Detection]] = []
        for d in detections:
            if self.is_blacklisted(*d.center):
                continue
            nav_blocked = False
            if navigator is not None:
                est, world_xy = navigator.project_stone_world(d, frame_w, frame_h)
                if navigator.is_stone_blacklisted(world_xy, est):
                    continue
                if navigator.is_outside_zone(world_xy):
                    continue
                if (
                    navigator.atlas is not None
                    and navigator.player_xy is not None
                    and world_xy is not None
                    and navigator.atlas.is_ray_blocked(navigator.player_xy, world_xy)
                ):
                    continue
                if navigator.is_ray_blocked(world_xy):
                    nav_blocked = True
                if frame_bgr is not None and navigator.heading_rad is not None:
                    rel_bearing = math.atan2(est.lateral_x, max(1.0, est.forward_z))
                    stone_angle = wrap_angle(navigator.heading_rad + rel_bearing)
                    if navigator.is_minimap_ray_water_or_cliff(frame_bgr, stone_angle, est.dist_3d):
                        continue
            else:
                est = estimate_stone_3d(d, frame_w, frame_h)

            if nav_blocked:
                tier = 3
            elif est.dist_3d <= 16.5 or d.height >= 58.0 * scale_h:
                tier = 0
            elif est.dist_3d <= 32.0:
                tier = 1
            else:
                tier = 2
            rank_score = est.dist_3d - d.score * 0.6
            ranked.append((tier, rank_score, d))
        if not ranked:
            return None
        ranked.sort(key=lambda item: (item[0], item[1]))
        return ranked[0][2]


_PCT_DIGIT_GLYPHS: dict[str, list[str]] = {
    "0": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "1": ["..#.", ".##.", "..#.", "..#.", "..#.", "..#.", "..#.", "####"],
    "2": [".###.", "....#", "....#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "....#", "####."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#.", "...#."],
    "5": ["####.", "#....", "#....", "####.", "....#", "....#", "....#", "###.."],
    "6": [".###.", "#....", "#....", "####.", "#..#.", "#..#.", "#..#.", ".##.."],
    "7": ["#####", "....#", "...#.", "...#.", "..#..", "..#..", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".###.", "....#", "....#", "...#.", ".##.."],
}


class TargetHpPctReader:
    """Fast (<0.25 ms) native Alfa2 bitmap reader for the exact '%XX.X' field left of the HP bar."""

    def __init__(self) -> None:
        self._templates: list[tuple[str, np.ndarray]] = []
        for digit, rows in _PCT_DIGIT_GLYPHS.items():
            arr = np.array([[1.0 if ch == "#" else 0.0 for ch in r] for r in rows], dtype=np.float32)
            self._templates.append((digit, cv2.resize(arr, (6, 8), interpolation=cv2.INTER_LINEAR)))

    def _match(self, mask_u8: np.ndarray) -> tuple[str, float]:
        rz = cv2.resize(mask_u8.astype(np.float32), (6, 8), interpolation=cv2.INTER_LINEAR)
        best_d, best_err = "?", 999.0
        for digit, tmpl in self._templates:
            err = float(np.mean(np.abs(rz - tmpl)))
            if err < best_err:
                best_err = err
                best_d = digit
        # Crisp tie-breaker between Alfa2's '6' (open top-right) and '8' (closed top-right)
        if best_d in ("6", "8") and mask_u8.shape[0] >= 6 and mask_u8.shape[1] >= 4:
            ur_sum = int(np.sum(mask_u8[1:3, -1] > 0))
            best_d = "8" if ur_sum >= 1 else "6"
        return best_d, best_err

    def read(self, frame_bgr: np.ndarray, bx: int, by: int) -> Optional[float]:
        """Read '%XX.X' from [bx-64 .. bx-3, by-5 .. by+14]; returns float 0..100 or None."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        x1 = max(0, bx - 64)
        x2 = max(x1 + 1, bx - 3)
        y1 = max(0, by - 5)
        y2 = min(h, by + 14)
        if (x2 - x1) < 35 or (y2 - y1) < 12:
            return None
        roi = frame_bgr[y1:y2, x1:x2]
        b, g, r = cv2.split(roi)
        min_c = np.minimum(np.minimum(r, g), b)
        max_c = np.maximum(np.maximum(r, g), b)
        white = ((min_c >= 195) & ((max_c - min_c) <= 38)).astype(np.uint8)

        # Find the decimal dot column (always ~bx-14 -> near right end of ROI, 1-2 px tall at bottom baseline)
        rw = white.shape[1]
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(white)
        dot_x: Optional[int] = None
        dot_bot: int = 0
        for idx in range(1, num_l):
            cx, cy, cw, ch, area = stats[idx]
            if 1 <= cw <= 2 and 1 <= ch <= 3 and (rw - 18) <= cx <= (rw - 6) and cy >= 6:
                if dot_x is None or cx > dot_x:
                    dot_x = int(cx)
                    dot_bot = int(cy + ch)
        if dot_x is None:
            return None

        # Gather digit components aligned horizontally with decimal dot (6..10 px tall)
        right_digs: list[tuple[int, int, int, int, int]] = []
        left_digs: list[tuple[int, int, int, int, int]] = []
        for idx in range(1, num_l):
            cx, cy, cw, ch, area = stats[idx]
            if not (6 <= ch <= 10 and 2 <= cw <= 8 and area >= 6):
                continue
            if abs((cy + ch) - dot_bot) > 2:
                continue
            if cx > dot_x and cx <= dot_x + 12:
                right_digs.append((int(cx), int(cy), int(cw), int(ch), idx))
            elif (dot_x - 36) <= cx < dot_x:
                left_digs.append((int(cx), int(cy), int(cw), int(ch), idx))
        if not right_digs or not left_digs:
            return None

        right_digs.sort(key=lambda t: t[0])
        left_digs.sort(key=lambda t: t[0])
        # Keep at most 3 integer digits (drop leading '%' parts separated by a small gap)
        left_kept = left_digs[-3:]
        if len(left_kept) == 3:
            # Verify first char is '1' (for 100.0); otherwise it's the right leg of '%'
            g0 = (labels[left_kept[0][1] : left_kept[0][1] + left_kept[0][3], left_kept[0][0] : left_kept[0][0] + left_kept[0][2]] == left_kept[0][4]).astype(np.uint8)
            d0, e0 = self._match(g0)
            if d0 != "1" or e0 > 0.36:
                left_kept = left_kept[1:]

        int_str = ""
        errs: list[float] = []
        for cx, cy, cw, ch, idx in left_kept:
            glyph = (labels[cy : cy + ch, cx : cx + cw] == idx).astype(np.uint8)
            d_ch, err = self._match(glyph)
            int_str += d_ch
            errs.append(err)

        dcx, dcy, dcw, dch, didx = right_digs[0]
        d_glyph = (labels[dcy : dcy + dch, dcx : dcx + dcw] == didx).astype(np.uint8)
        frac_ch, f_err = self._match(d_glyph)
        errs.append(f_err)

        if not errs or (sum(errs) / len(errs)) > 0.38 or max(errs) > 0.50:
            return None
        try:
            val = float(f"{int_str}.{frac_ch}")
            return val if 0.0 <= val <= 100.0 else None
        except ValueError:
            return None


@dataclass
class TargetStatus:
    locked: bool = False
    panel_alive: bool = False
    hp_ratio: float = 0.0
    damage_progressed: bool = False
    last_damage_age_sec: float = 0.0
    abs_hp_ratio: float = 1.0
    hp_pct_ocr: Optional[float] = None
    target_shifted: bool = False
    zero_hp_age_sec: float = 0.0


class TargetPanelTracker:
    """Stateful top-center target panel anchored to Alfa2's constant [i][X] buttons (100% -> 0% shatter)."""

    def __init__(
        self,
        template_path: Path = TEMPLATES_DIR / "hp_bar.png",
        ix_template_path: Path = TEMPLATES_DIR / "panel_ix.png",
    ) -> None:
        self._tmpl_gray: Optional[np.ndarray] = None
        if template_path.exists():
            img = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                self._tmpl_gray = img
        self._ix_tmpl_gray: Optional[np.ndarray] = None
        if ix_template_path.exists():
            img_ix = cv2.imread(str(ix_template_path), cv2.IMREAD_GRAYSCALE)
            if img_ix is not None and img_ix.size > 0:
                self._ix_tmpl_gray = img_ix
        self._pct_reader = TargetHpPctReader()
        self.reset()

    def reset(self) -> None:
        self._locked: bool = False
        self._bar_rect: Optional[tuple[int, int, int, int]] = None  # (x, y, w, h) in full frame
        self._ix_pos: Optional[tuple[int, int]] = None  # (ix_x, ix_y)
        self._initial_red_cols: int = 1
        self._full_bar_cols: int = 1
        self._locked_via_template: bool = False
        self._locked_via_ix: bool = False
        self._min_red_cols: int = 1
        self._prev_red_cols: int = 1
        self._initial_hp_pct: Optional[float] = None
        self._min_hp_pct: Optional[float] = None
        self._last_damage_ts: float = time.time()
        self._zero_red_since_ts: float = 0.0
        self._ever_damaged: bool = False
        self._frame_patch: Optional[np.ndarray] = None
        self._frame_patch_rect: Optional[tuple[int, int, int, int]] = None  # (x, y, w, h)
        self._static_patches: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []

    @staticmethod
    def _red_mask(bgr: np.ndarray, sat_min: int = 85, val_min: int = 70) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, sat_min, val_min]), np.array([14, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, sat_min, val_min]), np.array([180, 255, 255]))
        return cv2.bitwise_or(m1, m2)

    def _match_ix_anchor(
        self, frame_bgr: np.ndarray, search_rect: Optional[tuple[int, int, int, int]] = None
    ) -> tuple[float, int, int]:
        """Match constant [i][X] panel buttons; returns (score, ix_x, ix_y) in full-frame coords."""
        if self._ix_tmpl_gray is None or frame_bgr is None or frame_bgr.size == 0:
            return 0.0, 0, 0
        h, w = frame_bgr.shape[:2]
        th, tw = self._ix_tmpl_gray.shape[:2]
        if search_rect is None:
            sx1, sx2 = int(w * 0.35), int(w * 0.72)
            sy1, sy2 = 28, min(h, 92)
        else:
            sx1, sy1, sx2, sy2 = search_rect
            sx1, sy1 = max(0, sx1), max(0, sy1)
            sx2, sy2 = min(w, sx2), min(h, sy2)
        if (sx2 - sx1) < tw or (sy2 - sy1) < th:
            return 0.0, 0, 0
        band_g = cv2.cvtColor(frame_bgr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(band_g, self._ix_tmpl_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        return float(max_val), sx1 + int(max_loc[0]), sy1 + int(max_loc[1])

    def _try_lock(self, frame_bgr: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        h, w = frame_bgr.shape[:2]
        # Primary 2B: Pixel-exact [i][X] panel anchor (works identically at 100%, 25%, 1% HP!)
        ix_score, ix_x, ix_y = self._match_ix_anchor(frame_bgr)
        if ix_score >= 0.60:
            bx = max(0, ix_x - 5 - 129)
            by = max(0, ix_y + 5)
            self._locked_via_ix = True
            self._locked_via_template = True
            self._ix_pos = (ix_x, ix_y)
            return bx, by, 129, 10

        self._locked_via_ix = False
        band_y1 = max(4, min(28, h // 30))
        band_y2 = min(160, max(70, h // 4))
        band_x1 = int(w * 0.28)
        band_x2 = int(w * 0.66)
        if band_x2 - band_x1 < 60 or band_y2 - band_y1 < 20:
            return None
        band = frame_bgr[band_y1:band_y2, band_x1:band_x2]
        if band.size == 0:
            return None

        # Candidate A: Template match against reference hp_bar.png (scaled for 720p-1440p)
        if self._tmpl_gray is not None:
            band_gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
            th, tw = self._tmpl_gray.shape[:2]
            for scale in (1.0, 0.85, 1.15, 0.72, 1.30):
                sw = max(12, int(round(tw * scale)))
                sh = max(4, int(round(th * scale)))
                if sw >= band_gray.shape[1] or sh >= band_gray.shape[0]:
                    continue
                tmpl = cv2.resize(
                    self._tmpl_gray,
                    (sw, sh),
                    interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
                )
                res = cv2.matchTemplate(band_gray, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if max_val >= 0.75:
                    self._locked_via_template = True
                    return band_x1 + max_loc[0], band_y1 + max_loc[1], sw, sh

        # Candidate B: Axis-aligned horizontal red HP bar inside a dark UI panel box
        mask = self._red_mask(band, sat_min=85, val_min=70)
        kernel = np.ones((1, 5), dtype=np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hsv_band = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        v_band = hsv_band[:, :, 2]

        best_rect: Optional[tuple[int, int, int, int]] = None
        best_width = 0
        for cnt in contours:
            cx, cy, cw, ch = cv2.boundingRect(cnt)
            if cw < 24 or not (3 <= ch <= 26):
                continue
            if (cw / max(1, ch)) < 2.4:
                continue
            solidity = cv2.contourArea(cnt) / float(max(1, cw * ch))
            if solidity < 0.52:
                continue
            # Check dark UI frame border around the bar (separates 2D HUD from 3D world roofs)
            ey1 = max(0, cy - 8)
            ey2 = min(band.shape[0], cy + ch + 8)
            ex1 = max(0, cx - 6)
            ex2 = min(band.shape[1], cx + cw + 6)
            border_v = v_band[ey1:ey2, ex1:ex2]
            if border_v.size > 0:
                dark_frac = float(np.mean(border_v < 95))
                if dark_frac < 0.20:
                    y_abs = band_y1 + cy
                    if not (
                        cw >= 32
                        and 6 <= ch <= 16
                        and solidity >= 0.78
                        and int(h * 0.03) <= y_abs <= int(h * 0.11)
                    ):
                        continue
            if cw > best_width:
                best_width = cw
                best_rect = (band_x1 + cx, band_y1 + cy, cw, ch)
        if best_rect is not None:
            self._locked_via_template = False
        return best_rect

    @staticmethod
    def _measure_full_bar_cols(
        frame_bgr: np.ndarray,
        rect: tuple[int, int, int, int],
        red_cols: int,
        via_template: bool,
    ) -> int:
        """Estimate true full HP bar width (resolution-independent) to detect already-damaged stones."""
        bx, by, bw, bh = rect
        if via_template:
            return max(1, red_cols, int(round(bw * 0.965)))
        h, w = frame_bgr.shape[:2]
        sx = max(0.55, w / 1920.0)
        max_scan = int(round(145.0 * sx))
        ry1 = max(0, by)
        ry2 = min(h, by + max(1, bh))
        rx1 = min(w, bx + bw)
        rx2 = min(w, rx1 + max_scan)
        if rx2 <= rx1 or ry2 <= ry1:
            return max(1, red_cols)
        strip_hsv = cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
        dark_empty = (strip_hsv[:, :, 2] < 82) & (strip_hsv[:, :, 1] < 95)
        col_dark_frac = np.mean(dark_empty, axis=0)
        empty_trough_cols = 0
        bright_streak = 0
        for frac in col_dark_frac:
            if float(frac) >= 0.55:
                empty_trough_cols += 1
                bright_streak = 0
            else:
                bright_streak += 1
                if bright_streak >= 3:
                    break
        if empty_trough_cols >= 4:
            cap_full = max(red_cols, int(round(135.0 * sx)))
            total_w = red_cols + empty_trough_cols
            if total_w <= cap_full:
                return max(1, total_w)
        return max(1, red_cols)

    def _capture_static_patch(self, frame_bgr: np.ndarray, bar_rect: tuple[int, int, int, int]) -> None:
        h, w = frame_bgr.shape[:2]
        bx, by, bw, bh = bar_rect
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        candidates = [
            # 1. Right bezel beside HP bar (captures Alfa2's [i][X] buttons — 100% inside panel, immune to sky)
            (bx + bw + 3, max(0, by - 7), min(w, bx + bw + 54), min(h, by + bh + 7)),
            # 2. Far-left target-name panel area (excludes %100.0 digits right next to bar)
            (max(0, bx - 175), max(0, by - 7), max(0, bx - 55), min(h, by + bh + 7)),
            # 3. Classic 2-row Metin2 panel header above HP bar (only accepted if dark 2D UI, not bright sky)
            (max(0, bx - 10), max(0, by - 22), min(w, bx + min(bw, 120)), max(0, by - 2)),
        ]

        patches: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for x1, y1, x2, y2 in candidates:
            pw, ph = x2 - x1, y2 - y1
            if pw < 16 or ph < 10:
                continue
            patch = gray[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            if float(np.mean(patch)) < 160.0 and float(np.std(patch)) >= 4.5:
                patches.append((patch.copy(), (x1, y1, pw, ph)))
                if len(patches) >= 2:
                    break

        self._static_patches = patches
        if patches:
            self._frame_patch, self._frame_patch_rect = patches[0]
        else:
            self._frame_patch = None
            self._frame_patch_rect = None

    def extract_name_crop(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Extract 3x upscaled black-on-white crop of ONLY the target name box (excludes %XX.X field)."""
        if not self._locked or self._bar_rect is None or frame_bgr is None or frame_bgr.size == 0:
            return None
        h, w = frame_bgr.shape[:2]
        bx, by, _bw, bh = self._bar_rect
        y1 = max(0, by - 7)
        y2 = min(h, by + bh + 7)
        x1 = max(0, bx - 245)
        x2 = max(x1 + 1, bx - 64)
        if (x2 - x1) < 30 or (y2 - y1) < 12:
            return None
        crop = frame_bgr[y1:y2, x1:x2]
        up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        # Convert crisp white-on-dark target name into clean black-on-white for WinRT OCR
        b, g, r = cv2.split(up)
        min_c = np.minimum(np.minimum(r, g), b)
        max_c = np.maximum(np.maximum(r, g), b)
        is_text = (min_c >= 155) & ((max_c - min_c) <= 55)
        out = np.full(up.shape[:2], 255, dtype=np.uint8)
        out[is_text] = 0
        out = cv2.copyMakeBorder(out, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    def update(self, frame_bgr: np.ndarray) -> TargetStatus:
        if frame_bgr is None or frame_bgr.size == 0:
            return TargetStatus()

        now = time.time()
        h, w = frame_bgr.shape[:2]

        if not self._locked:
            rect = self._try_lock(frame_bgr)
            if rect is None:
                return TargetStatus(locked=False, panel_alive=False)
            bx, by, bw, bh = rect
            roi = frame_bgr[max(0, by - 1) : min(h, by + bh + 1), max(0, bx) : min(w, bx + bw)]
            red_mask = self._red_mask(roi, sat_min=80, val_min=65)
            red_cols = int(np.sum(np.any(red_mask > 0, axis=0)))
            self._locked = True
            self._bar_rect = rect
            self._initial_red_cols = max(1, red_cols)
            self._full_bar_cols = self._measure_full_bar_cols(frame_bgr, rect, red_cols, self._locked_via_template)
            self._min_red_cols = max(1, red_cols)
            self._prev_red_cols = max(1, red_cols)
            self._last_damage_ts = now
            self._zero_red_since_ts = now if red_cols == 0 else 0.0
            self._ever_damaged = False
            self._capture_static_patch(frame_bgr, rect)
            hp_pct = self._pct_reader.read(frame_bgr, bx, by) if self._locked_via_ix else None
            self._initial_hp_pct = hp_pct
            self._min_hp_pct = hp_pct
            abs_hp = (hp_pct / 100.0) if hp_pct is not None else min(1.0, red_cols / float(max(1, self._full_bar_cols)))
            return TargetStatus(
                locked=True,
                panel_alive=True,
                hp_ratio=1.0,
                damage_progressed=False,
                last_damage_age_sec=0.0,
                abs_hp_ratio=abs_hp,
                hp_pct_ocr=hp_pct,
                target_shifted=False,
                zero_hp_age_sec=0.0,
            )

        assert self._bar_rect is not None
        bx, by, bw, bh = self._bar_rect
        target_shifted = False

        # 2B + 1A: If anchored via [i][X], verify panel liveness and track real panel shift (>=14px ignores centering jitter)
        ix_alive = False
        if self._locked_via_ix and self._ix_pos is not None and self._ix_tmpl_gray is not None:
            th_ix, tw_ix = self._ix_tmpl_gray.shape[:2]
            ox, oy = self._ix_pos
            ix_sc, nx, ny = self._match_ix_anchor(frame_bgr, (ox - 42, oy - 6, ox + tw_ix + 42, oy + th_ix + 6))
            if ix_sc >= 0.56:
                ix_alive = True
                if abs(nx - ox) >= 14:
                    target_shifted = True
                    self._ix_pos = (nx, ny)
                    bx = max(0, nx - 5 - 129)
                    by = max(0, ny + 5)
                    bw, bh = 129, 10
                    self._bar_rect = (bx, by, bw, bh)
                elif abs(nx - ox) >= 2:
                    # Quietly follow small 2..13px centering shift as digits change ('100.0' -> '99.8') without resetting!
                    self._ix_pos = (nx, ny)
                    bx = max(0, nx - 5 - 129)
                    by = max(0, ny + 5)
                    bw, bh = 129, 10
                    self._bar_rect = (bx, by, bw, bh)

        ry1 = max(0, by - 2)
        ry2 = min(h, by + bh + 2)
        rx1 = max(0, bx)
        rx2 = min(w, bx + bw)
        if rx2 <= rx1 or ry2 <= ry1:
            return TargetStatus(locked=True, panel_alive=False)

        bar_roi = frame_bgr[ry1:ry2, rx1:rx2]
        red_mask = self._red_mask(bar_roi, sat_min=80, val_min=65)
        red_cols = int(np.sum(np.any(red_mask > 0, axis=0)))
        hp_ratio = min(1.0, red_cols / float(max(1, self._initial_red_cols)))

        # Read exact side '%XX.X' BEFORE updating damage tracking so even a 0.2% drop counts immediately!
        hp_pct = self._pct_reader.read(frame_bgr, bx, by) if (self._locked_via_ix and ix_alive) else None
        pct_damaged_now = False
        if hp_pct is not None:
            if self._initial_hp_pct is None:
                self._initial_hp_pct = hp_pct
            if self._min_hp_pct is None:
                self._min_hp_pct = hp_pct
            else:
                if hp_pct <= self._min_hp_pct - 0.15:
                    self._min_hp_pct = hp_pct
                    pct_damaged_now = True
                # Real target swap: stone dropped <50% then jumped straight to >=95%
                elif self._min_hp_pct < 50.0 and hp_pct >= 95.0:
                    target_shifted = True
            hp_ratio = min(1.0, hp_pct / max(0.1, float(self._initial_hp_pct)))

        # 1A: Pixel-bar fallback jump check (only if bitmap %XX.X unreadable)
        if hp_pct is None and self._ever_damaged and red_cols >= self._min_red_cols + 18:
            target_shifted = True

        if red_cols == 0:
            if self._zero_red_since_ts == 0.0:
                self._zero_red_since_ts = now
        else:
            self._zero_red_since_ts = 0.0
        zero_hp_age = (now - self._zero_red_since_ts) if self._zero_red_since_ts > 0.0 else 0.0

        bar_damaged_now = (
            red_cols <= self._min_red_cols - 2 or max(red_cols, self._prev_red_cols) <= self._min_red_cols - 1
        )
        if pct_damaged_now or bar_damaged_now:
            if bar_damaged_now:
                self._min_red_cols = min(self._min_red_cols, red_cols)
            self._last_damage_ts = now
            self._ever_damaged = True
        self._prev_red_cols = red_cols

        if self._locked_via_ix and ix_alive:
            panel_alive = True
        else:
            # Fallback static dark-UI bezel/name patches (used for synthetic bars & non-[i][X] themes)
            header_alive = False
            best_patch_val = 0.0
            if self._static_patches:
                for patch, (px, py, pw, ph) in self._static_patches:
                    sy1 = max(0, py - 4)
                    sy2 = min(h, py + ph + 4)
                    sx1 = max(0, px - 10)
                    sx2 = min(w, px + pw + 10)
                    if (sy2 - sy1) >= ph and (sx2 - sx1) >= pw:
                        search_gray = cv2.cvtColor(frame_bgr[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY)
                        res = cv2.matchTemplate(search_gray, patch, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        if max_val > best_patch_val:
                            best_patch_val = float(max_val)
                        if max_val >= 0.56:
                            header_alive = True
                            break

            if self._static_patches:
                panel_alive = header_alive or (red_cols >= 3 and best_patch_val >= 0.50)
                if not panel_alive:
                    col_solid = np.sum(red_mask > 0, axis=0) >= max(3, int(bh * 0.45))
                    max_contig = 0
                    cur_run = 0
                    for is_solid in col_solid:
                        if is_solid:
                            cur_run += 1
                            if cur_run > max_contig:
                                max_contig = cur_run
                        else:
                            cur_run = 0
                    if max_contig >= max(10, int(bw * 0.08)):
                        panel_alive = True
                if not panel_alive:
                    re_rect = self._try_lock(frame_bgr)
                    if re_rect is not None and abs(re_rect[0] - bx) <= 35 and abs(re_rect[1] - by) <= 12:
                        self._bar_rect = re_rect
                        self._capture_static_patch(frame_bgr, re_rect)
                        target_shifted = True
                        panel_alive = True
            else:
                panel_alive = red_cols >= 2

        # 1B: Hard cap — if red bar stays completely empty for >= 2.5s, panel is dead!
        if zero_hp_age >= 2.5:
            panel_alive = False

        if not panel_alive:
            hp_pct = None
        elif hp_pct is None and self._locked_via_ix:
            hp_pct = self._pct_reader.read(frame_bgr, bx, by)
        abs_hp = (hp_pct / 100.0) if hp_pct is not None else min(1.0, red_cols / float(max(1, self._full_bar_cols)))
        return TargetStatus(
            locked=True,
            panel_alive=panel_alive,
            hp_ratio=hp_ratio,
            damage_progressed=self._ever_damaged,
            last_damage_age_sec=now - self._last_damage_ts,
            abs_hp_ratio=abs_hp,
            hp_pct_ocr=hp_pct,
            target_shifted=target_shifted,
            zero_hp_age_sec=zero_hp_age,
        )

    def is_visible(self, frame_bgr: np.ndarray) -> bool:
        return self.update(frame_bgr).panel_alive


# Backward-compatible alias
TargetHpBarDetector = TargetPanelTracker


class MotionTracker:
    """Fast (~0.15ms) ROI-only grayscale frame-diff tracker detecting world scrolling and center melee combat."""

    def __init__(self) -> None:
        self._prev_rois: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._prev_shape: Optional[tuple[int, int]] = None

    def reset(self) -> None:
        self._prev_rois = None
        self._prev_shape = None

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, bool]:
        if frame_bgr is None or frame_bgr.size == 0:
            return False, False
        h, w = frame_bgr.shape[:2]
        y1, y2 = int(h * 0.30), int(h * 0.45)
        cx, cy = w // 2, h // 2
        cy1, cy2 = max(0, cy - 145), min(h, cy + 115)
        cx1, cx2 = max(0, cx - 135), min(w, cx + 135)

        left_g = cv2.cvtColor(frame_bgr[y1:y2, int(w * 0.08) : int(w * 0.22)], cv2.COLOR_BGR2GRAY)
        right_g = cv2.cvtColor(frame_bgr[y1:y2, int(w * 0.78) : int(w * 0.92)], cv2.COLOR_BGR2GRAY)
        center_g = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)

        if self._prev_rois is None or self._prev_shape != (h, w):
            self._prev_rois = (left_g, right_g, center_g)
            self._prev_shape = (h, w)
            return False, False

        prev_l, prev_r, prev_c = self._prev_rois
        self._prev_rois = (left_g, right_g, center_g)

        scroll_mean = 0.5 * (
            float(np.mean(cv2.absdiff(left_g, prev_l))) + float(np.mean(cv2.absdiff(right_g, prev_r)))
        )
        world_scrolling = scroll_mean > 4.0

        center_diff = cv2.absdiff(center_g, prev_c)
        combat_frac = float(np.mean(center_diff > 18)) if center_diff.size > 0 else 0.0
        center_combat_active = combat_frac >= 0.035

        return world_scrolling, center_combat_active


def is_stone_contested_by_motion(frame1_bgr: np.ndarray, frame2_bgr: np.ndarray, det: Detection) -> bool:
    """Detect active melee combat (another player/mobs fighting) in the ring around a stone's base."""
    if frame1_bgr is None or frame2_bgr is None or frame1_bgr.shape != frame2_bgr.shape:
        return False

    h, w = frame1_bgr.shape[:2]
    gray1 = cv2.cvtColor(frame1_bgr, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)

    # Confirm camera/world is stationary during the comparison pair
    by1, by2 = int(h * 0.30), int(h * 0.45)
    left_bg = diff[by1:by2, int(w * 0.08) : int(w * 0.22)]
    right_bg = diff[by1:by2, int(w * 0.78) : int(w * 0.92)]
    global_mean_diff = 0.5 * (float(np.mean(left_bg)) + float(np.mean(right_bg)))
    if global_mean_diff > 3.5:
        return False
    bg_burst_frac = 0.5 * (float(np.mean(left_bg > 32)) + float(np.mean(right_bg > 32)))

    bw = max(16, det.width)
    bh = max(20, det.height)
    rx1 = max(0, int(round(det.x1 - 1.35 * bw)))
    rx2 = min(w, int(round(det.x2 + 1.35 * bw)))
    ry1 = max(0, int(round(det.y1 + 0.05 * bh)))
    ry2 = min(h, int(round(det.y2 + 0.65 * bh)))
    if (rx2 - rx1) < 16 or (ry2 - ry1) < 16:
        return False

    ring = diff[ry1:ry2, rx1:rx2].copy()
    mask = np.ones(ring.shape, dtype=bool)
    # Exclude the stone's own narrow upper glow core so ambient aura drift never false-triggers
    gx1 = max(0, int(round(det.x1 + 0.15 * bw)) - rx1)
    gx2 = min(ring.shape[1], int(round(det.x2 - 0.15 * bw)) - rx1)
    gy1 = max(0, int(round(det.y1)) - ry1)
    gy2 = min(ring.shape[0], int(round(det.y1 + 0.45 * bh)) - ry1)
    if gx2 > gx1 and gy2 > gy1:
        mask[gy1:gy2, gx1:gx2] = False

    ring_pixels = ring[mask]
    if ring_pixels.size < 40:
        return False
    burst_count = int(np.sum(ring_pixels > 32))
    ring_burst_frac = burst_count / float(ring_pixels.size)
    return burst_count >= 35 and ring_burst_frac >= max(0.095, bg_burst_frac * 4.5)
