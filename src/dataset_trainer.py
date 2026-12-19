"""Auto-verified YOLO dataset collector and offline local RTX 3070 YOLOv8 fine-tuner for Alfa2."""
from __future__ import annotations

import math
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .config import DATASET_DIR, MODELS_DIR


class DatasetRecorder:
    """Collects verified Metin stone frames in YOLO format with automatic train/val split and deduplication."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._last_record_ts: float = 0.0
        self._last_xy: Optional[tuple[int, int]] = None
        self._seq: int = 0

    @property
    def yaml_path(self) -> Path:
        return self.dataset_dir / "alfa2_data.yaml"

    @property
    def sample_count(self) -> int:
        if not self.dataset_dir.exists():
            return 0
        train_n = len(list((self.dataset_dir / "images" / "train").glob("*.jpg"))) if (self.dataset_dir / "images" / "train").exists() else 0
        val_n = len(list((self.dataset_dir / "images" / "val").glob("*.jpg"))) if (self.dataset_dir / "images" / "val").exists() else 0
        return train_n + val_n

    def ensure_layout(self) -> Path:
        for sub in ("images/train", "labels/train", "images/val", "labels/val"):
            (self.dataset_dir / sub).mkdir(parents=True, exist_ok=True)
        abs_posix = self.dataset_dir.resolve().as_posix()
        yaml_text = (
            f"path: {abs_posix}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"nc: 1\n"
            f"names: ['metin']\n"
        )
        self.yaml_path.write_text(yaml_text, encoding="utf-8")
        return self.yaml_path

    def maybe_record(
        self,
        frame_bgr: Optional[np.ndarray],
        detections: list[Any],
        player_xy: Optional[tuple[int, int]] = None,
        min_interval_sec: float = 8.0,
        force: bool = False,
    ) -> Optional[Path]:
        """Save a verified Metin frame and YOLO normalized labels if dedup criteria are met."""
        if frame_bgr is None or frame_bgr.size == 0 or not detections:
            return None

        now = time.time()
        if not force:
            if (now - self._last_record_ts) < min_interval_sec:
                return None
            if player_xy is not None and self._last_xy is not None:
                if math.hypot(player_xy[0] - self._last_xy[0], player_xy[1] - self._last_xy[1]) < 5.0:
                    if (now - self._last_record_ts) < 20.0:
                        return None

        h, w = frame_bgr.shape[:2]
        if w < 320 or h < 240:
            return None

        label_lines: list[str] = []
        for d in detections:
            if float(getattr(d, "score", 0.0)) < 0.42:
                continue
            bw_px = max(0, int(d.x2) - int(d.x1))
            bh_px = max(0, int(d.y2) - int(d.y1))
            if bw_px < 8 or bh_px < 8:
                continue
            cx = max(0.0, min(1.0, ((d.x1 + d.x2) * 0.5) / float(w)))
            cy = max(0.0, min(1.0, ((d.y1 + d.y2) * 0.5) / float(h)))
            bw = max(0.0, min(1.0, bw_px / float(w)))
            bh = max(0.0, min(1.0, bh_px / float(h)))
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not label_lines:
            return None

        self.ensure_layout()
        existing_total = self.sample_count
        split = "val" if ((existing_total + 1) % 5 == 0) else "train"
        self._seq += 1
        stem = f"alfa2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self._seq:04d}"

        img_path = self.dataset_dir / "images" / split / f"{stem}.jpg"
        lbl_path = self.dataset_dir / "labels" / split / f"{stem}.txt"
        ok = cv2.imwrite(str(img_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            return None
        lbl_text = "\n".join(label_lines) + "\n"
        lbl_path.write_text(lbl_text, encoding="utf-8")

        # Ensure val split always has at least 1 sample so Ultralytics validation never errors
        val_dir = self.dataset_dir / "images" / "val"
        if split == "train" and not any(val_dir.glob("*.jpg")):
            shutil.copy2(img_path, val_dir / f"{stem}.jpg")
            (self.dataset_dir / "labels" / "val" / f"{stem}.txt").write_text(lbl_text, encoding="utf-8")

        self._last_record_ts = now
        self._last_xy = player_xy
        return img_path


def find_local_base_pt() -> Optional[Path]:
    """Return an existing local Metin2 .pt checkpoint for 100% offline fine-tuning."""
    for name in ("kizil_orman.pt", "karli_harita.pt"):
        cand = MODELS_DIR / name
        if cand.exists() and cand.stat().st_size > 1_000_000:
            return cand
    if MODELS_DIR.exists():
        for cand in sorted(MODELS_DIR.glob("*.pt")):
            if cand.stat().st_size > 1_000_000:
                return cand
    return None


def train_custom_alfa2_model(
    dataset_dir: Path = DATASET_DIR,
    epochs: int = 25,
    imgsz: int = 640,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Path:
    """Fine-tune local Metin2 YOLOv8n checkpoint on collected Alfa2 dataset and export models/alfa2_ozel.onnx."""
    rec = DatasetRecorder(dataset_dir)
    count = rec.sample_count
    if count < 10:
        raise ValueError(f"Eğitim için en az 10 etiketli kare gerekli (mevcut: {count}). Önce veri kaydını açıp biraz kasılın.")

    base_pt = find_local_base_pt()
    if base_pt is None:
        raise FileNotFoundError(f"{MODELS_DIR} içinde yerel taban .pt ağırlığı (kizil_orman.pt / karli_harita.pt) bulunamadı.")

    yaml_path = rec.ensure_layout()
    if on_progress:
        on_progress(f"Eğitim başlatılıyor ({count} kare, {epochs} epoch, taban: {base_pt.name})...")

    import torch
    from ultralytics import YOLO

    device: Any = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(base_pt))
    # CRITICAL for Windows Smart App Control & offline isolation: workers=0 and amp=False
    model.train(
        data=str(yaml_path),
        epochs=max(1, int(epochs)),
        imgsz=int(imgsz),
        batch=8,
        device=device,
        workers=0,
        amp=False,
        project=str(Path(dataset_dir) / "runs"),
        name="alfa2_ft",
        exist_ok=True,
        verbose=False,
    )

    weights_dir = Path(dataset_dir) / "runs" / "alfa2_ft" / "weights"
    best_pt = weights_dir / "best.pt"
    if not best_pt.exists():
        best_pt = weights_dir / "last.pt"
    if not best_pt.exists():
        raise RuntimeError("Eğitim tamamlandı ancak best.pt ağırlık dosyası üretilemedi.")

    if on_progress:
        on_progress("Eğitilen model ONNX formatına dönüştürülüyor (models/alfa2_ozel.onnx)...")

    ft_model = YOLO(str(best_pt))
    exported = Path(ft_model.export(format="onnx", imgsz=int(imgsz), opset=17, simplify=False))
    out_onnx = MODELS_DIR / "alfa2_ozel.onnx"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_onnx)

    if on_progress:
        on_progress(f"Özel Alfa2 modeli hazır: {out_onnx.name}")
    return out_onnx
