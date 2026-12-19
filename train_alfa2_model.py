"""CLI entry point for offline RTX 3070 YOLOv8 fine-tuning on collected Alfa2 Metin frames."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import DATASET_DIR
from src.dataset_trainer import DatasetRecorder, find_local_base_pt, train_custom_alfa2_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Alfa2 Özel YOLOv8 Model Eğitimi (Yerel GPU)")
    parser.add_argument("--epochs", type=int, default=25, help="Eğitim turu sayısı (varsayılan: 25)")
    parser.add_argument("--imgsz", type=int, default=640, help="Giriş çözünürlüğü (varsayılan: 640)")
    parser.add_argument("--dataset", type=str, default=str(DATASET_DIR), help="Veri seti klasörü")
    parser.add_argument("--check-only", action="store_true", help="Eğitim yapmadan yalnızca veri setini ve yerel tabanı doğrula")
    args = parser.parse_args()

    ds_dir = Path(args.dataset)
    rec = DatasetRecorder(ds_dir)
    base_pt = find_local_base_pt()
    print(f"Veri seti klasörü: {ds_dir}")
    print(f"Toplanan kare sayısı: {rec.sample_count}")
    print(f"Yerel taban ağırlık: {base_pt}")

    if args.check_only:
        return 0 if base_pt is not None else 1

    out_onnx = train_custom_alfa2_model(
        dataset_dir=ds_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        on_progress=lambda msg: print(f"[TRAIN] {msg}", flush=True),
    )
    print(f"[OK] Exported custom model: {out_onnx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
