r"""Download verified pretrained Metin2 YOLOv8 models and offline test assets into the project folder."""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".config" / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / ".config" / "torch"))

MODELS_DIR = BASE_DIR / "models"
TEMPLATES_DIR = BASE_DIR / "templates"
SAMPLES_DIR = BASE_DIR / "captures" / "test_samples"

WAKOPIK_ONNX_BASE = "https://media.githubusercontent.com/media/wakopik/metin2-farm-bot/main/models"
ONNX_MODELS = [
    "genel.onnx",
    "savas.onnx",
    "dovus.onnx",
    "karanlik.onnx",
    "kiskanclik.onnx",
    "ruh.onnx",
    "golge.onnx",
    "dayaniklilik.onnx",
]

PT_MODELS = {
    "kizil_orman.pt": "https://raw.githubusercontent.com/muhammetsimssek/Metin2-AI-Vision-Bot/master/best.pt",
    "karli_harita.pt": "https://raw.githubusercontent.com/muhammetsimssek/Metin2-AI-Vision-Bot/master/best2.pt",
}


def download_file(url: str, dest: Path, min_bytes: int = 1024) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[SKIP] {dest.name} already present ({dest.stat().st_size:,} bytes)")
        return dest.stat().st_size
    parts = urllib.parse.urlsplit(url)
    safe_url = urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, urllib.parse.quote(parts.path, safe="/%"), parts.query, parts.fragment)
    )
    req = urllib.request.Request(safe_url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    size = tmp.stat().st_size
    if size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {dest.name} is too small ({size} bytes < {min_bytes}); likely LFS pointer or error page.")
    tmp.replace(dest)
    print(f"[OK]   {dest.name} ({size:,} bytes)")
    return size


def has_ultralytics() -> bool:
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Downloading 8 Metin2 1-99 YOLOv8 ONNX models ===")
    for name in ONNX_MODELS:
        url = f"{WAKOPIK_ONNX_BASE}/{name}"
        download_file(url, MODELS_DIR / name, min_bytes=1_000_000)

    print("\n=== 2. Downloading PT models (Kizil Orman & Karli Harita) ===")
    ultra_ok = has_ultralytics()
    if ultra_ok:
        from ultralytics import YOLO

        for name, url in PT_MODELS.items():
            pt_path = MODELS_DIR / name
            download_file(url, pt_path, min_bytes=1_000_000)
            onnx_path = pt_path.with_suffix(".onnx")
            if not onnx_path.exists() or onnx_path.stat().st_size < 1_000_000:
                print(f"[EXPORT] Exporting {name} -> {onnx_path.name} (imgsz=640)...")
                model = YOLO(str(pt_path))
                exported = model.export(format="onnx", imgsz=640, opset=17, simplify=False)
                exported_path = Path(exported)
                if exported_path.resolve() != onnx_path.resolve() and exported_path.exists():
                    exported_path.replace(onnx_path)
                print(f"[OK]   {onnx_path.name} ({onnx_path.stat().st_size:,} bytes)")
            else:
                print(f"[SKIP] {onnx_path.name} already present ({onnx_path.stat().st_size:,} bytes)")
    else:
        print("[INFO] Ultralytics/Torch not active; running strictly with the 8 DirectML ONNX models.")

    print("\n=== 3. Downloading HP bar reference template ===")
    hp_dest = TEMPLATES_DIR / "hp_bar.png"
    hp_urls = [
        "https://media.githubusercontent.com/media/wakopik/metin2-farm-bot/main/hp_bar/_hpbar.png",
        "https://raw.githubusercontent.com/wakopik/metin2-farm-bot/main/hp_bar/_hpbar.png",
    ]
    for url in hp_urls:
        try:
            download_file(url, hp_dest, min_bytes=200)
            break
        except Exception as exc:
            print(f"[WARN] HP bar fetch attempt failed ({url}): {exc}")

    print("\n=== 4. Downloading 2 real Metin2 test screenshots for offline verification ===")
    api_url = "https://api.github.com/repos/muhammetsimssek/Metin2-AI-Vision-Bot/contents/Stones_img"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    pngs = [e for e in entries if isinstance(e, dict) and str(e.get("name", "")).lower().endswith(".png") and e.get("download_url")]
    if len(pngs) < 2:
        raise RuntimeError(f"Expected >=2 PNGs in Stones_img, got {len(pngs)}")
    for idx, entry in enumerate(pngs[:2], start=1):
        download_file(entry["download_url"], SAMPLES_DIR / f"sample{idx}.png", min_bytes=50_000)

    print("\n=== All assets ready ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
