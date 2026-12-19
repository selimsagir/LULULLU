"""Configuration and self-contained path isolation for Alfa2 / Metin2 Vision Assistant."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Keep all library configs and caches strictly inside the project folder
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".config" / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / ".config" / "torch"))
os.environ.setdefault("UV_CACHE_DIR", str(BASE_DIR / ".uv-cache"))

MODELS_DIR = BASE_DIR / "models"
MAPS_DIR = BASE_DIR / "maps"
DATASET_DIR = BASE_DIR / "dataset"
TEMPLATES_DIR = BASE_DIR / "templates"
BOT_CHECK_TEMPLATES_DIR = TEMPLATES_DIR / "bot_check"
ALERTS_DIR = BASE_DIR / "captures" / "alerts"
TEST_SAMPLES_DIR = BASE_DIR / "captures" / "test_samples"
LOGS_DIR = BASE_DIR / "logs"
CONFIG_PATH = BASE_DIR / "config.json"

MODEL_CATALOG: list[tuple[str, str]] = [
    ("alfa2_ozel.onnx", "Alfa2 Özel Eğitimli (ONNX)"),
    ("genel.onnx", "Genel Metinler (1-99 Çoklu Harita)"),
    ("kizil_orman.onnx", "Kızıl Orman (85-90 Lv. Metinler)"),
    ("kizil_orman.pt", "Kızıl Orman PT (85-90 Lv. CUDA)"),
    ("savas.onnx", "Savaş Metini (5 Lv.)"),
    ("dovus.onnx", "Dövüş Metini (10 Lv.)"),
    ("karanlik.onnx", "Karanlık Metini (30 Lv.)"),
    ("kiskanclik.onnx", "Kıskançlık Metini (35 Lv.)"),
    ("ruh.onnx", "Ruh Metini (40 Lv.)"),
    ("golge.onnx", "Gölge Metini (45 Lv.)"),
    ("dayaniklilik.onnx", "Dayanıklılık Metini (50 Lv.)"),
    ("karli_harita.onnx", "Karlı / Özel Harita (ONNX)"),
    ("karli_harita.pt", "Karlı / Özel Harita (PT CUDA)"),
]

DEFAULT_BOT_CHECK_KEYWORDS: list[str] = [
    "bot kontrol",
    "dogrulama",
    "guvenlik kontrol",
    "guvenlik kodu",
    "ucgen",
    "kare",
    "kareye",
    "daire",
    "daireye",
    "cember",
    "yildiz",
    "besgen",
    "altigen",
    "dikdortgen",
    "sekil",
    "sekle",
    "soruyu cevapla",
    "canavarlara vuramazsin",
    "geri al",
    "tek sayi",
    "cift sayi",
    "en buyuk",
    "en kucuk",
    "kucukten buyuge",
    "buyukten kucuge",
    "sirayla tikla",
    "kac tane",
    "kac adet",
    "rakamlari yaz",
    "sayiyi yaz",
    "robot degilim",
    "captcha",
    "dogrulama kodu",
]


def default_active_models() -> list[str]:
    if (MODELS_DIR / "alfa2_ozel.onnx").exists():
        return ["alfa2_ozel.onnx"]
    if (MODELS_DIR / "genel.onnx").exists():
        return ["genel.onnx"]
    if (MODELS_DIR / "kizil_orman.onnx").exists():
        return ["kizil_orman.onnx"]
    return ["genel.onnx"]


@dataclass
class AppConfig:
    window_title_hint: str = "Alfa2"
    active_models: list[str] = field(default_factory=default_active_models)
    confidence_threshold: float = 0.32
    nms_threshold: float = 0.45
    top_exclude_px: int = 45
    bottom_exclude_px: int = 115
    center_deadzone_px: int = 38
    click_jitter_px: int = 6
    attack_duration_sec: float = 16.0
    roam_walk_duration_sec: float = 8.0
    use_horizon_zoom: bool = True
    use_hp_bar_detection: bool = True
    skip_contested_stones: bool = True
    loot_key: str = "z"  # "z", "grave", or "none"
    camera_rotate_mode: str = "q_e"  # "q_e" or "right_drag"
    roam_move_mode: str = "w_key"  # "w_key", "click_ground", or "none"
    ocr_check_interval_sec: float = 1.5
    bot_check_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_BOT_CHECK_KEYWORDS))
    hotkey_start_resume: str = "numpad7"
    hotkey_pause_stop: str = "numpad8"
    hotkey_watch_only: str = "F10"
    alarm_sound_enabled: bool = True
    verify_target_name_ocr: bool = True
    use_map_navigation: bool = True
    use_atlas_map_scan: bool = False
    use_zone_lock: bool = False
    zone_center_x: int = 0
    zone_center_y: int = 0
    zone_radius: int = 130
    use_patrol_route: bool = False
    patrol_waypoints: list[list[int]] = field(default_factory=list)
    patrol_arrival_radius: int = 10
    record_training_samples: bool = False
    farm_target_mode: str = "metin"  # "metin", "mob", "mob_stationary", or "hybrid"
    mob_pull_key: str = "none"
    mob_pull_interval_sec: float = 8.0
    mob_skill_key: str = "none"
    mob_skill_interval_sec: float = 14.0
    auto_pot_enabled: bool = True
    auto_pot_hp_threshold: int = 65
    hp_pot_key: str = "1"

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            cfg = cls(**filtered)
            # Auto-migrate legacy H/J hotkeys to NumLock 7 / NumLock 8
            if cfg.hotkey_start_resume.strip().lower() == "h":
                cfg.hotkey_start_resume = "numpad7"
            if cfg.hotkey_pause_stop.strip().lower() == "j":
                cfg.hotkey_pause_stop = "numpad8"
            # Merge any newly added default bot-check keywords without losing user entries
            existing_kw = {k.strip().lower() for k in cfg.bot_check_keywords if isinstance(k, str)}
            for kw in DEFAULT_BOT_CHECK_KEYWORDS:
                if kw.strip().lower() not in existing_kw:
                    cfg.bot_check_keywords.append(kw)
                    existing_kw.add(kw.strip().lower())
            # Prune non-existent model entries only if at least one available model exists
            existing = [m for m in cfg.active_models if (MODELS_DIR / m).exists()]
            if existing:
                cfg.active_models = existing
            else:
                cfg.active_models = default_active_models()
            return cfg
        except Exception:
            return cls()

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def available_model_files() -> list[tuple[str, str]]:
    """Return (filename, display_label) pairs for models currently present in models/."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    # Prefer ONNX over PT when both exist for the same stem to avoid duplicate checkboxes
    has_onnx_stems = {p.stem for p in MODELS_DIR.glob("*.onnx")} if MODELS_DIR.exists() else set()
    for fname, label in MODEL_CATALOG:
        path = MODELS_DIR / fname
        if not path.exists():
            continue
        if path.suffix == ".pt" and path.stem in has_onnx_stems:
            continue
        found.append((fname, label))
        seen.add(fname)
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.iterdir()):
            if p.suffix.lower() in {".onnx", ".pt"} and p.name not in seen:
                if p.suffix.lower() == ".pt" and p.stem in has_onnx_stems:
                    continue
                found.append((p.name, p.name))
    return found
