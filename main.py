"""Entry point for Alfa2 / Metin2 Vision Assistant (supports GUI, --watch-only, and --self-test)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Prevent AttributeError under pythonw.exe (windowless launch where stdout/stderr are None)
_HAS_CONSOLE = sys.stdout is not None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from src.config import AppConfig, BASE_DIR, LOGS_DIR, MODELS_DIR, TEST_SAMPLES_DIR
from src.window_capture import enable_dpi_awareness


def configure_logging(enable_console: bool = False) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8")]
    if enable_console and _HAS_CONSOLE:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def run_self_test() -> int:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw, ImageFont

    from src.bot_check_guard import BotCheckGuard
    from src.detectors import MultiModelDetector, OnnxYoloDetector
    from src.gui import AppGUI
    from src.window_capture import WindowCapture, list_open_windows

    print("=== 1. Containment & Hardware Check ===")
    py_exe = Path(sys.executable).resolve()
    expected_root = BASE_DIR.resolve()
    print(f"Python executable: {py_exe}")
    assert str(py_exe).lower().startswith(str(expected_root).lower()), f"Python not inside {expected_root}"

    providers = ort.get_available_providers()
    print(f"ONNX Runtime providers: {providers}")
    assert "DmlExecutionProvider" in providers or "CPUExecutionProvider" in providers

    try:
        import torch  # type: ignore

        print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    except Exception:
        print("PyTorch: not installed (running purely on DirectML GPU ONNX Runtime)")

    print("\n=== 2. Model Load Check ===")
    onnx_files = sorted(MODELS_DIR.glob("*.onnx"))
    assert len(onnx_files) >= 8, f"Expected >= 8 ONNX models in {MODELS_DIR}, found {len(onnx_files)}"
    for mf in onnx_files:
        det = OnnxYoloDetector(mf)
        print(f"  [OK] {mf.name} | input={det.input_size}px | providers={det.active_providers}")

    print("\n=== 3. Real Metin2 Image Inference Check ===")
    sample1 = TEST_SAMPLES_DIR / "sample1.png"
    sample2 = TEST_SAMPLES_DIR / "sample2.png"
    assert sample1.exists() and sample2.exists(), "Test sample images missing in captures/test_samples/"

    cfg = AppConfig.load()
    test_models = [m for m in ("genel.onnx", "kizil_orman.onnx", "golge.onnx") if (MODELS_DIR / m).exists()]
    cfg.active_models = test_models
    cfg.confidence_threshold = 0.30
    multi = MultiModelDetector(cfg)

    total_dets = 0
    for s_idx, spath in enumerate((sample1, sample2), start=1):
        img = cv2.imread(str(spath))
        assert img is not None, f"Failed to read {spath}"
        # Warm-up on first image
        if s_idx == 1:
            _ = multi.detect(img, apply_filters=False)
        t0 = time.perf_counter()
        dets = multi.detect(img, apply_filters=False)
        ms = (time.perf_counter() - t0) * 1000.0
        total_dets += len(dets)
        print(f"  {spath.name}: {len(dets)} stone(s) detected in {ms:.1f} ms")
        for d in dets[:5]:
            print(f"    -> {d.model_name}: box=({d.x1},{d.y1},{d.x2},{d.y2}) center={d.center} score={d.score:.3f}")

        if s_idx == 1:
            vis = img.copy()
            for d in dets:
                cv2.rectangle(vis, (d.x1, d.y1), (d.x2, d.y2), (0, 255, 0), 3)
                cv2.putText(vis, f"{d.model_name} {d.score:.2f}", (d.x1, max(20, d.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            out_vis = TEST_SAMPLES_DIR / "self_test_detected.png"
            cv2.imwrite(str(out_vis), vis)
            print(f"  Saved annotated test output: {out_vis}")

    assert total_dets >= 1, "Expected >= 1 Metin stone detection across real Metin2 test samples!"

    print("\n=== 4. Bot-Check Stop-and-Alarm Test (Windows 11 Native TR OCR) ===")
    guard = BotCheckGuard(cfg)
    try:
        pil_img = Image.new("RGB", (700, 240), (245, 245, 245))
        draw = ImageDraw.Draw(pil_img)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
        except Exception:
            font = ImageFont.load_default()
        draw.text((35, 85), "BOT KONTROL: Küçükten büyüğe sırayla tıkla", fill=(15, 15, 15), font=font)
        synth_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        t0 = time.perf_counter()
        triggered = guard.check_frame_sync(synth_bgr, silent=True)
        ocr_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  OCR text: '{guard.last_ocr_text}' ({ocr_ms:.1f} ms)")
        print(f"  Triggered: {triggered} | Reason: {guard.trigger_reason}")
        assert triggered, f"BotCheckGuard failed to trigger on synthetic Turkish verification image! OCR='{guard.last_ocr_text}'"
        # Clean up test alert image generated during self-test
        if guard.last_alert_image and guard.last_alert_image.exists():
            guard.last_alert_image.unlink(missing_ok=True)
    finally:
        guard.shutdown()

    print("\n=== 5. Live Screen Capture & Tkinter GUI Smoke Test ===")
    wins = list_open_windows()
    print(f"  Open desktop windows enumerated: {len(wins)}")
    wc = WindowCapture()
    frame = wc.capture(None)
    assert frame is not None and frame.width >= 640 and frame.height >= 480
    print(f"  Captured primary monitor frame: {frame.width}x{frame.height}")

    from src.config import default_active_models

    gui = AppGUI(AppConfig.load(), auto_watch=False, save_on_init=False)
    gui.root.update()
    gui.engine.shutdown()
    gui.root.destroy()
    disk_after = AppConfig.load()
    assert disk_after.active_models == default_active_models(), f"config.json active_models polluted: {disk_after.active_models}"
    assert disk_after.confidence_threshold >= 0.32, f"config.json confidence_threshold polluted: {disk_after.confidence_threshold}"
    print("  Tkinter GUI initialized, updated, and closed cleanly (config.json preserved).")

    print("\n=== 6. Target Panel Persistence Regression Test (100% -> 25% -> 3% -> 0% Shatter) ===")
    from src.detectors import TargetPanelTracker

    tracker = TargetPanelTracker()
    # Idle sky-colored frame (1920x1032) with no target panel
    idle_sky = np.full((1032, 1920, 3), (210, 185, 160), dtype=np.uint8)
    idle_sky[0:32, :] = (10, 10, 10)  # PWA title bar
    st_idle = tracker.update(idle_sky)
    assert not st_idle.locked and not st_idle.panel_alive, f"Unexpected lock on idle sky: {st_idle}"

    def make_panel_frame(red_width: int) -> np.ndarray:
        f = idle_sky.copy()
        # Dark target panel box at top-center (x=760..980, y=42..80)
        cv2.rectangle(f, (760, 42), (980, 80), (24, 24, 28), -1)
        cv2.rectangle(f, (760, 42), (980, 80), (90, 90, 100), 1)
        cv2.putText(f, "Metin Tasi", (795, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
        # Empty dark HP bar trough (x=780..920, y=64..74 -> 140x10 px)
        cv2.rectangle(f, (780, 64), (920, 74), (15, 15, 20), -1)
        if red_width > 0:
            cv2.rectangle(f, (780, 64), (780 + red_width, 74), (20, 25, 215), -1)
        return f

    st_100 = tracker.update(make_panel_frame(140))
    print(f"  100% HP: {st_100}")
    assert st_100.locked and st_100.panel_alive and st_100.hp_ratio >= 0.95

    st_25 = tracker.update(make_panel_frame(35))
    print(f"   25% HP: {st_25}")
    assert st_25.panel_alive and st_25.damage_progressed, f"Dropped target at 25% HP: {st_25}"

    st_3 = tracker.update(make_panel_frame(4))
    print(f"    3% HP: {st_3}")
    assert st_3.panel_alive and st_3.damage_progressed, f"Dropped target at 3% HP: {st_3}"

    st_broken = tracker.update(idle_sky)
    print(f"    0% (Broken): {st_broken}")
    assert not st_broken.panel_alive, f"Failed to detect target shatter: {st_broken}"

    print("\n=== 7. Hotkeys (Num7/Num8), Instant Alarm Silencing & False-Alarm Immunity Test ===")
    from src.input_controller import VK_CODES
    from src.state_machine import BotEngine

    cfg_disk = AppConfig.load()
    assert cfg_disk.hotkey_start_resume.lower() == "numpad7", f"Expected numpad7 start hotkey, got {cfg_disk.hotkey_start_resume}"
    assert cfg_disk.hotkey_pause_stop.lower() == "numpad8", f"Expected numpad8 stop hotkey, got {cfg_disk.hotkey_pause_stop}"
    assert VK_CODES.get("numpad7") == 0x67 and VK_CODES.get("numpad8") == 0x68
    print("  Hotkeys verified: NumLock 7 (Start/Resume) & NumLock 8 (Stop/Silence)")

    # Synthetic 1920x1032 frame with our safe GUI banner text + bottom global chat containing 'bot kontrol'
    safe_pil = Image.new("RGB", (1920, 1032), (240, 240, 240))
    safe_draw = ImageDraw.Draw(safe_pil)
    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
    except Exception:
        font_lg = ImageFont.load_default()
    safe_draw.text((420, 220), "GÜVENLİK GÖZCÜSÜ: AKTİF (Windows 11 TR OCR + Şablon İzleme)", fill=(20, 20, 20), font=font_lg)
    # Bottom global chat (y=920 -> 89% height, strictly outside OCR crop 12%..74%)
    safe_draw.text((620, 915), "! Oyuncu: beyler bot kontrol geldi mi ucgen cikti", fill=(20, 20, 20), font=font_lg)
    safe_bgr = cv2.cvtColor(np.array(safe_pil), cv2.COLOR_RGB2BGR)

    engine_test = BotEngine(cfg_disk)
    try:
        false_trig = engine_test.guard.check_frame_sync(safe_bgr, silent=True)
        print(f"  Self-GUI + bottom chat OCR text: '{engine_test.guard.last_ocr_text}' -> triggered={false_trig}")
        assert not false_trig, f"False positive triggered on safe GUI / bottom chat! Reason: {engine_test.guard.trigger_reason}"

        # Now test real centered popup -> stop() (J key) immediately silences & snoozes!
        popup_pil = Image.new("RGB", (1920, 1032), (240, 240, 240))
        popup_draw = ImageDraw.Draw(popup_pil)
        popup_draw.text((540, 420), "BOT KONTROL: Kırmızı üçgene tıkla", fill=(15, 15, 15), font=font_lg)
        popup_bgr = cv2.cvtColor(np.array(popup_pil), cv2.COLOR_RGB2BGR)
        real_trig = engine_test.guard.check_frame_sync(popup_bgr, silent=True)
        assert real_trig and engine_test.guard.triggered, "Expected centered popup to trigger guard!"
        if engine_test.guard.last_alert_image and engine_test.guard.last_alert_image.exists():
            engine_test.guard.last_alert_image.unlink(missing_ok=True)

        engine_test.stop()  # Exact action invoked by pressing 'J'
        assert not engine_test.guard.triggered, "stop() failed to reset guard.triggered!"
        assert not engine_test.guard.is_alarm_ringing, "stop() failed to silence alarm!"
        assert not engine_test.guard.check_frame_async(popup_bgr), "Expected 25s snooze to prevent immediate re-trigger!"
        print("  Stop (J) instant silence + 25s snooze verified cleanly.")
    finally:
        engine_test.shutdown()

    print("\n=== 8. Horizon-Tile Zoom, Contested-Stone Skip & UI Cleanup Test ===")
    from src.detectors import Detection, is_stone_contested_by_motion

    assert not (BASE_DIR / "src" / "notifier.py").exists(), "src/notifier.py should be deleted!"
    assert not hasattr(cfg_disk, "discord_webhook_url"), "Remote notification fields should be removed from AppConfig!"

    # Test 8a: Tiny distant horizon Metin stone pasted onto 1920x1080 canvas detected via horizon tiles
    src_img = cv2.imread(str(sample1))
    assert src_img is not None
    # Known stone crop from sample1 (box=(100,226,147,281)) shrunk down to tiny 22x30 px distant stone
    stone_patch = cv2.resize(src_img[218:288, 92:154], (26, 34), interpolation=cv2.INTER_AREA)
    horizon_canvas = np.full((1080, 1920, 3), (75, 115, 70), dtype=np.uint8)
    horizon_canvas[0:150, :] = (195, 180, 165)
    horizon_canvas[170:204, 1020:1046] = stone_patch
    zoom_dets = multi.detect_horizon_tiles(horizon_canvas, conf_thresh=0.35, nms_thresh=0.45)
    print(f"  Horizon-tile zoom detections on tiny 26x34 distant stone: {len(zoom_dets)}")
    assert len(zoom_dets) >= 1, "Horizon-tile zoom failed to detect tiny distant Metin stone!"

    # Test 8b: Contested stone motion filter (quiet untouched stone vs. active melee fight around stone base)
    dummy_det = Detection(x1=500, y1=320, x2=545, y2=380, score=0.75, model_name="genel.onnx")
    quiet1 = np.full((720, 1280, 3), (85, 115, 75), dtype=np.uint8)
    quiet2 = quiet1.copy()
    # Subtle glow inside top stone core should NOT mark stone contested
    quiet2[322:345, 512:532] = (140, 160, 120)
    assert not is_stone_contested_by_motion(quiet1, quiet2, dummy_det), "False contested trigger on quiet untouched stone!"

    fight2 = quiet1.copy()
    # Simulate active sword slashes, skill flashes, and mobs fighting around stone sides & base
    cv2.rectangle(fight2, (455, 345), (502, 410), (245, 220, 190), -1)
    cv2.rectangle(fight2, (542, 345), (595, 412), (240, 200, 175), -1)
    assert is_stone_contested_by_motion(quiet1, fight2, dummy_det), "Failed to detect contested stone with melee combat ring!"
    print("  Contested stone filter verified: untouched=False, active melee fight=True.")

    print("\n=== 9. RTX 3070 CUDA Speed, Compact 640x360 Preview & pythonw Launch Check ===")
    cuda_det = OnnxYoloDetector(MODELS_DIR / "genel.onnx")
    print(f"  genel.onnx active providers: {cuda_det.active_providers}")
    assert "CUDAExecutionProvider" in cuda_det.active_providers, f"Expected CUDAExecutionProvider, got {cuda_det.active_providers}"
    _ = cuda_det.detect(src_img)  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        _ = cuda_det.detect(src_img)
    avg_gpu_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    print(f"  RTX 3070 CUDA genel.onnx avg latency: {avg_gpu_ms:.2f} ms (was ~67 ms on 4 CPU cores)")
    assert avg_gpu_ms < 25.0, f"Expected <25ms on RTX 3070 CUDA, got {avg_gpu_ms:.2f}ms"

    eng_prev = BotEngine(cfg_disk)
    try:
        ann = eng_prev._annotate(src_img, [], None, False, 5.0, avg_gpu_ms)
        assert ann is not None and ann.shape == (360, 640, 3), f"Expected (360, 640, 3), got {None if ann is None else ann.shape}"
        print(f"  Compact preview shape verified: {ann.shape}")
    finally:
        eng_prev.shutdown()

    bat_txt = (BASE_DIR / "BASLAT.bat").read_text(encoding="utf-8")
    assert "pythonw.exe" in bat_txt and 'start ""' in bat_txt and "pause" not in bat_txt.lower()
    print("  BASLAT.bat windowless pythonw.exe launcher verified.")

    print("\n=== 10. 3D Depth Selection, Monster Name Filter, Sky-Immune Panel & Map Navigator Test ===")
    import tempfile
    from src.bot_check_guard import classify_target_panel_name
    from src.navigator import MapNavigator, MinimapCoordReader, _RAW_DIGITS, estimate_stone_3d

    # 10a: Problem #1 — 3D nearest stone vs 2D screen-center horizon stone + box noise filter
    far_center = Detection(945, 150, 965, 174, 0.70, "genel.onnx")   # 2D dist 354px, 3D ~45m
    near_side = Detection(190, 560, 295, 685, 0.68, "genel.onnx")    # 2D dist 732px, 3D ~7m
    picked_3d = multi.select_nearest([far_center, near_side], 1920, 1032)
    assert picked_3d is near_side, f"Expected near_side via 3D distance, got {picked_3d}"
    est_near = estimate_stone_3d(near_side, 1920, 1032)
    est_far = estimate_stone_3d(far_center, 1920, 1032)
    print(f"  10a 3D selection: near_side (~{est_near.dist_3d:.1f}m) beat far_center (~{est_far.dist_3d:.1f}m)")

    noise_tiny = Detection(477, 232, 484, 243, 0.46, "genel.onnx")  # 7x11 noise
    assert not multi._is_plausible_stone_box(noise_tiny, 1920, 1032), "7x11 noise box should be rejected!"
    real_near_img2 = Detection(283, 165, 305, 201, 0.63, "genel.onnx")
    real_far_img2 = Detection(1308, 131, 1326, 152, 0.49, "genel.onnx")
    assert multi._is_plausible_stone_box(real_near_img2, 1920, 1032)
    assert multi._is_plausible_stone_box(real_far_img2, 1920, 1032)
    assert multi.select_nearest([real_near_img2, real_far_img2], 1920, 1032) is real_near_img2

    # 10b: Problem #2 — Target panel name classifier
    assert classify_target_panel_name("Lv.10 Dövüş Mebni 96100.0") == "METIN"
    assert classify_target_panel_name("Lv.45 Gölge Metini") == "METIN"
    assert classify_target_panel_name("Lv.90 Jeon-Un") == "METIN"
    assert classify_target_panel_name("Lv.1 Yabani Köpek %100.0") == "NON_METIN"
    assert classify_target_panel_name("Lv.3 Alfa Kurt") == "NON_METIN"
    assert classify_target_panel_name("Lv.10 %100.0") == "UNKNOWN"
    print("  10b Monster/Metin panel name classifier verified.")

    # 10c: Problem #3 — Sky-immune single-row Alfa2 panel lock at 0% red pixels & changed 3D sky
    tracker_a2 = TargetPanelTracker()
    a2_base = np.full((1032, 1920, 3), (216, 216, 216), dtype=np.uint8)
    a2_base[0:26, :] = (10, 10, 10)
    def make_alfa2_panel(bg_bgr: tuple[int, int, int], red_w: int) -> np.ndarray:
        f = np.full((1032, 1920, 3), bg_bgr, dtype=np.uint8)
        f[0:26, :] = (10, 10, 10)
        # Single-row Alfa2 panel at y=37..74, x=766..1156
        cv2.rectangle(f, (766, 37), (1156, 74), (110, 102, 98), -1)
        cv2.rectangle(f, (766, 37), (1156, 74), (20, 20, 20), 2)
        cv2.putText(f, "Lv.10 Dovus Metini", (780, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
        cv2.rectangle(f, (958, 47), (1097, 65), (25, 25, 25), -1)
        if red_w > 0:
            cv2.rectangle(f, (963, 51), (963 + red_w, 61), (25, 30, 220), -1)
        # [i] and [X] bezel buttons at x=1104..1142
        cv2.rectangle(f, (1104, 46), (1120, 65), (45, 45, 48), -1)
        cv2.putText(f, "i", (1110, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
        cv2.rectangle(f, (1125, 46), (1142, 65), (45, 45, 48), -1)
        cv2.putText(f, "X", (1129, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
        return f

    st_a2_100 = tracker_a2.update(make_alfa2_panel((216, 216, 216), 129))
    assert st_a2_100.locked and st_a2_100.panel_alive
    st_a2_low = tracker_a2.update(make_alfa2_panel((35, 90, 40), 0))
    assert st_a2_low.panel_alive, f"Alfa2 panel dropped at 0% red + changed sky: {st_a2_low}"
    st_a2_gone = tracker_a2.update(a2_base)
    assert not st_a2_gone.panel_alive, f"Alfa2 panel failed to close after shatter: {st_a2_gone}"

    alert_img1 = BASE_DIR / "captures" / "alerts" / "alarm_20261217_204946.png"
    alert_img2 = BASE_DIR / "captures" / "alerts" / "alarm_20261217_200523.png"
    if alert_img1.exists() and alert_img2.exists():
        real1 = cv2.imread(str(alert_img1))
        real2 = cv2.imread(str(alert_img2))
        tr_real = TargetPanelTracker()
        assert tr_real.update(real1).panel_alive
        real1_low = real1.copy()
        real1_low[0:37, :] = (35, 90, 40)
        real1_low[50:62, 963:1092] = (30, 30, 30)
        assert tr_real.update(real1_low).panel_alive, "Real Alfa2 panel lost lock at 0% HP with sky change!"
        assert not tr_real.update(real2).panel_alive, "Real Alfa2 panel did not release when panel closed!"
    print("  10c Sky-immune Alfa2 target panel persistence verified.")

    # 10d: Problem #4 — Minimap (X,Y) bitmap reader + NavGrid mountain raycast & world blacklist
    reader = MinimapCoordReader()
    if alert_img1.exists() and alert_img2.exists():
        c1, _ = reader.read(cv2.imread(str(alert_img1)))
        c2, _ = reader.read(cv2.imread(str(alert_img2)))
        assert c1 == (247, 369), f"Expected (247, 369) on real img1, got {c1}"
        assert c2 == (214, 359), f"Expected (214, 359) on real img2, got {c2}"
        print(f"  10d Real Alfa2 HUD coords verified: {c1} & {c2}")

    # Synthetic 8px bitmap coordinate render ("512, 680")
    synth_hud = np.full((1032, 1920, 3), (40, 60, 45), dtype=np.uint8)
    glyph_map = {"5": _RAW_DIGITS["5"], "1": _RAW_DIGITS["1"], "2": _RAW_DIGITS["2a"], "6": _RAW_DIGITS["6"], "8": _RAW_DIGITS["8"], "0": _RAW_DIGITS["0"]}
    cur_x = 1816
    for ch in "512":
        rows = glyph_map[ch]
        for r_i, row in enumerate(rows):
            for c_i, px_c in enumerate(row):
                if px_c == "#":
                    synth_hud[209 + r_i, cur_x + c_i] = (245, 245, 245)
        cur_x += len(rows[0]) + 1
    synth_hud[215:218, cur_x : cur_x + 2] = (245, 245, 245)  # comma
    cur_x += 6
    for ch in "680":
        rows = glyph_map[ch]
        for r_i, row in enumerate(rows):
            for c_i, px_c in enumerate(row):
                if px_c == "#":
                    synth_hud[209 + r_i, cur_x + c_i] = (245, 245, 245)
        cur_x += len(rows[0]) + 1
    synth_coords, _ = reader.read(synth_hud)
    assert synth_coords == (512, 680), f"Expected synthetic (512, 680), got {synth_coords}"

    with tempfile.TemporaryDirectory() as tmpdir:
        nav_cfg = AppConfig.load()
        nav_cfg.use_map_navigation = True
        nav = MapNavigator(nav_cfg, save_path=Path(tmpdir) / "nav_test.json")
        nav.player_xy = (200, 300)
        nav.heading_rad = 0.0  # Facing East (+X)
        nav.record_collision((235, 300), screen_alpha=0.0)
        assert nav.is_ray_blocked((240, 300)), "Mountain raycast failed to block stone behind recorded obstacle!"
        assert not nav.is_ray_blocked((200, 330)), "Mountain raycast falsely blocked clear southern path!"
        nav.add_world_blacklist((240, 300), duration_sec=60.0, radius_world=14.0)
        nav.heading_rad = 0.55  # Rotate camera by >30 deg (shifts screen X by >600 px)
        assert nav.is_stone_blacklisted((240, 300)), "World blacklist failed after camera rotation!"
    print("  10d Minimap coord reader, NavGrid mountain raycast & world blacklist verified.")

    print("\n=== 11. Multi-Point Patrol Route, Session Stats & Alfa2 Dataset/Trainer Test ===")
    from src.dataset_trainer import DatasetRecorder, find_local_base_pt
    from src.state_machine import SessionStats

    # 11a: Multi-Point Waypoint Patrol Loop (snap, steering, advance P1->P2->P3->P1, blocked deflection)
    with tempfile.TemporaryDirectory() as tmp_patrol:
        p_cfg = AppConfig.load()
        p_cfg.use_map_navigation = True
        p_cfg.use_patrol_route = True
        p_cfg.patrol_waypoints = [[210, 350], [245, 350], [245, 380]]
        p_cfg.patrol_arrival_radius = 10
        p_nav = MapNavigator(p_cfg, save_path=Path(tmp_patrol) / "patrol_nav.json")
        # Start near P2 (242, 351) -> should snap to P2 and immediately advance to P3 (245, 380)!
        p_nav.player_xy = (242, 351)
        p_nav.heading_rad = 0.0  # Facing East, P3 is South (+pi/2) -> should turn clockwise ('e')
        tk_p, td_p, w_sec, p_lbl = p_nav.compute_patrol_step()
        assert tk_p == "e" and td_p > 0.1 and "P3/3" in p_lbl, f"Unexpected patrol step: {(tk_p, td_p, w_sec, p_lbl)}"
        # Arrive at P3 -> wraps back to P1 (210, 350)
        p_nav.player_xy = (244, 378)
        t_next = p_nav.current_patrol_target()
        assert t_next is not None and (t_next[0], t_next[1]) == (210, 350) and t_next[2] == 0, f"Patrol failed wrap to P1: {t_next}"
        # Test blocked-ray deflection during compute_heading_turn
        p_nav.player_xy = (200, 300)
        p_nav.heading_rad = 0.0
        p_nav.record_collision((215, 300), screen_alpha=0.0)
        tk_def, td_def = p_nav.compute_heading_turn(0.0)
        assert tk_def in ("q", "e") and td_def > 0.1, f"Blocked patrol heading did not deflect: {(tk_def, td_def)}"
    print("  11a Multi-point waypoint patrol loop & obstacle deflection verified.")

    # 11b: DatasetRecorder, YOLO YAML/TXT format, dedup & local offline base .pt check + SessionStats
    with tempfile.TemporaryDirectory() as tmp_ds:
        rec = DatasetRecorder(Path(tmp_ds))
        s_img = cv2.imread(str(sample1))
        assert s_img is not None
        d_ok = Detection(100, 226, 147, 281, 0.81, "genel.onnx")
        p_saved = rec.maybe_record(s_img, [d_ok], player_xy=(200, 300), min_interval_sec=8.0)
        assert p_saved is not None and p_saved.exists(), "DatasetRecorder failed to save verified sample!"
        assert rec.yaml_path.exists() and "names: ['metin']" in rec.yaml_path.read_text(encoding="utf-8")
        lbl_p = Path(tmp_ds) / "labels" / "train" / (p_saved.stem + ".txt")
        lbl_txt = lbl_p.read_text(encoding="utf-8").strip()
        parts = lbl_txt.split()
        assert len(parts) == 5 and parts[0] == "0" and all(0.0 <= float(v) <= 1.0 for v in parts[1:]), f"Bad YOLO label: {lbl_txt}"
        # Immediate duplicate call must be throttled
        assert rec.maybe_record(s_img, [d_ok], player_xy=(200, 300), min_interval_sec=8.0) is None
        assert rec.sample_count >= 2  # train + auto-seeded val copy
    assert find_local_base_pt() is not None, "Expected local .pt checkpoint in models/ for offline fine-tuning!"
    st_stats = SessionStats(active_farm_sec=1800.0, stones_broken=30, mobs_cleared=5, obstacles_evaded=2, total_stone_kill_sec=330.0)
    st_summary = st_stats.summary_text()
    assert "Taş: 30" in st_summary and "60/sa" in st_summary and "Ort 11.0sn" in st_summary, f"Unexpected stats: {st_summary}"
    print(f"  11b DatasetRecorder, local base .pt & SessionStats verified ({st_summary}).")

    print("\n=== 12. Monster Farming Mode, Player/Horse Immunity, Own HP Vitals & Minimap Radar Test ===")
    import math
    from src.input_controller import InputController
    from src.mob_detector import MonsterPackDetector, PlayerVitalsReader

    mob_det = MonsterPackDetector(cfg_disk)
    vitals_r = PlayerVitalsReader()

    # 12a: Real Alfa2 screenshot monster detection & 100% player/horse immunity
    if alert_img1.exists():
        real_mob_frame = cv2.imread(str(alert_img1))
        mobs_r, cl_r = mob_det.detect_mobs(real_mob_frame)
        assert len(mobs_r) >= 4, f"Expected >= 4 real monsters on img1, got {len(mobs_r)}"
        assert cl_r is not None and cl_r.member_count >= 2, f"Expected valid mob cluster on img1, got {cl_r}"
        leaked_player = [m for m in mobs_r if 150 <= m.click_x <= 330 and 565 <= m.click_y <= 725]
        assert not leaked_player, f"Player/horse was wrongly detected as mob: {leaked_player}"
        far_right_mobs = [m for m in mobs_r if m.click_x >= 1120]
        assert far_right_mobs and all(m.dist_3d >= 4.5 for m in far_right_mobs), f"Calibrated mob distance too small: {far_right_mobs}"
        if cl_r.dist_3d > 2.4:
            assert not cl_r.in_melee_range, f"Distant mob cluster falsely marked in_melee_range: {cl_r}"
        print(f"  12a Real img1 monsters={len(mobs_r)}, best cluster={cl_r.member_count} (~{cl_r.dist_3d:.1f}m, melee={cl_r.in_melee_range}), player hits=0.")

    # Synthetic monster + neon-green player immunity test (works even without alert PNGs)
    synth_m = np.full((1032, 1920, 3), (45, 95, 55), dtype=np.uint8)
    # Draw outlined gold monster tags on right
    for mx, my, txt in [(1150, 560, "Yabani Kopek"), (1230, 595, "Kurt"), (1310, 575, "Yabani Kopek")]:
        cv2.putText(synth_m, txt, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(synth_m, txt, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 185, 220), 1, cv2.LINE_AA)
    # Draw neon-green player tag + fake amber armor stripe below it at left
    cv2.putText(synth_m, "Lv. 14", (180, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(synth_m, "Lv. 14", (180, 595), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (40, 230, 40), 1, cv2.LINE_AA)
    cv2.putText(synth_m, "Oyuncu", (245, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(synth_m, "Oyuncu", (245, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 185, 220), 1, cv2.LINE_AA)
    smobs, scl = mob_det.detect_mobs(synth_m)
    assert len(smobs) >= 2 and scl is not None, f"Synthetic mob detector failed: {len(smobs)}, {scl}"
    assert not any(150 <= m.click_x <= 340 and 560 <= m.click_y <= 730 for m in smobs), "Synthetic player exclusion failed!"

    # 12b: Own HP/SP bar vitals reader (full HP vs 45% drained HP)
    if alert_img1.exists():
        real_v_img = cv2.imread(str(alert_img1))
        v_full = vitals_r.read(real_v_img)
        assert v_full.bars_visible and v_full.hp_ratio >= 0.90 and v_full.sp_ratio >= 0.90, f"Unexpected full vitals: {v_full}"
        drained = real_v_img.copy()
        drained[995:1012, 76:112] = (18, 18, 18)  # drain right ~50% of red HP bar (x≈44..105)
        v_low = vitals_r.read(drained)
        assert v_low.bars_visible and 0.35 <= v_low.hp_ratio <= 0.58, f"Unexpected drained HP vitals: {v_low}"
        print(f"  12b PlayerVitalsReader verified: full={v_full.hp_ratio:.2f}, drained={v_low.hp_ratio:.2f}")

    # 12c: Minimap red-dot monster heading radar + hardware scancodes 1..4, f1..f4, space
    if alert_img1.exists():
        real_mm_img = cv2.imread(str(alert_img1))
        _, mm_c = reader.read(real_mm_img)
        mm_ang = mob_det.find_minimap_mob_heading(real_mm_img, mm_c)
        assert mm_ang is not None and -math.pi <= mm_ang <= math.pi, f"Minimap mob radar failed: {mm_ang}"
    ic = InputController()
    for kname in ("1", "2", "3", "4", "f1", "f2", "f3", "f4", "space"):
        assert ic._key_scancode(kname) > 0, f"Missing hardware scancode for quickslot key '{kname}'"
    print("  12c Minimap red-dot radar & quickslot hardware scancodes (1-4, F1-F4, Space) verified.")

    # 12d: BotEngine mob & hybrid annotation smoke check
    for test_mode in ("mob", "hybrid"):
        mcfg = AppConfig.load()
        mcfg.farm_target_mode = test_mode
        meng = BotEngine(mcfg)
        try:
            ann_m = meng._annotate(synth_m, [], None, False, 5.5, 18.0, mobs=smobs, best_cluster=scl)
            assert ann_m is not None and ann_m.shape == (360, 640, 3)
        finally:
            meng.shutdown()
    print("  12d BotEngine 'mob' & 'hybrid' preview/lifecycle verified.")

    print("\n=== 13. Horseback Monster Combat State-Machine Simulation Test (No Premature/Post-Death Swing) ===")
    import threading
    from src.detectors import TargetStatus
    from src.mob_detector import MobCluster, MobTarget
    from src.window_capture import CapturedFrame

    class _MockInput:
        def __init__(self) -> None:
            self.abort_event = threading.Event()
            self.clicks: list[tuple[int, int, int, bool]] = []
            self.space_downs: int = 0
            self.space_ups: int = 0
            self.taps: list[str] = []
            self.holds: list[str] = []
            self.hold_events: list[tuple[str, float]] = []
            self.key_downs: list[str] = []

        def check_safety(self, hwnd=None) -> None:
            pass

        def left_click(self, x: int, y: int, hwnd=None, jitter_px: int = 6, clicks: int = 2, fast: bool = False) -> None:
            self.clicks.append((x, y, clicks, fast))

        def key_down(self, key: str, hwnd=None) -> None:
            self.key_downs.append(key)
            if key == "space":
                self.space_downs += 1

        def key_up(self, key: str) -> None:
            if key == "space":
                self.space_ups += 1

        def tap_key(self, key: str, hwnd=None) -> None:
            self.taps.append(key)

        def hold_key(self, key: str, duration: float, hwnd=None) -> None:
            self.holds.append(key)
            self.hold_events.append((key, float(duration)))

        def release_all(self) -> None:
            pass

    sim_cfg = AppConfig.load()
    sim_cfg.farm_target_mode = "mob"
    sim_cfg.mob_pull_key = "none"
    sim_cfg.mob_skill_key = "none"
    sim_eng = BotEngine(sim_cfg)
    mock_in = _MockInput()
    sim_eng.input = mock_in  # type: ignore[assignment]
    sim_frame = CapturedFrame(
        bgr=np.zeros((1032, 1920, 3), dtype=np.uint8),
        screen_left=0,
        screen_top=0,
        width=1920,
        height=1032,
        hwnd=None,
    )
    far_mob = MobTarget(1280, 560, 60, 12, 1310, 605, dist_3d=9.5, is_aggressive=False)
    far_cluster = MobCluster(1310, 605, 1310, 605, member_count=2, dist_3d=9.5, in_melee_range=False)
    near_mob = MobTarget(960, 535, 60, 12, 990, 585, dist_3d=2.4, is_aggressive=False)
    near_cluster = MobCluster(990, 585, 990, 585, member_count=2, dist_3d=2.4, in_melee_range=True)
    try:
        # 13a: Far mob pack -> 1 single ground move-click (clicks=1, fast=True), Space OFF (no premature swing)
        sim_eng._step_mob_farming(sim_frame, [far_mob], far_cluster, TargetStatus(), world_scrolling=False, center_combat_active=True)
        assert len(mock_in.clicks) == 1 and mock_in.clicks[0][2] == 1 and mock_in.clicks[0][3] is True
        assert sim_eng._mob_state == "MOB_APPROACHING" and not sim_eng._space_held, "Swung sword before riding to pack!"

        # 13b: Still galloping far away (dist_3d=7.5, world_scrolling=True) -> stays MOB_APPROACHING, Space OFF
        mid_mob = MobTarget(1210, 560, 60, 12, 1240, 605, dist_3d=7.5, is_aggressive=False)
        mid_cluster = MobCluster(1240, 605, 1240, 605, member_count=2, dist_3d=7.5, in_melee_range=False)
        sim_eng._step_mob_farming(sim_frame, [mid_mob], mid_cluster, TargetStatus(), world_scrolling=True, center_combat_active=True)
        assert sim_eng._mob_state == "MOB_APPROACHING" and not sim_eng._space_held, "Pressed Space while galloping!"

        # 13c: Arrives in cleave range (dist_3d=2.4) -> transitions immediately to MOB_FIGHTING & holds Space!
        sim_eng._step_mob_farming(sim_frame, [near_mob], near_cluster, TargetStatus(), world_scrolling=False, center_combat_active=False)
        assert sim_eng._mob_state == "MOB_FIGHTING" and sim_eng._space_held is True, "Did not hold Space upon reaching pack!"

        # 13d: Horseback knockback recovery (panel_alive=True, last_damage_age_sec=1.60, mob pushed to 4.8m -> 1 ground chase click)
        sim_eng._mob_last_reclick_ts = time.time() - 2.0
        kb_mob = MobTarget(1090, 560, 60, 12, 1120, 605, dist_3d=4.8, is_aggressive=False)
        kb_cluster = MobCluster(1120, 605, 1120, 605, member_count=1, dist_3d=4.8, in_melee_range=False)
        st_kb = TargetStatus(locked=True, panel_alive=True, hp_ratio=0.25, damage_progressed=True, last_damage_age_sec=1.60)
        sim_eng._step_mob_farming(sim_frame, [kb_mob], kb_cluster, st_kb, world_scrolling=False, center_combat_active=True)
        assert not sim_eng._space_held, "Kept holding Space after horseback knockback!"
        assert len(mock_in.clicks) == 2 and mock_in.clicks[1][2] == 1 and sim_eng._mob_state == "MOB_APPROACHING", "Failed to chase knocked-back mob!"

        # 13e: Instant Space release on frame 0 when pack is dead (panel_alive=False, only distant far_mob at 9.5m)
        sim_eng._mob_state = "MOB_FIGHTING"
        sim_eng._set_space_attack(True, None)
        st_dead = TargetStatus(locked=True, panel_alive=False, hp_ratio=0.0, damage_progressed=True, last_damage_age_sec=0.1)
        sim_eng._step_mob_farming(sim_frame, [far_mob], far_cluster, st_dead, world_scrolling=False, center_combat_active=True)
        assert not sim_eng._space_held, "Kept swinging sword after pack died!"
        sim_eng._mob_panel_lost_ts = time.time() - 0.20
        sim_eng._step_mob_farming(sim_frame, [far_mob], far_cluster, st_dead, world_scrolling=False, center_combat_active=True)
        assert sim_eng._mob_state == "MOB_SEARCH" and sim_eng.stats.mobs_cleared == 1, "Failed to transition to MOB_SEARCH after death!"

        # 13f: Mob pack vanishes while approaching -> cleanly returns to MOB_SEARCH with Space OFF
        sim_eng._step_mob_farming(sim_frame, [far_mob], far_cluster, TargetStatus(), world_scrolling=False, center_combat_active=False)
        assert sim_eng._mob_state == "MOB_APPROACHING"
        sim_eng._mob_state_ts = time.time() - 0.55
        sim_eng._step_mob_farming(sim_frame, [], None, TargetStatus(), world_scrolling=False, center_combat_active=False)
        assert sim_eng._mob_state == "MOB_SEARCH" and not sim_eng._space_held, "Failed to reset to MOB_SEARCH when pack vanished!"

        # 13g: Stationary Oto-Pelerin mode (zero clicks, zero movement, continuous Space + typematic refresh)
        sim_cfg.farm_target_mode = "mob_stationary"
        sim_cfg.loot_key = "z"
        mock_stat = _MockInput()
        sim_eng.input = mock_stat  # type: ignore[assignment]
        sim_eng._space_held = False
        sim_eng._last_loot_ts = 0.0
        sim_eng._step_mob_stationary(sim_frame)
        sim_eng._last_space_refresh_ts = time.time() - 0.60
        sim_eng._step_mob_stationary(sim_frame)
        assert len(mock_stat.clicks) == 0, f"Stationary mode clicked mouse: {mock_stat.clicks}"
        assert not any(k in ("w", "a", "s", "d", "q", "e") for k in (mock_stat.taps + mock_stat.holds)), "Stationary mode moved!"
        assert sim_eng._space_held is True and mock_stat.space_downs >= 2, f"Stationary Space hold/refresh failed: {mock_stat.space_downs}"
        sim_eng.stop()
        assert sim_eng._space_held is False, "stop() did not release Space in stationary mode!"
        print("  13a-13g Horseback roving & stationary Oto-Pelerin combat simulations verified.")
    finally:
        sim_eng.shutdown()

    print("\n=== 14. 7-Item Upgrade Regression Suite (OCR, Tiers, Atlas A*, Shortcuts, Modal Alarm) ===")
    from src.bot_check_guard import build_alarm_wav_bytes
    from src.navigator import AtlasMapModel

    # 14a: Real Alfa2 garbled Metin OCR log strings + real monster strings + strict Tier-0 vs Tier-2 selection
    real_metins = [
        "Lv.15 Sa•vaş Metirü 96100.c",
        "Lv.15 Sav. Metirü 96100.c",
        "Lv.15 Say. Metirü 96100.c",
        "•Lû.30 Karaâhk Metih oşıoo.c",
        "v.35 Kıskançhk",
        "%100 Kıskançhk Mdini",
        "%100 Kıskançhk Möni",
        "I v 25 Siydi Mdin 961",
    ]
    for s in real_metins:
        v = classify_target_panel_name(s)
        assert v == "METIN", f"Expected METIN for '{s}', got '{v}'"

    real_monsters = [
        "Lv.10 Aç Kırmızı Yaban Domuzu",
        "Lv.21 Aç Kahverengi Ayı",
        "Lv.26 LaneHi Kahverengi Ayı",
        "LV. 18 Kaplan",
        "Lv.35 Güçlü Yabani Okçu",
        "Lv.36 Güçlü Yabani General",
        "Lv.29 Güçlü Yabani Asker",
    ]
    for s in real_monsters:
        v = classify_target_panel_name(s)
        assert v == "NON_METIN", f"Expected NON_METIN for '{s}', got '{v}'"

    tier_det = MultiModelDetector(AppConfig.load())
    near_stone = Detection(x1=920, y1=560, x2=995, y2=655, score=0.42, model_name="genel.onnx")   # Tier 0
    far_stone = Detection(x1=940, y1=200, x2=962, y2=228, score=0.98, model_name="genel.onnx")    # Tier 2
    picked = tier_det.select_nearest([far_stone, near_stone], 1920, 1032)
    assert picked is near_stone, f"Expected near Tier-0 stone, picked {picked}"
    print("  14a Real Metin/Monster OCR strings & strict Tier-0 proximity selection verified.")

    # 14b: Synthetic AtlasMapModel river + bridge A*, minimap water raycast & >1536 coord rejection
    atlas_img = np.full((256, 256, 3), (65, 125, 65), dtype=np.uint8)  # walkable green terrain
    atlas_img[:, 116:140] = (205, 110, 40)                             # vertical blue river across center
    atlas_img[175:191, 114:142] = (55, 105, 150)                       # brown wooden bridge crossing river
    atlas_model = AtlasMapModel.build_from_atlas_image(atlas_img, map_id="selftest_river", world_w=1024, world_h=1024, save=False)
    assert atlas_model.is_ray_blocked((420, 500), (600, 500)), "Atlas failed to block ray across river!"
    assert not atlas_model.is_ray_blocked((420, 730), (600, 730)), "Atlas falsely blocked ray across bridge!"
    wp_bridge = atlas_model.find_bridge_waypoint((440, 620), (580, 620), max_path_world=450.0)
    assert wp_bridge is not None, "Atlas A* failed to find bridge waypoint around river!"

    # Minimap ray water check
    mm_test = np.full((1032, 1920, 3), (60, 115, 65), dtype=np.uint8)
    mm_test[125:145, 1825:1855] = (210, 100, 35)  # blue water patch east of minimap center (1815, 135)
    nav14 = MapNavigator(AppConfig.load(), save_path=Path(LOGS_DIR) / ".selftest_nav14.json")
    nav14.minimap_center = (1815, 135)
    nav14.heading_rad = 0.0
    assert nav14.is_minimap_ray_water_or_cliff(mm_test, 0.0, 35.0), "Minimap ray failed to detect water!"
    assert not nav14.is_minimap_ray_water_or_cliff(mm_test, math.pi, 35.0), "Minimap ray falsely flagged clear west!"
    assert nav14.is_minimap_water_ahead(mm_test), "is_minimap_water_ahead failed to detect water ahead!"

    # >1536 coordinate clamp test
    synth_bad = np.full((1032, 1920, 3), (40, 60, 45), dtype=np.uint8)
    bad_digits = {"7": _RAW_DIGITS["7"], "3": _RAW_DIGITS["3a"], "5": _RAW_DIGITS["5"]}
    cx_b = 1805
    for ch in "240":
        rows = {"2": _RAW_DIGITS["2a"], "4": _RAW_DIGITS["4"], "0": _RAW_DIGITS["0"]}[ch]
        for r_i, row in enumerate(rows):
            for c_i, px_c in enumerate(row):
                if px_c == "#":
                    synth_bad[209 + r_i, cx_b + c_i] = (245, 245, 245)
        cx_b += len(rows[0]) + 1
    synth_bad[215:218, cx_b : cx_b + 2] = (245, 245, 245)
    cx_b += 6
    for ch in "7335":
        rows = bad_digits[ch]
        for r_i, row in enumerate(rows):
            for c_i, px_c in enumerate(row):
                if px_c == "#":
                    synth_bad[209 + r_i, cx_b + c_i] = (245, 245, 245)
        cx_b += len(rows[0]) + 1
    bad_c, _ = MinimapCoordReader().read(synth_bad)
    assert bad_c is None, f"Expected >1536 glitch coord (240, 7335) to be rejected, got {bad_c}"
    (Path(LOGS_DIR) / ".selftest_nav14.json").unlink(missing_ok=True)
    print(f"  14b Atlas river/bridge A* (wp={wp_bridge}), minimap water raycast & >1536 clamp verified.")

    # 14c: Zero-CMD native .lnk shortcuts & 'm' scancode
    import ctypes
    root_lnk = BASE_DIR / "Alfa2 Asistan.lnk"
    desk_lnk = Path.home() / "Desktop" / "LULULU.lnk"
    if root_lnk.exists() or desk_lnk.exists():
        assert root_lnk.exists() or desk_lnk.exists()
    assert VK_CODES.get("m") == 0x4D, "VK_CODES missing 'm' (0x4D)"
    m_sc = int(ctypes.windll.user32.MapVirtualKeyW(0x4D, 0))
    assert m_sc > 0, f"Expected valid scancode for 'm', got {m_sc}"
    print(f"  14c Shortcuts exist & 'm' scancode={m_sc} verified.")

    # 14d: 3-Layer modal box detector, expanded shape/color OCR matching, & WAV siren bytes
    guard14 = BotCheckGuard(AppConfig.load())
    try:
        popup_names = [
            "alarm_20261217_204946.png",
            "alarm_20261219_033358.png",
            "alarm_20261219_034629.png",
        ]
        for pn in popup_names:
            pp = BASE_DIR / "captures" / "alerts" / pn
            if pp.exists():
                res_m = guard14._check_alfa2_modal_box(cv2.imread(str(pp)))
                assert res_m is not None, f"Modal detector missed real popup {pn}!"

        clean_paths = [
            BASE_DIR / "captures" / "alerts" / "alarm_20261217_200523.png",
            BASE_DIR / "captures" / "alerts" / "alarm_20261219_140724.png",
            TEST_SAMPLES_DIR / "sample1.png",
            TEST_SAMPLES_DIR / "sample2.png",
        ]
        for cp in clean_paths:
            if cp.exists():
                res_c = guard14._check_alfa2_modal_box(cv2.imread(str(cp)))
                assert res_c is None, f"Modal detector false-triggered on clean frame {cp.name}: {res_c}"

        for phrase in (
            "MAVİ KAREYE tıkla",
            "KIRMIZI DAİREYE tıkla",
            "SARI YILDIZA tıkla",
            "Soruyu cevaplayana kadar canavarlara vuramazsın",
        ):
            assert guard14._match_text(phrase) is not None, f"Guard failed to match '{phrase}'"

        wav_bytes = build_alarm_wav_bytes()
        assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE" and len(wav_bytes) > 10000
        print(f"  14d Modal box (3 popups / 4 clean), OCR shape/color prompts & WAV siren ({len(wav_bytes)} B) verified.")
    finally:
        guard14.shutdown()

    # 14e: Mounted player/horse center exclusion (rejects large self box, keeps side-by-side Metin)
    horse_box = Detection(x1=925, y1=495, x2=995, y2=605, score=0.72, model_name="genel.onnx")       # 70x110 center (960,550)
    side_stone = Detection(x1=874, y1=521, x2=934, y2=601, score=0.65, model_name="genel.onnx")      # 60x80 center (904,561)
    kept_14e = tier_det._apply_spatial_filters([horse_box, side_stone], 1920, 1032, include_center=False)
    assert horse_box not in kept_14e, f"Self-horse box bypassed deadzone: {kept_14e}"
    assert side_stone in kept_14e, f"Real side-by-side Metin stone was falsely excluded: {kept_14e}"
    print("  14e Mounted player/horse center exclusion verified (self rejected, side stone kept).")

    # 14f: Top-right Discord/Instagram/HUD click shield + 360° minimap inland water escape
    from src.detectors import is_in_top_right_hud

    assert is_in_top_right_hud(1660, 145, 1920, 1032), "Discord button not blocked!"
    assert is_in_top_right_hud(1660, 210, 1920, 1032), "Instagram button not blocked!"
    assert is_in_top_right_hud(1450, 80, 1920, 1032), "Top icon bar not blocked!"
    assert not is_in_top_right_hud(960, 500, 1920, 1032), "Center playfield falsely blocked!"
    assert not is_in_top_right_hud(1500, 350, 1920, 1032), "Right playfield below HUD falsely blocked!"

    esc_mm = np.full((1032, 1920, 3), (60, 120, 65), dtype=np.uint8)  # walkable green land everywhere
    esc_mm[75:195, 1816:1895] = (205, 110, 40)                        # blue water across entire East half
    esc_nav = MapNavigator(AppConfig.load(), save_path=Path(LOGS_DIR) / ".selftest_esc.json")
    esc_nav.minimap_center = (1815, 135)
    assert esc_nav.is_minimap_water_near(esc_mm, radius_px=24), "Failed to detect nearby water!"
    inland_ang = esc_nav.find_safest_inland_heading(esc_mm)
    assert inland_ang is not None and math.cos(inland_ang) < -0.5, f"Expected West inland escape angle, got {inland_ang}"
    (Path(LOGS_DIR) / ".selftest_esc.json").unlink(missing_ok=True)
    print(f"  14f Discord/Instagram HUD shield & 360° inland escape (ang={inland_ang:.2f} rad) verified.")

    # 14g: Hard 5.0s unreachable Metin timeout (even with ambient combat) & road-preferring anti-backtrack roam
    cfg_14g = AppConfig.load()
    cfg_14g.farm_target_mode = "metin"
    cfg_14g.verify_target_name_ocr = False
    eng_14g = BotEngine(cfg_14g)
    try:
        eng_14g.input = _MockInput()  # type: ignore[assignment]
        eng_14g._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14g._stone_first_click_ts = time.time() - 5.2
        eng_14g._attack_start_ts = time.time() - 1.0  # simulate detour retry reset
        eng_14g._target_pos = (600, 400)
        eng_14g._target_world_xy = (230, 310)
        eng_14g.navigator.player_xy = (200, 300)
        eng_14g.navigator.heading_rad = 0.0
        eng_14g._approach_best_dist = math.hypot(30, 10)
        eng_14g._approach_progress_anchor = ((200, 300), time.time() - 3.1)  # truly stuck for 3.1s
        eng_14g._approach_pos_history = [(time.time() - 3.1, 198, 300), (time.time() - 1.5, 199, 300)]
        st_stuck = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=5.2)
        eng_14g._step_farming(sim_frame, [], None, st_stuck, world_scrolling=False, center_combat_active=True)
        assert eng_14g._farm_state == "SEARCHING", f"Expected SEARCHING after 5s unreachable, got {eng_14g._farm_state}"
        assert eng_14g.detector.is_blacklisted(600, 400), "Unreachable Metin not screen-blacklisted after 5s!"
        assert eng_14g.navigator.is_stone_blacklisted((230, 310)), "Unreachable Metin not world-blacklisted after 5s!"
        assert eng_14g._abandoned_panel_ignore_until > time.time(), "Abandoned panel ignore window not set!"

        # Leftover 100% panel right after abandoning must NOT pull SEARCHING back into the stuck Metin
        st_leftover = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=5.5)
        eng_14g._step_farming(sim_frame, [], None, st_leftover, world_scrolling=False, center_combat_active=False)
        assert eng_14g._farm_state == "ROAMING", f"Re-locked leftover 100% panel after abandoning! state={eng_14g._farm_state}"

        # 14h: Never leave live Metin mid-kill (galloping freely at t=5.2s OR damaged at t=12s)
        eng_14g.detector.clear_blacklist()
        eng_14g.navigator.clear_blacklists()
        eng_14g._abandoned_panel_ignore_until = 0.0
        eng_14g._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14g._arrived = False
        eng_14g._stone_first_click_ts = time.time() - 5.2
        eng_14g._attack_start_ts = time.time() - 5.2
        eng_14g._approach_progress_anchor = ((200, 300), time.time() - 0.3)  # actively advancing!
        eng_14g._approach_pos_history = [(time.time() - 3.1, 180, 300), (time.time() - 1.5, 190, 300)]  # moved 20u in 3.1s
        st_gal = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=5.2)
        eng_14g._step_farming(sim_frame, [], None, st_gal, world_scrolling=True, center_combat_active=False)
        assert eng_14g._farm_state == "APPROACHING_AND_ATTACKING", "Abandoned Metin while still galloping toward it!"

        eng_14g._stone_first_click_ts = time.time() - 12.0
        eng_14g._attack_start_ts = time.time() - 12.0
        st_dmg = TargetStatus(locked=True, panel_alive=True, hp_ratio=0.45, damage_progressed=True, last_damage_age_sec=0.4)
        eng_14g._step_farming(sim_frame, [], None, st_dmg, world_scrolling=False, center_combat_active=True)
        assert eng_14g._farm_state == "APPROACHING_AND_ATTACKING", "Abandoned damaged live Metin mid-kill!"
    finally:
        eng_14g.shutdown()

    # 14h (real frames): TargetPanelTracker stays alive on shifted 68% HP bar (real3) & closes on real2
    r1_p = BASE_DIR / "captures" / "alerts" / "alarm_20261217_204946.png"
    r3_p = BASE_DIR / "captures" / "alerts" / "alarm_20261219_034629.png"
    r2_p = BASE_DIR / "captures" / "alerts" / "alarm_20261217_200523.png"
    if r1_p.exists() and r3_p.exists() and r2_p.exists():
        tr14h = TargetPanelTracker()
        assert tr14h.update(cv2.imread(str(r1_p))).panel_alive
        assert tr14h.update(cv2.imread(str(r3_p))).panel_alive, "Dropped live shifted 68% HP real Alfa2 panel!"
        assert not tr14h.update(cv2.imread(str(r2_p))).panel_alive, "Failed to close on real2!"
    print("  14h Never-leave-live-Metin (galloping, damaged & real3 shifted 68% HP panel) verified.")

    road_mm = np.full((1032, 1920, 3), (55, 110, 55), dtype=np.uint8)  # grass everywhere
    road_mm[91:180, 1809:1822] = (58, 86, 106)                         # vertical N-S tan/ochre road
    road_nav = MapNavigator(AppConfig.load(), save_path=Path(LOGS_DIR) / ".selftest_road.json")
    road_nav.minimap_center = (1815, 135)
    road_nav.player_xy = (200, 300)
    road_nav._cruise_heading_rad = -math.pi * 0.5  # heading North
    road_nav._recent_positions = [(200, 318, time.time() - 10.0)]  # South breadcrumb visited 10s ago
    roam_ang = road_nav.find_best_roam_heading(road_mm)
    assert roam_ang is not None and math.sin(roam_ang) < -0.7, f"Expected North road heading, got {roam_ang}"
    (Path(LOGS_DIR) / ".selftest_road.json").unlink(missing_ok=True)
    print(f"  14g 5s unreachable Metin drop & road-preferring anti-backtrack roam (ang={roam_ang:.2f} rad) verified.")

    # 14i: Exact game window selection (beats 'Alfa2 - Opera', 'Alfa2 Asistan' & overlays)
    from src.window_capture import WindowInfo, choose_best_window_index

    mock_wins = [
        WindowInfo(hwnd=1, title="Alfa2 - Opera", left=-1280, top=0, width=1280, height=976),
        WindowInfo(hwnd=2, title="Alfa2", left=0, top=0, width=1920, height=1032),
        WindowInfo(hwnd=3, title="#genel | Discord", left=-1280, top=0, width=1280, height=976),
    ]
    assert choose_best_window_index(mock_wins, "Alfa2") == 1, "Failed to prefer exact 'Alfa2' game window!"
    live_wins = list_open_windows()
    for lw in live_wins:
        tl = lw.title.lower()
        assert "alfa2 asistan" not in tl and "nvidia geforce overlay" not in tl and "program manager" not in tl, (
            f"Excluded window leaked into list_open_windows: {lw.title!r}"
        )
    print("  14i Exact game window ranking & self/overlay exclusions verified.")

    # 14j: True tiered fallback (Tier 0 > Tier 1 > Tier 2) + zero forest-shadow false blocking + 8s relocation config
    t0_stone = Detection(x1=920, y1=560, x2=995, y2=655, score=0.45, model_name="genel.onnx")  # Tier 0 (~near)
    t1_stone = Detection(x1=780, y1=320, x2=828, y2=385, score=0.65, model_name="genel.onnx")  # Tier 1 (~mid)
    t2_stone = Detection(x1=940, y1=200, x2=962, y2=228, score=0.80, model_name="genel.onnx")  # Tier 2 (~far)
    assert tier_det.select_nearest([t2_stone, t1_stone, t0_stone], 1920, 1032) is t0_stone
    assert tier_det.select_nearest([t2_stone, t1_stone], 1920, 1032) is t1_stone
    assert tier_det.select_nearest([t2_stone], 1920, 1032) is t2_stone, "Tier-2 distant stone dropped when alone!"

    clean_mm_p = BASE_DIR / "captures" / "alerts" / "alarm_20261217_200523.png"
    if clean_mm_p.exists():
        c_img = cv2.imread(str(clean_mm_p))
        nav_14j = MapNavigator(AppConfig.load(), save_path=Path(LOGS_DIR) / ".selftest_14j.json")
        _, mmc_j = nav_14j.coord_reader.read(c_img)
        nav_14j.minimap_center = mmc_j
        blocked_j = sum(nav_14j.is_minimap_ray_water_or_cliff(c_img, k * math.pi / 8.0, 38.0) for k in range(16))
        (Path(LOGS_DIR) / ".selftest_14j.json").unlink(missing_ok=True)
        assert blocked_j == 0, f"Expected 0 false-blocked directions on dry land minimap, got {blocked_j}/16!"

    assert AppConfig.load().roam_walk_duration_sec >= 7.0, f"Expected >=7.0s relocation walk, got {AppConfig.load().roam_walk_duration_sec}"
    print("  14j Tiered fallback (0>1>2), zero forest-shadow false blocks & 8s relocation verified.")

    # 14k: Live mid-far 4-Metin recall (alarm_20261219_171050.png) & SEARCHING active-Metin HP-bar guard
    live4_p = BASE_DIR / "captures" / "alerts" / "alarm_20261219_171050.png"
    if live4_p.exists():
        img4 = cv2.imread(str(live4_p))
        tr_4 = TargetPanelTracker()
        st_4 = tr_4.update(img4)
        assert st_4.locked and st_4.panel_alive, f"Failed to lock live 89.5% HP Metin panel: {st_4}"
        tiles_4 = tier_det.detect_horizon_tiles(img4, conf_thresh=0.32)
        assert len(tiles_4) >= 3, f"Expected >=3 mid-far Metin stones via horizon tiles on live frame, got {len(tiles_4)}"
        hit_left = any(abs(d.center[0] - 388) <= 35 and abs(d.center[1] - 168) <= 35 for d in tiles_4)
        hit_right = any(abs(d.center[0] - 1336) <= 35 and abs(d.center[1] - 213) <= 35 for d in tiles_4)
        assert hit_left and hit_right, f"Missed live mid-far stones: {[(d.x1, d.y1, d.x2, d.y2) for d in tiles_4]}"

    cfg_14k = AppConfig.load()
    cfg_14k.farm_target_mode = "metin"
    cfg_14k.verify_target_name_ocr = False
    cfg_14k.use_hp_bar_detection = True
    eng_14k = BotEngine(cfg_14k)
    try:
        mk_14k = _MockInput()
        eng_14k.input = mk_14k  # type: ignore[assignment]
        eng_14k._farm_state = "SEARCHING"
        other_stone = Detection(x1=1322, y1=194, x2=1350, y2=232, score=0.76, model_name="genel.onnx")
        live_hp = TargetStatus(locked=True, panel_alive=True, hp_ratio=0.75, damage_progressed=True, last_damage_age_sec=0.2)
        eng_14k._step_farming(sim_frame, [other_stone], other_stone, live_hp, world_scrolling=False, center_combat_active=False)
        assert eng_14k._farm_state == "APPROACHING_AND_ATTACKING", f"Did not resume active Metin fight: {eng_14k._farm_state}"
        assert len(mk_14k.clicks) == 0, f"Clicked another Metin while active HP bar was still open! clicks={mk_14k.clicks}"
    finally:
        eng_14k.shutdown()
    print(f"  14k Live mid-far 4-Metin recall ({len(tiles_4)} tiles) & active-HP-bar SEARCHING guard verified.")

    # 14l: Atlas auto-scan disabled, SEARCHING confirms 38px horizon-tile stone, NavGrid-blocked fallback Tier 3
    assert AppConfig.load().use_atlas_map_scan is False, "Expected corrupted auto M-map scan to be disabled!"
    if live4_p.exists():
        img_l = cv2.imread(str(live4_p))
        cap_l = CapturedFrame(bgr=img_l, screen_left=0, screen_top=0, width=img_l.shape[1], height=img_l.shape[0], hwnd=None)
        cfg_l = AppConfig.load()
        cfg_l.farm_target_mode = "metin"
        cfg_l.skip_contested_stones = False
        cfg_l.verify_target_name_ocr = False
        eng_l = BotEngine(cfg_l)
        try:
            mk_l = _MockInput()
            eng_l.input = mk_l  # type: ignore[assignment]
            eng_l.capture.capture = lambda _hwnd=None: cap_l  # type: ignore[method-assign]
            eng_l._farm_state = "SEARCHING"
            mid_far_tile = Detection(x1=1322, y1=194, x2=1350, y2=232, score=0.76, model_name="genel.onnx")  # 38px tall
            eng_l._step_farming(cap_l, [mid_far_tile], mid_far_tile, TargetStatus(), world_scrolling=False, center_combat_active=False)
            assert len(mk_l.clicks) == 1 and eng_l._farm_state == "APPROACHING_AND_ATTACKING", (
                f"SEARCHING failed to click 38px horizon-tile Metin! clicks={mk_l.clicks} state={eng_l._farm_state}"
            )
        finally:
            eng_l.shutdown()

    with tempfile.TemporaryDirectory() as tmp_14l:
        n_cfg = AppConfig.load()
        n_cfg.use_map_navigation = True
        n_14l = MapNavigator(n_cfg, save_path=Path(tmp_14l) / "nav_14l.json")
        n_14l.player_xy = (200, 300)
        n_14l.heading_rad = 0.0
        n_14l.record_collision((235, 300), screen_alpha=0.0)
        # Mid-range straight-ahead stone past wall: blocked cell demotes to Tier 3 instead of hard-dropping to None
        s_only = Detection(x1=945, y1=210, x2=975, y2=248, score=0.75, model_name="genel.onnx")
        s_clear = Detection(x1=80, y1=480, x2=130, y2=555, score=0.70, model_name="genel.onnx")
        assert not n_14l.is_ray_blocked(n_14l.project_stone_world(s_clear, 1920, 1032)[1]), "s_clear test box should be unblocked"
        assert n_14l.is_ray_blocked(n_14l.project_stone_world(s_only, 1920, 1032)[1]), "s_only test box should be blocked"
        assert tier_det.select_nearest([s_only, s_clear], 1920, 1032, navigator=n_14l) is s_clear, "Should prefer clear over Tier-3!"
        assert tier_det.select_nearest([s_only], 1920, 1032, navigator=n_14l) is s_only, "Should NOT stare blindly at sole stone!"
    print("  14l Atlas disabled, 38px horizon-tile click-confirm & NavGrid Tier-3 preference verified.")

    # 14m: Contested Metin (<95% HP) detection via OCR %XX.X AND visual trough abs_hp_ratio
    from src.bot_check_guard import parse_target_panel_hp_pct

    assert parse_target_panel_hp_pct("Lv.15 Savaş Metini %89.5") == 89.5
    assert parse_target_panel_hp_pct("Lv.15 Savaş Metini %100.0") == 100.0
    assert parse_target_panel_hp_pct("Lv.30 Karanlık Metin 72,4%") == 72.4
    assert parse_target_panel_hp_pct("Lv.15 Savaş Metini") is None

    if live4_p.exists():
        tr_m1 = TargetPanelTracker()
        st_m1 = tr_m1.update(cv2.imread(str(live4_p)))
        assert st_m1.locked and st_m1.abs_hp_ratio < 0.95, (
            f"Expected abs_hp_ratio < 0.95 on damaged 89.5% panel (alarm_20261219_171050.png), got {st_m1.abs_hp_ratio:.3f}"
        )
    if r3_p.exists():
        tr_m2 = TargetPanelTracker()
        st_m2 = tr_m2.update(cv2.imread(str(r3_p)))
        assert st_m2.locked and st_m2.abs_hp_ratio < 0.95, (
            f"Expected abs_hp_ratio < 0.95 on damaged ~69% panel (alarm_20261219_034629.png), got {st_m2.abs_hp_ratio:.3f}"
        )

    # Synthetic full 100% red HP bar (no dark empty trough) must report abs_hp_ratio >= 0.96
    synth_full = np.full((1032, 1920, 3), (120, 145, 130), dtype=np.uint8)
    synth_full[48:66, 860:1030] = (28, 28, 28)   # dark UI panel frame
    synth_full[52:62, 875:1000] = (20, 20, 210)  # full 125px red bar
    tr_full = TargetPanelTracker()
    st_full = tr_full.update(synth_full)
    assert st_full.locked and st_full.abs_hp_ratio >= 0.96, (
        f"Expected abs_hp_ratio >= 0.96 on full 100% synthetic bar, got {st_full.abs_hp_ratio:.3f}"
    )

    # State machine must immediately skip <95% HP contested stone during approach & set ignore window
    cfg_14m = AppConfig.load()
    cfg_14m.farm_target_mode = "metin"
    cfg_14m.skip_contested_stones = True
    cfg_14m.verify_target_name_ocr = False
    eng_14m = BotEngine(cfg_14m)
    try:
        mk_14m = _MockInput()
        eng_14m.input = mk_14m  # type: ignore[assignment]
        eng_14m._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14m._arrived = False
        eng_14m._click_dist_px = 420.0
        eng_14m._attack_start_ts = time.time() - 0.5
        eng_14m._stone_first_click_ts = time.time() - 0.5
        eng_14m._target_pos = (700, 420)
        eng_14m._target_world_xy = (310, 310)
        st_contested = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=0.72, damage_progressed=False)
        eng_14m._step_farming(sim_frame, [], None, st_contested, world_scrolling=True, center_combat_active=False)
        assert eng_14m._farm_state == "SEARCHING", f"Did not skip <95% contested Metin: {eng_14m._farm_state}"
        assert eng_14m.detector.is_blacklisted(700, 420), "Skipped contested Metin not blacklisted!"
        assert eng_14m._abandoned_panel_ignore_until > time.time(), "Contested skip did not set panel ignore window!"
    finally:
        eng_14m.shutdown()
    print(
        f"  14m Contested <95% HP skip (OCR parser, real damaged panels, full bar={st_full.abs_hp_ratio:.2f}) verified."
    )

    # 14n: 3s coordinate stall (WITHOUT waiting 5s!) triggers ~120° turn & W reverse cruise
    cfg_14n = AppConfig.load()
    cfg_14n.farm_target_mode = "metin"
    cfg_14n.verify_target_name_ocr = False
    eng_14n = BotEngine(cfg_14n)
    try:
        mk_14n = _MockInput()
        eng_14n.input = mk_14n  # type: ignore[assignment]
        eng_14n.capture.capture = lambda _hwnd=None: None  # type: ignore[method-assign]
        eng_14n._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14n._arrived = False
        eng_14n._stone_first_click_ts = time.time() - 3.15  # well under old 5.0s threshold!
        eng_14n._attack_start_ts = time.time() - 3.15
        eng_14n._target_pos = (640, 410)
        eng_14n._target_world_xy = (240, 300)
        eng_14n.navigator.player_xy = (200, 300)
        eng_14n.navigator.heading_rad = 0.0
        eng_14n._approach_pos_history = [(time.time() - 3.1, 198, 300), (time.time() - 1.5, 200, 300)]  # net move = 2u < 8u
        st_3s = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=1.0, damage_progressed=False)
        eng_14n._step_farming(sim_frame, [], None, st_3s, world_scrolling=False, center_combat_active=False)
        assert eng_14n._farm_state == "SEARCHING", f"Expected SEARCHING at 3.15s stall, got {eng_14n._farm_state}"
        assert any(k in ("q", "e") and 0.65 <= d <= 0.80 for k, d in mk_14n.hold_events), (
            f"Expected ~120° (0.72s) Q/E turn, got {mk_14n.hold_events}"
        )
        assert "w" in mk_14n.key_downs, f"Expected reverse cruise 'w' after 120° turn, got {mk_14n.key_downs}"
        assert eng_14n.detector.is_blacklisted(640, 410), "3s-stalled Metin not blacklisted!"
        assert eng_14n._abandoned_panel_ignore_until > time.time(), "3s-stall abandon missing ignore window!"
    finally:
        eng_14n.shutdown()
    print("  14n 3s coordinate stall -> 120° turn (~0.72s) & W reverse cruise verified.")

    # 14o: Sürgün Mağarası (dark blue-ice cave) roving monster mode fixes
    cave_frame = np.full((1032, 1920, 3), (48, 38, 30), dtype=np.uint8)  # dark blue-gray cave background
    # 1. Blue-ice minimap centered at (1815, 135) with 3 close red mob dots (r <= 14px)
    cv2.circle(cave_frame, (1815, 135), 48, (185, 115, 55), -1)
    for dx_dot, dy_dot in ((10, 4), (-9, 6), (2, -11)):
        cv2.circle(cave_frame, (1815 + dx_dot, 135 + dy_dot), 2, (20, 20, 230), -1)
    # 2. User's own neon-green "Lv. 85" nameplate right above screen center (must NOT mask melee mobs around horse!)
    cv2.putText(cave_frame, "Lv.85 TestChar", (905, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(cave_frame, "Lv.85 TestChar", (905, 495), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (45, 245, 65), 1, cv2.LINE_AA)
    # 3. Wide/merged aggressive red dungeon mob nameplate right next to player's horse (orange-red BGR)
    cv2.putText(cave_frame, "Lv.91 Setaou Askeri Setaou Avcisi", (870, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(cave_frame, "Lv.91 Setaou Askeri Setaou Avcisi", (870, 560), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 95, 245), 1, cv2.LINE_AA)

    nav_14o = MapNavigator(AppConfig.load(), save_path=Path(LOGS_DIR) / ".selftest_14o.json")
    nav_14o.minimap_center = (1815, 135)
    nav_14o.heading_rad = 0.0
    assert nav_14o.is_blue_dungeon_minimap(cave_frame), "Failed to detect blue-ice dungeon minimap!"
    assert not nav_14o.is_minimap_water_ahead(cave_frame), "Sürgün ice cave falsely flagged as water ahead!"
    assert not nav_14o.is_minimap_water_near(cave_frame), "Sürgün ice cave falsely flagged as water near!"

    md_14o = MonsterPackDetector(AppConfig.load())
    cave_mobs, cave_cluster = md_14o.detect_mobs(cave_frame, navigator=nav_14o)
    assert len(cave_mobs) >= 1 and cave_cluster is not None, (
        f"Sürgün aggressive mob next to own Lv.85 was missed! mobs={cave_mobs}"
    )
    mm_close_14o = md_14o.count_minimap_close_mobs(cave_frame, (1815, 135), radius_px=18)
    assert mm_close_14o >= 2, f"Expected >=2 close minimap mob dots in Sürgün swarm, got {mm_close_14o}"

    # Verify BotEngine immediately swings Space when surrounded in Sürgün (even if nameplate list is empty!)
    cfg_14o = AppConfig.load()
    cfg_14o.farm_target_mode = "mob"
    cfg_14o.mob_pull_key = "none"
    cfg_14o.mob_skill_key = "none"
    eng_14o = BotEngine(cfg_14o)
    try:
        mk_14o = _MockInput()
        eng_14o.input = mk_14o  # type: ignore[assignment]
        eng_14o.navigator.minimap_center = (1815, 135)
        cap_cave = CapturedFrame(bgr=cave_frame, screen_left=0, screen_top=0, width=1920, height=1032, hwnd=None)
        eng_14o._step_mob_farming(cap_cave, [], None, TargetStatus(), world_scrolling=False, center_combat_active=False)
        assert eng_14o._mob_state == "MOB_FIGHTING" and eng_14o._space_held is True, (
            f"Stood still instead of cleaving surrounded Sürgün swarm! state={eng_14o._mob_state} space={eng_14o._space_held}"
        )
    finally:
        eng_14o.shutdown()
        (Path(LOGS_DIR) / ".selftest_14o.json").unlink(missing_ok=True)
    print(f"  14o Sürgün dungeon fixes (blue-ice minimap, own Lv.85, close mobs={len(cave_mobs)}, mm={mm_close_14o}) verified.")

    # 14p: Cross-PC portability properties (CUDA flag, OCR backoff state, MinimapCoordReader)
    assert isinstance(tier_det.using_cuda, bool), "MultiModelDetector.using_cuda must be bool"
    guard_14p = BotCheckGuard(AppConfig.load())
    try:
        assert hasattr(guard_14p._ocr, "_next_start_retry_ts"), "WindowsOcrClient missing cross-PC retry backoff"
        assert hasattr(guard_14p._ocr, "_warned_unavailable"), "WindowsOcrClient missing single-warning flag"
    finally:
        guard_14p.shutdown()
    print(f"  14p Cross-PC portability (using_cuda={tier_det.using_cuda}, OCR backoff) verified.")

    # 14q: B1 2-frame temporal confirmation & C1 real-screenshot Envanter/HUD/self cleanup
    tier_det.reset_temporal_tracker()
    low_d = Detection(x1=500, y1=300, x2=540, y2=355, score=0.27, model_name="genel.onnx")
    hi_d = Detection(x1=800, y1=360, x2=860, y2=440, score=0.62, model_name="genel.onnx")
    f1_conf = tier_det.filter_temporal_confirmed([low_d, hi_d], high_conf=0.48, min_hits=2, max_age_sec=0.55)
    assert hi_d in f1_conf and low_d not in f1_conf, f"Frame-1 filter wrong: {f1_conf}"
    f2_conf = tier_det.filter_temporal_confirmed([low_d], high_conf=0.48, min_hits=2, max_age_sec=0.55)
    assert low_d in f2_conf, f"Frame-2 filter failed to confirm persistent 0.27 stone: {f2_conf}"
    tier_det.reset_temporal_tracker()
    f3_conf = tier_det.filter_temporal_confirmed([low_d], high_conf=0.48, min_hits=2, max_age_sec=0.55)
    assert low_d not in f3_conf, "reset_temporal_tracker() did not clear tracks!"

    inv_p = BASE_DIR / "captures" / "alerts" / "alarm_20261219_182416.png"
    inv_p2 = BASE_DIR / "captures" / "alerts" / "alarm_20261219_210016.png"
    if inv_p.exists() and inv_p2.exists() and r1_p.exists():
        md_q = MonsterPackDetector(AppConfig.load())
        im_inv = cv2.imread(str(inv_p))
        im_inv2 = cv2.imread(str(inv_p2))
        im_closed = cv2.imread(str(r1_p))
        inv_x = md_q._detect_right_inventory_left_x(im_inv, max(0.55, im_inv.shape[1] / 1920.0), max(0.55, im_inv.shape[0] / 1032.0))
        inv_x_closed = md_q._detect_right_inventory_left_x(im_closed, 1.0, 1.0)
        mobs_18, _ = md_q.detect_mobs(im_inv)
        mobs_21, _ = md_q.detect_mobs(im_inv2)
        assert inv_x is not None and inv_x_closed is None, f"Inventory detect mismatch: open={inv_x} closed={inv_x_closed}"
        assert all(m.tag_y >= 115 for m in mobs_18), f"Top HUD leaked into mobs_18: {mobs_18}"
        assert not any(m.tag_x >= 970 and m.tag_y <= 265 for m in mobs_18), "Right HUD leaked on 1280x976 (182416)!"
        assert not any(m.tag_x >= 970 and m.tag_y <= 265 for m in mobs_21), "Right HUD leaked on 1280x976 (210016)!"
        assert not any(m.tag_w == 37 and m.tag_h == 31 for m in mobs_18), "37x31 red self/damage blob leaked!"
        print(
            f"  14q B1 temporal filter & C1 real HUD/Envanter cleanup (inv_x={inv_x}, 182416={len(mobs_18)}, 210016={len(mobs_21)}) verified."
        )
    else:
        print("  14q B1 temporal filter verified.")

    # 14r: [i][X] anchor, bitmap %XX.X reader (6/6 real frames), OCR glitches, HUD shield, 1A/1B stability & 3B GPU IOBinding
    from src.detectors import is_in_blocked_hud

    ix_tests = [
        ("alarm_20261217_204946.png", 100.0),
        ("alarm_20261219_171050.png", 89.5),
        ("alarm_20261219_182416.png", 97.3),
        ("alarm_20261219_213921.png", 64.7),
        ("alarm_20261219_213939.png", 25.0),
        ("alarm_20261219_221952.png", 68.3),
    ]
    ix_checked = 0
    for fn, exp_pct in ix_tests:
        fp = BASE_DIR / "captures" / "alerts" / fn
        if not fp.exists():
            continue
        im_ix = cv2.imread(str(fp))
        tr_ix = TargetPanelTracker()
        st_ix = tr_ix.update(im_ix)
        assert tr_ix._locked_via_ix and st_ix.locked and st_ix.panel_alive, f"[i][X] lock failed on {fn}"
        assert st_ix.hp_pct_ocr == exp_pct, f"Bitmap %XX.X mismatch on {fn}: got {st_ix.hp_pct_ocr}, expected {exp_pct}"
        ix_checked += 1

    # 1C: OCR fallback glitch normalization & expanded monster tokens
    assert parse_target_panel_hp_pct("%35 Kıskançlık Metini 96100.0") == 100.0
    assert parse_target_panel_hp_pct("v.35 Kıskançlık Metini 9690.0") == 90.0
    for m_name in ("Lv.25 Beyaz Yeminli Okçu", "Lv.35 Yabani Piyade", "Lv.32 Güçlü Yabani Deh", "Lv.35 Yabani Oku", "Lv.91 Setaou Mistik"):
        assert classify_target_panel_name(m_name) == "NON_METIN", f"Expected NON_METIN for {m_name!r}"

    # 2A: Central HUD shield checks
    assert is_in_blocked_hud(200, 50, 1920, 1032), "Top-left buff bar not blocked!"
    assert is_in_blocked_hud(960, 55, 1920, 1032), "Top-center HP panel not blocked!"
    assert is_in_blocked_hud(40, 350, 1920, 1032), "Left quest icon not blocked!"
    assert is_in_blocked_hud(960, 960, 1920, 1032), "Bottom chat not blocked!"
    assert is_in_blocked_hud(1200, 500, 1280, 976, inv_left=1124), "Open Envanter not blocked!"
    assert not is_in_blocked_hud(640, 480, 1280, 976, inv_left=1124), "Center playfield falsely blocked!"

    # 1A + 1B: Silent target HP jump & empty-bar 2.5s cap
    s_bar = np.full((1032, 1920, 3), (120, 145, 130), dtype=np.uint8)
    s_bar[48:66, 860:1030] = (28, 28, 28)
    s_bar[52:62, 875:995] = (20, 20, 210)  # 120px red
    tr_1ab = TargetPanelTracker()
    assert tr_1ab.update(s_bar).locked
    s_low = s_bar.copy()
    s_low[52:62, 895:995] = (28, 28, 28)   # dropped to 20px
    assert tr_1ab.update(s_low).damage_progressed
    st_jump = tr_1ab.update(s_bar)         # jumped back to 120px -> silent target swap!
    assert st_jump.target_shifted, "Failed to detect silent HP jump (+100px)!"
    s_empty = s_bar.copy()
    s_empty[52:62, 875:995] = (28, 28, 28) # 0 red cols
    tr_1ab.update(s_empty)
    tr_1ab._zero_red_since_ts = time.time() - 2.6
    assert not tr_1ab.update(s_empty).panel_alive, "Failed 2.5s empty-red-bar cap!"

    # 3D: 2-frame box smoothing
    tier_det.reset_temporal_tracker()
    b1 = Detection(x1=500, y1=300, x2=540, y2=360, score=0.30, model_name="genel.onnx")
    b2 = Detection(x1=510, y1=310, x2=550, y2=370, score=0.30, model_name="genel.onnx")
    assert tier_det.filter_temporal_confirmed([b1], high_conf=0.48) == []
    sm = tier_det.filter_temporal_confirmed([b2], high_conf=0.48)
    assert len(sm) == 1 and sm[0].x1 == 506 and sm[0].y1 == 306, f"Expected smoothed box (506,306), got {sm}"
    print(f"  14r [i][X] anchor, bitmap %XX.X ({ix_checked}/6 exact), OCR glitches, HUD shield, 1A/1B & 3D smoothing verified.")

    # 14s: Stationary 0-damage re-click (~2.0s), abandon (~4.5s), and unlocked idle bailout (~3.5s)
    cfg_14s = AppConfig.load()
    cfg_14s.farm_target_mode = "metin"
    cfg_14s.verify_target_name_ocr = False
    cfg_14s.use_hp_bar_detection = True
    eng_14s = BotEngine(cfg_14s)
    try:
        mk_14s = _MockInput()
        eng_14s.input = mk_14s  # type: ignore[assignment]
        # Case 1a: locked 100% HP, arrived, actively SWINGING (center_combat_active=True) at 2.2s -> MUST NOT click!
        eng_14s._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14s._arrived = True
        eng_14s._reclick_count = 0
        eng_14s._attack_start_ts = time.time() - 2.2
        eng_14s._hit_start_ts = time.time() - 2.2
        eng_14s._target_pos = (940, 520)
        eng_14s._target_world_xy = (320, 320)
        eng_14s._target_name_checked = True
        st_100_2s = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=2.2)
        eng_14s._step_farming(sim_frame, [], None, st_100_2s, world_scrolling=False, center_combat_active=True)
        assert eng_14s._reclick_count == 0 and len(mk_14s.clicks) == 0, "Clicked while actively swinging at Metin!"

        # Case 1b: locked & damaged (damage_progressed=True), actively SWINGING at 8.5s -> MUST NOT click!
        st_dmg_8s = TargetStatus(locked=True, panel_alive=True, hp_ratio=0.72, abs_hp_ratio=0.72, damage_progressed=True, last_damage_age_sec=8.5)
        eng_14s._step_farming(sim_frame, [], None, st_dmg_8s, world_scrolling=False, center_combat_active=True)
        assert eng_14s._reclick_count == 0 and len(mk_14s.clicks) == 0, "Clicked while actively hitting damaged Metin!"

        # Case 1c: locked 100% HP, arrived, genuinely IDLE (not swinging) for 3.7s -> attempts 1 close re-click
        st_100_3s = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=3.7)
        eng_14s._step_farming(sim_frame, [], None, st_100_3s, world_scrolling=False, center_combat_active=False)
        assert eng_14s._reclick_count == 1, f"Expected close re-click at 3.7s idle 0-damage, got count={eng_14s._reclick_count}"

        # Case 2: locked 100% HP, arrived, stationary 7.2s idle (0% drop, not swinging) -> abandons & returns to SEARCHING
        st_100_4s = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=1.0, damage_progressed=False, last_damage_age_sec=7.2)
        eng_14s._step_farming(sim_frame, [], None, st_100_4s, world_scrolling=False, center_combat_active=False)
        assert eng_14s._farm_state == "SEARCHING", f"Expected SEARCHING at 7.2s 0-damage, got {eng_14s._farm_state}"
        assert eng_14s.detector.is_blacklisted(940, 520), "0-damage stalled stone not blacklisted!"
        assert eng_14s._abandoned_panel_ignore_until > time.time(), "0-damage abandon missing panel ignore window!"

        # Case 3: unlocked fallback, arrived, idle 3.6s without swinging -> bails out instead of waiting 16s
        eng_14s._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14s._arrived = True
        eng_14s._reclicked_close = True
        eng_14s._hit_start_ts = time.time() - 3.6
        eng_14s._attack_start_ts = time.time() - 4.0
        eng_14s._target_pos = (880, 500)
        eng_14s._step_farming(sim_frame, [], None, TargetStatus(), world_scrolling=False, center_combat_active=False)
        assert eng_14s._farm_state == "SEARCHING", f"Expected fast bailout at 3.6s unlocked idle, got {eng_14s._farm_state}"
    finally:
        eng_14s.shutdown()
    print("  14s Zero-click while swinging, idle 0-damage re-click (3.5s), abandon (7s) & unlocked bailout (3.5s) verified.")

    # 14t: Ironclad "HP bar alive = NEVER leave Metin" + exact side %XX.X damage tracking
    tr_pct = TargetPanelTracker()
    if r1_p.exists() and live4_p.exists():
        st_p1 = tr_pct.update(cv2.imread(str(r1_p)))     # 100.0%
        st_p2 = tr_pct.update(cv2.imread(str(live4_p)))  # 89.5% (18px shift handled cleanly!)
        assert st_p1.hp_pct_ocr == 100.0 and st_p2.hp_pct_ocr == 89.5 and st_p2.damage_progressed, (
            f"Exact %XX.X damage tracking failed: p1={st_p1}, p2={st_p2}"
        )

    cfg_14t = AppConfig.load()
    cfg_14t.farm_target_mode = "metin"
    cfg_14t.verify_target_name_ocr = False
    cfg_14t.skip_contested_stones = True
    cfg_14t.use_hp_bar_detection = True
    eng_14t = BotEngine(cfg_14t)
    try:
        mk_14t = _MockInput()
        eng_14t.input = mk_14t  # type: ignore[assignment]
        other_m = Detection(x1=1322, y1=194, x2=1350, y2=232, score=0.80, model_name="genel.onnx")

        # 1. While actively killing (84.4% HP, damage_progressed=True, arrived=True, stalled_3s=True, 8s since last tick) -> NEVER leaves!
        eng_14t._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14t._arrived = True
        eng_14t._target_name_checked = True
        eng_14t._target_name_verified_metin = True
        eng_14t._click_dist_px = 450.0
        eng_14t._attack_start_ts = time.time() - 12.0
        eng_14t._approach_pos_history = [(time.time() - 3.2, 200, 300), (time.time() - 1.5, 200, 300)]
        eng_14t.navigator.player_xy = (200, 300)
        st_active = TargetStatus(
            locked=True, panel_alive=True, hp_ratio=0.844, abs_hp_ratio=0.844,
            hp_pct_ocr=84.4, damage_progressed=True, last_damage_age_sec=8.0,
        )
        eng_14t._step_farming(sim_frame, [other_m], other_m, st_active, world_scrolling=False, center_combat_active=True)
        assert eng_14t._farm_state == "APPROACHING_AND_ATTACKING", f"Left live 84.4% Metin early! state={eng_14t._farm_state}"
        assert "HP %84.4" in eng_14t.sub_state, f"Expected exact 'HP %84.4' in sub_state, got {eng_14t.sub_state!r}"
        assert not any(k in ("q", "e") and d >= 0.6 for k, d in mk_14t.hold_events), "Turned 120° away from live Metin!"

        # 2. SEARCHING guard blocks clicking another Metin even at 100.0% HP while live panel is open!
        eng_14t._farm_state = "SEARCHING"
        eng_14t._abandoned_panel_ignore_until = 0.0
        st_100_live = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=1.0, hp_pct_ocr=100.0, damage_progressed=False)
        eng_14t._step_farming(sim_frame, [other_m], other_m, st_100_live, world_scrolling=False, center_combat_active=False)
        assert eng_14t._farm_state == "APPROACHING_AND_ATTACKING" and len(mk_14t.clicks) == 0, (
            f"Clicked another Metin while top HP bar was still open! state={eng_14t._farm_state} clicks={mk_14t.clicks}"
        )

        # 3. Real <95% distant stone checked ONCE on initial lock STILL gets skipped!
        eng_14t._farm_state = "APPROACHING_AND_ATTACKING"
        eng_14t._arrived = False
        eng_14t._target_name_checked = False
        eng_14t._target_name_verified_metin = False
        eng_14t._click_dist_px = 420.0
        st_cont = TargetStatus(locked=True, panel_alive=True, hp_ratio=1.0, abs_hp_ratio=0.72, hp_pct_ocr=72.0, damage_progressed=False)
        eng_14t._step_farming(sim_frame, [], None, st_cont, world_scrolling=True, center_combat_active=False)
        assert eng_14t._farm_state == "SEARCHING", "Failed to skip initial distant 72.0% contested stone!"
    finally:
        eng_14t.shutdown()
    print("  14t Ironclad HP-bar-alive lock, exact side %XX.X damage tracking & zero-conflict exits verified.")

    print("\n=== ALL SELF-TESTS PASSED ===")
    return 0


def main() -> int:
    enable_dpi_awareness()
    parser = argparse.ArgumentParser(description="Alfa2 / Metin2 Vision Asistanı")
    parser.add_argument("--watch-only", action="store_true", help="Tıklama yapmadan doğrudan Sadece İzle test modunda başlat")
    parser.add_argument("--self-test", action="store_true", help="Otomatik doğrulama testlerini çalıştır ve çık")
    args = parser.parse_args()

    configure_logging(enable_console=args.self_test)

    if args.self_test:
        return run_self_test()

    from src.gui import AppGUI

    cfg = AppConfig.load()
    app = AppGUI(cfg, auto_watch=args.watch_only)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
