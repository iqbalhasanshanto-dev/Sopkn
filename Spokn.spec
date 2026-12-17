# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build specification for Spokn standalone macOS .app bundle.

Packages dictate.py, PySide6, mlx, mlx-whisper (including mlx.metallib and
tokenizer assets), sounddevice/PortAudio, and pynput into a self-contained
Spokn.app that has zero runtime dependency on the source repository.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config

datas: list[tuple[str, str]] = [
    (str(ROOT / "logo.png"), "."),
    (str(ROOT / "assets" / "app-icon.png"), "assets"),
]
if (ROOT / "corrections.json").exists():
    datas.append((str(ROOT / "corrections.json"), "."))

binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    "pynput.keyboard._darwin",
    "pynput.mouse._darwin",
    "AppKit",
    "ApplicationServices",
    "Foundation",
    "Quartz",
    "CoreFoundation",
    "objc",
    "tiktoken_ext",
    "tiktoken_ext.openai_public",
    "mlx.core",
    "mlx.nn",
    "mlx.utils",
    "mlx._reprlib_fix",
    "mlx.__array_api_info",
    "scipy.signal",
    "sounddevice",
    "huggingface_hub",
]

# Collect mlx files directly from disk without importing mlx.core
# (importing mlx.core initializes Metal, which fails in headless/sandboxed builds).
mlx_spec = importlib.util.find_spec("mlx")
if mlx_spec and mlx_spec.submodule_search_locations:
    mlx_root = Path(list(mlx_spec.submodule_search_locations)[0])
    for path in mlx_root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(mlx_root)
        # Skip C++ headers, CMake files, type stubs, and pycache
        if rel.parts[0] in ("include", "share", "__pycache__") or "cmake" in rel.parts:
            continue
        if path.suffix in (".pyi", ".pyc"):
            continue
        dest_dir = str(Path("mlx") / rel.parent)
        if path.suffix in (".so", ".dylib"):
            binaries.append((str(path), dest_dir))
        else:
            datas.append((str(path), dest_dir))

# Collect mlx_whisper assets (tiktoken files & mel_filters.npz) without importing mlx.core
mlx_whisper_spec = importlib.util.find_spec("mlx_whisper")
if mlx_whisper_spec and mlx_whisper_spec.submodule_search_locations:
    mw_root = Path(list(mlx_whisper_spec.submodule_search_locations)[0])
    mw_assets = mw_root / "assets"
    if mw_assets.exists():
        for asset in mw_assets.iterdir():
            if asset.is_file():
                datas.append((str(asset), "mlx_whisper/assets"))

# Collect PortAudio binaries from _sounddevice_data
sd_datas, sd_binaries, sd_hidden = collect_all("_sounddevice_data")
datas += sd_datas
binaries += sd_binaries
hiddenimports += sd_hidden

# Collect certifi CA bundle for Hugging Face model downloads & HTTPS requests
datas += collect_data_files("certifi")

# Collect pynput macOS backend submodules
hiddenimports += collect_submodules("pynput")

# Collect parakeet_mlx submodules and data files without importing mlx.core
if importlib.util.find_spec("parakeet_mlx") is not None:
    hiddenimports += collect_submodules("parakeet_mlx")
    datas += collect_data_files("parakeet_mlx")

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "sympy",
    "mlx_whisper.torch_whisper",
    "tkinter",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
]

a = Analysis(
    [str(ROOT / "dictate.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Spokn",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Spokn",
)

icon_path = ROOT / "assets" / "Spokn.icns"

app = BUNDLE(
    coll,
    name=f"{config.APP_NAME}.app",
    icon=str(icon_path) if icon_path.exists() else None,
    bundle_identifier=config.BUNDLE_ID,
    info_plist={
        "CFBundleName": config.APP_NAME,
        "CFBundleDisplayName": config.APP_NAME,
        "CFBundleIdentifier": config.BUNDLE_ID,
        "CFBundleVersion": config.APP_VERSION,
        "CFBundleShortVersionString": config.APP_VERSION,
        "CFBundlePackageType": "APPL",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "Spokn needs microphone access for offline local speech-to-text dictation."
        ),
        "NSAppleEventsUsageDescription": (
            "Spokn needs Automation access to paste dictated text into the active app."
        ),
    },
)
