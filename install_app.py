#!/usr/bin/env python3
"""
Spokn - macOS Application & Background Service Installer

Creates a lightweight, native macOS application bundle at /Applications/Spokn.app
configured with LSUIElement=true so it runs completely in the background with:
- No Dock icon
- No Terminal window
- Persistent menu-bar status icon & floating Dictation Pill overlay
- Automated stdout/stderr logging to ~/Library/Logs/Spokn.log

Usage:
    python install_app.py                 # Install /Applications/Spokn.app
    python install_app.py --autostart     # Install and configure launch-at-login
    python install_app.py --remove-autostart  # Remove launch-at-login LaunchAgent
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile

import config


APP_NAME = config.APP_NAME
APP_VERSION = config.APP_VERSION
BUNDLE_ID = config.BUNDLE_ID
APP_PATH = Path("/Applications") / f"{APP_NAME}.app"
LAUNCH_AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
LAUNCH_AGENT_PLIST = LAUNCH_AGENTS_DIR / f"{BUNDLE_ID}.plist"
LOG_PATH = Path.home() / "Library" / "Logs" / f"{APP_NAME}.log"


def generate_squircle_png(logo_path: Path, output_png_path: Path) -> bool:
    """Render a 1024x1024 macOS squircle icon with the bold white S symbol."""
    try:
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen
        from macos_utils import extract_white_logo_mark
    except ImportError:
        print(
            "[!] PySide6 is required to render the app icon. "
            "Run with the project virtualenv: .venv/bin/python install_app.py"
        )
        return False

    s_img = extract_white_logo_mark(logo_path)
    if s_img is None:
        return False

    canvas = QImage(1024, 1024, QImage.Format.Format_ARGB32)
    canvas.fill(Qt.GlobalColor.transparent)

    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    # Squircle 840x840 centered, 185 px radius, #0A0A0A fill, 2px rgba(255,255,255,0.12) border
    squircle_rect = QRectF(92.0, 92.0, 840.0, 840.0)
    pen = QPen(QColor(255, 255, 255, 31), 2.0)
    painter.setPen(pen)
    painter.setBrush(QBrush(QColor("#0A0A0A")))
    painter.drawRoundedRect(squircle_rect, 185.0, 185.0)

    # S symbol centered, ~520 px tall (62% of squircle)
    s_rect = QRectF(252.0, 252.0, 520.0, 520.0)
    painter.drawImage(s_rect, s_img)
    painter.end()

    return canvas.save(str(output_png_path))


def generate_icns(logo_path: Path, output_icns_path: Path) -> bool:
    """Convert logo.png into a native macOS .icns file using PySide6 and iconutil."""
    if not logo_path.exists():
        print(f"[!] logo.png not found at {logo_path}, skipping .icns generation.")
        return False

    try:
        with tempfile.TemporaryDirectory(prefix="spokn_icon_") as tmp:
            temp_dir = Path(tmp)
            iconset_dir = temp_dir / "Spokn.iconset"
            master_png = temp_dir / "Spokn_1024.png"
            iconset_dir.mkdir(parents=True, exist_ok=True)

            # 1. Render 1024x1024 macOS squircle PNG with bold white S
            if not generate_squircle_png(logo_path, master_png):
                print("[!] Failed to render master squircle PNG.")
                return False

            # 2. Standard macOS iconset dimensions
            sizes = [
                ("icon_16x16.png", 16),
                ("icon_16x16@2x.png", 32),
                ("icon_32x32.png", 32),
                ("icon_32x32@2x.png", 64),
                ("icon_128x128.png", 128),
                ("icon_128x128@2x.png", 256),
                ("icon_256x256.png", 256),
                ("icon_256x256@2x.png", 512),
                ("icon_512x512.png", 512),
                ("icon_512x512@2x.png", 1024),
            ]

            for filename, size in sizes:
                out_file = iconset_dir / filename
                subprocess.run(
                    [
                        "sips",
                        "-z",
                        str(size),
                        str(size),
                        str(master_png),
                        "--out",
                        str(out_file),
                    ],
                    check=True,
                    capture_output=True,
                )

            # 3. Convert iconset to icns using iconutil (pack directly if iconutil is unavailable)
            output_icns_path.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(output_icns_path)],
                check=False,
                capture_output=True,
            )
            if res.returncode != 0 or not output_icns_path.exists():
                import struct

                print("[*] iconutil unavailable in this environment; packing ICNS directly.")
                icns_chunks = [
                    (b"icp4", "icon_16x16.png"),
                    (b"icp5", "icon_32x32.png"),
                    (b"icp6", "icon_32x32@2x.png"),
                    (b"ic07", "icon_128x128.png"),
                    (b"ic08", "icon_256x256.png"),
                    (b"ic09", "icon_512x512.png"),
                    (b"ic10", "icon_512x512@2x.png"),
                    (b"ic11", "icon_16x16@2x.png"),
                    (b"ic12", "icon_32x32@2x.png"),
                    (b"ic13", "icon_128x128@2x.png"),
                    (b"ic14", "icon_256x256@2x.png"),
                ]
                body = bytearray()
                for tag, fname in icns_chunks:
                    fpath = iconset_dir / fname
                    if fpath.exists():
                        data = fpath.read_bytes()
                        body += tag + struct.pack(">I", len(data) + 8) + data
                output_icns_path.write_bytes(
                    b"icns" + struct.pack(">I", len(body) + 8) + bytes(body)
                )
            print(f"[+] Generated bold application icon at {output_icns_path}")

            # 4. Export clean 256x256 transparent-background squircle icon for GitHub assets
            assets_dir = logo_path.parent / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            asset_png = assets_dir / "app-icon.png"
            icon_256 = iconset_dir / "icon_256x256.png"
            if icon_256.exists():
                shutil.copy2(icon_256, asset_png)
                print(f"[+] Exported 256x256 squircle icon to {asset_png}")

            return True
    except Exception as exc:
        print(f"[!] Warning generating .icns: {exc}")
        return False


def install_app_bundle(repo_dir: Path, target_path: Path = APP_PATH) -> Path:
    """Build and install Spokn.app bundle."""
    venv_python = repo_dir / ".venv" / "bin" / "python"
    entry_script = repo_dir / "dictate.py"

    if not venv_python.exists():
        print(f"[!] Virtual environment not found at {venv_python}")
        print("    Please create it first: python3 -m venv .venv && pip install -r requirements.txt")
        sys.exit(1)

    print(f"[*] Installing {target_path}...")

    # Remove previous installation if exists
    if target_path.exists():
        if target_path.is_dir():
            shutil.rmtree(target_path)
        else:
            target_path.unlink()

    contents_dir = target_path / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    # Generate Spokn.icns icon
    generate_icns(repo_dir / "logo.png", resources_dir / "Spokn.icns")

    # 1. Write Contents/Info.plist with LSUIElement=True (no Dock icon, silent agent)
    info_plist_data = {
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleVersion": APP_VERSION,
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleIconFile": "Spokn",
        "CFBundlePackageType": "APPL",
        "CFBundleExecutable": APP_NAME,
        "LSUIElement": True,
        "NSMicrophoneUsageDescription": (
            "Spokn needs microphone access for offline local speech-to-text dictation."
        ),
        "NSHighResolutionCapable": True,
    }

    plist_path = contents_dir / "Info.plist"
    with open(plist_path, "wb") as f:
        plistlib.dump(info_plist_data, f, fmt=plistlib.FMT_XML)

    # 2. Write Contents/MacOS/Spokn launcher script
    launcher_path = macos_dir / APP_NAME
    launcher_content = f"""#!/usr/bin/env bash
set -e

# Spokn Background macOS Application Launcher
PROJECT_DIR="{repo_dir.resolve()}"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
ENTRY_SCRIPT="$PROJECT_DIR/dictate.py"
LOG_FILE="$HOME/Library/Logs/{APP_NAME}.log"

mkdir -p "$HOME/Library/Logs"

cd "$PROJECT_DIR"
exec "$PYTHON_BIN" "$ENTRY_SCRIPT" >> "$LOG_FILE" 2>&1
"""

    with open(launcher_path, "w", encoding="utf-8") as f:
        f.write(launcher_content)

    os.chmod(launcher_path, 0o755)

    # Touch bundle to notify Finder / Spotlight of metadata and icon update
    subprocess.run(["touch", str(target_path)], check=False)

    print(f"[+] Successfully installed {APP_NAME}.app to {target_path}")
    return target_path


def enable_autostart(app_path: Path = APP_PATH) -> None:
    """Create and load a macOS LaunchAgent to launch Spokn.app on user login."""
    print(f"[*] Configuring launch-at-login in {LAUNCH_AGENT_PLIST}...")

    LAUNCH_AGENTS_DIR.mkdir(parents=True, exist_ok=True)

    agent_data = {
        "Label": BUNDLE_ID,
        "ProgramArguments": ["/usr/bin/open", "-a", str(app_path.resolve())],
        "RunAtLoad": True,
        "KeepAlive": False,
    }

    with open(LAUNCH_AGENT_PLIST, "wb") as f:
        plistlib.dump(agent_data, f, fmt=plistlib.FMT_XML)

    # Load agent with launchctl
    subprocess.run(["launchctl", "load", str(LAUNCH_AGENT_PLIST)], check=False)
    print(f"[+] LaunchAgent registered. Spokn will now start automatically at login.")


def remove_autostart() -> None:
    """Unload and delete the launch-at-login LaunchAgent."""
    print(f"[*] Removing launch-at-login LaunchAgent...")
    if LAUNCH_AGENT_PLIST.exists():
        subprocess.run(["launchctl", "unload", str(LAUNCH_AGENT_PLIST)], check=False)
        LAUNCH_AGENT_PLIST.unlink()
        print(f"[+] Removed {LAUNCH_AGENT_PLIST}")
    else:
        print(f"[*] No existing LaunchAgent found at {LAUNCH_AGENT_PLIST}")


def build_standalone_app(repo_dir: Path, target_path: Path = APP_PATH, install: bool = True) -> Path:
    """Build a self-contained standalone macOS Spokn.app bundle using PyInstaller."""
    venv_pyinstaller = repo_dir / ".venv" / "bin" / "pyinstaller"
    spec_file = repo_dir / "Spokn.spec"

    if not venv_pyinstaller.exists():
        print(f"[!] PyInstaller not found at {venv_pyinstaller}")
        print("    Install it with: .venv/bin/pip install pyinstaller")
        sys.exit(1)

    if not spec_file.exists():
        print(f"[!] Build spec not found at {spec_file}")
        sys.exit(1)

    # 1. Generate assets/Spokn.icns so BUNDLE embeds the squircle icon
    icns_path = repo_dir / "assets" / "Spokn.icns"
    generate_icns(repo_dir / "logo.png", icns_path)

    # 2. Run PyInstaller
    print("[*] Building standalone Spokn.app with PyInstaller...")
    subprocess.run(
        [str(venv_pyinstaller), "--noconfirm", "--clean", str(spec_file)],
        cwd=str(repo_dir),
        check=True,
    )

    built_app = repo_dir / "dist" / f"{APP_NAME}.app"
    if not built_app.exists():
        print(f"[!] Build succeeded but {built_app} was not found.")
        sys.exit(1)

    # 3. Ad-hoc sign the built bundle so macOS permissions & Spotlight bind cleanly
    print(f"[*] Ad-hoc signing {built_app}...")
    subprocess.run(
        ["codesign", "--force", "--deep", "--sign", "-", str(built_app)],
        check=True,
    )

    if not install:
        print(f"[+] Standalone app built at {built_app}")
        return built_app

    # 4. Install into /Applications/Spokn.app
    print(f"[*] Installing standalone app to {target_path}...")
    if target_path.exists():
        if target_path.is_dir():
            shutil.rmtree(target_path)
        else:
            target_path.unlink()

    shutil.copytree(built_app, target_path, symlinks=True)
    subprocess.run(
        ["codesign", "--force", "--deep", "--sign", "-", str(target_path)],
        check=True,
    )
    subprocess.run(["touch", str(target_path)], check=False)

    print(f"[+] Successfully installed standalone {APP_NAME}.app to {target_path}")
    return target_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and install Spokn as a standalone macOS application.")
    parser.add_argument(
        "--target",
        type=Path,
        default=APP_PATH,
        help="Target installation path for the application bundle (default: /Applications/Spokn.app).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Install a lightweight launcher wrapper pointing to this repo instead of a standalone PyInstaller app.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build dist/Spokn.app without copying it to /Applications.",
    )
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Configure Spokn.app to launch automatically at login via LaunchAgent.",
    )
    parser.add_argument(
        "--remove-autostart",
        action="store_true",
        help="Remove the LaunchAgent so Spokn no longer starts automatically at login.",
    )

    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent

    if args.remove_autostart:
        remove_autostart()
        return

    if args.dev:
        target_app = install_app_bundle(repo_dir, args.target)
    else:
        target_app = build_standalone_app(repo_dir, args.target, install=not args.build_only)

    if args.autostart:
        enable_autostart(target_app)

    print("\n" + "=" * 65)
    print("Spokn Installation Complete!")
    print("=" * 65)
    print(f"App Location:      {target_app}")
    print(f"User Data Dir:     ~/Library/Application Support/{APP_NAME}")
    print(f"Log Output:        tail -f {LOG_PATH}")
    print("\nNext Steps:")
    print("1. Launch Spokn:")
    print(f"   open {target_app}")
    print("\n2. Grant macOS Permissions (required for dictation & paste):")
    print("   - System Settings -> Privacy & Security -> Microphone -> allow 'Spokn'")
    print("   - System Settings -> Privacy & Security -> Accessibility -> allow 'Spokn'")
    print("\n3. Dictate:")
    print("   - Double-tap Right Command (cmd_r) or click the pill to talk!")
    print("=" * 65)


if __name__ == "__main__":
    main()
