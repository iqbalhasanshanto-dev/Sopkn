"""
Spokn - Central Configuration
All configurable parameters for audio recording, MLX Whisper transcription,
hotkey bindings, visual overlay, and clipboard injection are defined here.
"""

import os
from pathlib import Path
import shutil
import sys

# Application identity (single source of truth for app, installer, and PyInstaller spec)
APP_NAME = "Spokn"
APP_VERSION = "1.2.1"
BUNDLE_ID = "com.spokn.app"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller-packaged macOS .app bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def get_resource_path(*parts: str) -> Path:
    """Resolve a read-only bundled asset path (works in both dev mode and .app bundle)."""
    base = Path(getattr(sys, "_MEIPASS")) if is_frozen() else Path(__file__).resolve().parent
    return base.joinpath(*parts)


def get_app_data_dir() -> Path:
    """Return the writable macOS Application Support directory for Spokn."""
    data_dir = Path.home() / "Library" / "Application Support" / APP_NAME
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def get_data_file(filename: str, seed_from_resource: bool = False) -> Path:
    """Return a writable data file path in Application Support, migrating/seeding once if needed."""
    target = get_app_data_dir() / filename
    if not target.exists():
        # Migrate from legacy repo/bundle location if present
        candidates = [Path(__file__).resolve().parent / filename]
        if seed_from_resource:
            candidates.append(get_resource_path(filename))
        for src in candidates:
            if src.exists() and src.is_file():
                try:
                    shutil.copy2(src, target)
                    break
                except OSError as exc:
                    print(
                        f"[{APP_NAME}] Warning migrating {src} to {target}: {exc}",
                        flush=True,
                    )
    return target


# Speech-to-Text Engine ("parakeet" for fast live streaming in English, or "whisper" for 99 languages)
ASR_ENGINE = os.environ.get("SPOKN_ASR_ENGINE", "parakeet").strip().lower()

# Parakeet MLX model repository (default: fast, accurate English-only TDT 0.6B v2)
PARAKEET_MODEL_REPO = os.environ.get("SPOKN_PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")

# Whisper MLX model repository (fallback when ASR_ENGINE == "whisper")
MODEL_REPO = os.environ.get("SPOKN_MODEL_REPO", "mlx-community/whisper-large-v3-turbo")

# Live transcript preview card while dictating
LIVE_TRANSCRIPT_ENABLED = True
LIVE_TRANSCRIPT_INTERVAL_MS = 650

# Language and prompt context (used when ASR_ENGINE == "whisper")
LANGUAGE = os.environ.get("SPOKN_LANGUAGE", "en")

# Custom vocabulary hint to condition Whisper's tokenizer on domain-specific proper nouns
# Override with SPOKN_INITIAL_PROMPT if needed.
INITIAL_PROMPT = os.environ.get(
    "SPOKN_INITIAL_PROMPT",
    "Spokn, Gemini, Shanto, VUPC, Codeforces, ESP32, PySide6, Antigravity, "
    "macOS, Rajshahi, Computer Science and Engineering, astrophotography",
)

# Global hotkey configuration
# Default: "cmd_r" represents the Right Command key on macOS.
# Alternative: "f5" (Microphone key) or "alt_r" (Right Option).
HOTKEY = os.environ.get("SPOKN_HOTKEY", "cmd_r")

# macOS virtual keycodes
VK_ANSI_V = 9
VK_CMD_R = 54
VK_F5_CODES = (96, 176)

# Hotkey triggering behavior: "double_tap" (two quick taps of HOTKEY), "toggle", or "hold"
HOTKEY_MODE = "double_tap"

# Maximum time window in seconds between two taps for double-tap detection
DOUBLE_TAP_WINDOW = 0.35

# Debounce delay in seconds to ignore physical key-repeat / chatter
HOTKEY_DEBOUNCE_SECONDS = 0.35

# Audio capture settings
# Whisper requires 16kHz mono audio.
SAMPLE_RATE = 16000  # 16kHz sample rate
CHANNELS = 1         # Mono audio
DTYPE = "int16"      # Standard 16-bit PCM integer format

# Speech detection & waveform calibration (tuned for MacBook Air built-in microphone)
SPEECH_THRESHOLD = 0.008
MIC_NOISE_FLOOR = 0.0015
MIC_PEAK_SPEECH = 0.024
MIC_LEVEL_EXPONENT = 0.55

# Recording thresholds
# Minimum recording duration in seconds; ignore shorter keypresses to prevent accidental triggers.
MIN_RECORDING_DURATION = 0.3

# Clipboard automation timing
# Delay in seconds to wait after posting Cmd+V before restoring original clipboard contents.
CLIPBOARD_RESTORE_DELAY = 0.55

# Smart spacing
# Automatically append a single trailing space to pasted text if not already ending in whitespace,
# ensuring consecutive dictations never mash words together.
TRAILING_SPACE = True

# Offline Post-Processing Pipeline
# Modes:
#   "off"   - Raw Whisper output + corrections.json only
#   "clean" - Instant deterministic local cleanup (fillers, stutters, punctuation)
#   "smart" - Deterministic cleanup + on-device Ollama formatting (self-corrections, lists)
POSTPROCESS_MODES = ("off", "clean", "smart")
DEFAULT_POSTPROCESS_MODE = os.environ.get("SPOKN_POSTPROCESS_MODE", "clean")
SMART_FORMAT_MIN_WORDS = 4

# Local Ollama Settings (strictly loopback-only; used in "smart" mode)
OLLAMA_MODEL = os.environ.get("SPOKN_OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL = os.environ.get("SPOKN_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_TIMEOUT = 6.0
OLLAMA_KEEP_ALIVE = "10m"

# Ephemeral local dictation history (auto-expires and permanently deletes old entries)
HISTORY_TTL_HOURS = 8
HISTORY_MAX_ITEMS = 25

# Dictation Pill appearance
# When False, IDLE shows a minimal 36 x 6 px resting bar.
# When True, IDLE stays in the expanded capsule with logo, flat wave, history, and menu icons.
PILL_ALWAYS_EXPANDED = False
