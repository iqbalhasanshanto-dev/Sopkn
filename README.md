<div align="center">
  <img src="./assets/app-icon.png" alt="Spokn Logo" width="108" />
  <h1>Spokn</h1>
  <p><em>Offline, zero-cost macOS dictation with live cleanup for Apple Silicon</em></p>

  <p>
    <strong>v1.2.2</strong> •
    <strong>macOS Apple Silicon</strong> •
    <strong>Python 3.11+</strong> •
    <strong>Parakeet MLX</strong> •
    <strong>100% Offline</strong>
  </p>

  <p>
    <a href="#overview--key-features">Features</a> •
    <a href="#how-the-dictation-pill-works">How It Works</a> •
    <a href="#tech-stack">Tech Stack</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#post-processing-modes--personal-dictionary">Cleanup & Smart Format</a> •
    <a href="#configuration">Configuration</a> •
    <a href="#project-structure--tests">Project Structure</a>
  </p>
</div>

---

## Overview & Key Features

Spokn is a personal, ultra-responsive macOS dictation app built from the ground up for Apple Silicon. It brings live on-screen transcription, instant filler cleanup, and conflict-free global dictation to macOS without cloud dependencies, API keys, or subscriptions.

- **100% Offline on Apple Silicon (Parakeet MLX + Whisper Fallback)**: Defaults to `mlx-community/parakeet-tdt-0.6b-v2` via `parakeet-mlx` on Apple Silicon unified memory for near-instant live English transcription, with an optional fallback to `mlx-whisper` (`whisper-large-v3-turbo`) for 99 languages via `SPOKN_ASR_ENGINE=whisper`. All MLX inference runs on a dedicated thread-affine worker thread.
- **Minimal Live Transcript Card**: While you speak, a sleek non-activating floating card appears right above the Dictation Pill showing real-time cleaned text (`Listening...` / `Formatting...`). It auto-sizes smoothly as you talk, stays out of the way with zero buttons or chrome, and never steals cursor focus.
- **3-Mode Offline Post-Processing Pipeline**: Switch modes anytime from the pill popover or Clipboard window (`Off (Raw)`, `Clean (Instant)` default, or `Smart Format (Ollama)`):
  - **Clean (Instant)**: Zero-latency deterministic removal of fillers (*"um"*, *"uh"*, *"hmm"*), stutters (*"I I think"*), and hot-reloading `corrections.json` replacements.
  - **Smart Format (Ollama)**: Optional loopback-only (`localhost`) `llama3.2:3b` pass that formats spoken lists into clean bullet points and resolves spoken self-corrections, with automatic fallback to Clean output if Ollama isn't running.
- **Non-Activating 60 FPS Dictation Pill & 8-Hour Local Clipboard History**: Rests as a `36 × 6 px` bar at the bottom-center of your screen (`NSWindowStyleMaskNonactivatingPanel`), expands into a 10-bar 60 FPS live waveform when speaking, and stores recent dictations locally for 8 hours before automatically pruning them from disk.
- **Conflict-Free Double-Tap Hotkey & Native Auto-Paste**: Double-tap **Right Command (`⌘`)** from any app to start or stop dictation without clashing with `Cmd+C`, `Cmd+V`, or `Cmd+Tab`. Pastes via native macOS CoreGraphics (`CGEventPost`) with smart trailing spacing and automatically restores your previous clipboard.
- **Silent Background App (`LSUIElement`)**: Runs with no Dock icon and no Terminal window. `install_app.py` builds a standalone `/Applications/Spokn.app` (or a lightweight `--dev` launcher for local iteration) and optionally registers a login `LaunchAgent`.

---

## How the Dictation Pill Works

The floating capsule morphs fluidly across 5 sequential visual states driven by a 220 ms spring animation, paired with the live transcript preview card above it:

| State | Canvas Size | Visuals & Behavior | Transition Trigger |
| :--- | :--- | :--- | :--- |
| **Idle** | `36 × 6 px` | Translucent obsidian resting bar with a subtle white border stroke. | Double-tap `Right ⌘` or click the pill to start recording. Right-click opens the popover menu. |
| **Listening** | `124 × 36 px` | Expands with spring physics; reveals **× Cancel**, 10 resting waveform dots, coral **Stop** button, and the floating **Live Transcript Card** above the pill. | Activated immediately when recording begins. |
| **Speaking** | `124 × 36 px` | Live 60 FPS vocal waveform rippling symmetrically from center bars outward while cleaned text streams into the live card. | Transitions automatically when microphone RMS exceeds `SPEECH_THRESHOLD` (`0.008`). |
| **Collapsing** | `100 × 28 px` | Waveform flattens and edge controls shrink smoothly over 220 ms. | Triggered when recording stops (double-tap `Right ⌘` or click Stop). |
| **Processing** | `90 × 26 px` | Compact pill with pulsing dots while final transcription and optional Smart Format run, then pastes at your cursor. | Automatically follows collapse; returns to **Idle** immediately after pasting. |

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Speech-to-Text** | `parakeet-mlx` / [`mlx-whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper) | Default `parakeet-tdt-0.6b-v2` live English inference on Apple Silicon, with `whisper-large-v3-turbo` fallback |
| **Audio Capture** | `sounddevice` + `numpy` | Low-latency 16 kHz mono 16-bit PCM capture with non-destructive snapshots for live preview and RMS/spectrum tracking |
| **Overlay & Windows** | `PySide6` (Qt6) + `AppKit` | Non-activating floating Dictation Pill, Live Transcript Card, Popover Menu, and 8-hour Clipboard History window |
| **Global Hotkey** | `pynput` | Background keyboard listener with Right Command double-tap detection and shortcut suppression |
| **Clipboard & Paste** | `pbcopy` / `pbpaste` + `Quartz` (`CGEventPost`) | Native CoreGraphics `Cmd+V` injection with automatic clipboard restore and smart trailing spacing |
| **Post-Processing** | `postprocess.py` + optional [Ollama](https://ollama.com/) | Instant deterministic cleanup + optional loopback-only `llama3.2:3b` Smart Format for lists and self-corrections |
| **macOS Packaging** | `install_app.py` + `Spokn.spec` | Standalone PyInstaller `/Applications/Spokn.app` bundler, `--dev` launcher mode, `.icns` generator, and login `LaunchAgent` |

---

## Quick Start

### 1. System Prerequisites

Install the required audio and multimedia libraries via [Homebrew](https://brew.sh/):

```bash
brew install portaudio ffmpeg
```

### 2. Clone the Repository

```bash
git clone https://github.com/iqbalhasanshanto-dev/Sopkn.git
cd Sopkn
```

### 3. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Build & Install `/Applications/Spokn.app`

Build a standalone `/Applications/Spokn.app` and optionally register it to start automatically at login:

```bash
python install_app.py --autostart
```

- **Local development mode:** Run `python install_app.py --dev` to install a lightweight launcher wrapper backed directly by `.venv/bin/python`. Code edits take effect on **Restart Spokn** without rebuilding or resetting macOS permissions.
- **Remove autostart:** `python install_app.py --remove-autostart`

### 5. Grant macOS Permissions (Once, Then Restart)

Open **System Settings → Privacy & Security** and enable `Spokn`:
- **Microphone**: Allow `Spokn` (and your terminal / `.venv/bin/python` if running from CLI or `--dev` mode).
- **Accessibility** *(listed under **Device Control and Data Access** on macOS 26 Tahoe)*: Allow `Spokn` so global Right Command double-taps and native `Cmd+V` auto-paste work.
- If `Spokn` was already running when you granted permission, click the pill → **Restart Spokn** so macOS applies the grant.

### 6. Launch & Dictate

Launch Spokn from Spotlight (`Cmd + Space` → `Spokn`) or terminal:

```bash
open /Applications/Spokn.app
```

- On first launch, Spokn downloads the ~600 MB `parakeet-tdt-0.6b-v2` MLX model once, then runs **100% offline**.
- **Double-tap Right Command (`⌘`)** or click the resting bar to start speaking and watch live cleaned text stream above the pill.
- Double-tap `Right ⌘` again (or click the coral **Stop** button) to finish and paste at your cursor.
- Click **× Cancel** anytime to discard audio without pasting.
- Right-click the pill to switch post-processing modes, open **Clipboard History**, **Restart Spokn**, or **Quit Spokn**.
- Monitor live logs anytime:
  ```bash
  tail -f ~/Library/Logs/Spokn.log
  ```

---

## Post-Processing Modes & Personal Dictionary

### 1. Three Offline Modes (Switchable in the Pill Popover)

| Mode | Label in UI | Behavior |
| :--- | :--- | :--- |
| `off` | `Mode: Off (Raw)` | Raw ASR output + `corrections.json` replacements only |
| `clean` *(default)* | `Mode: Clean (Instant)` | Instant deterministic removal of fillers (*"um"*, *"uh"*, *"hmm"*), stutters, and spacing cleanup + `corrections.json` |
| `smart` | `Mode: Smart Format (Ollama)` | Stage 1 Clean + loopback-only local Ollama (`llama3.2:3b`) for automatic bullet lists and spoken self-corrections |

To use **Smart Format**, install Ollama and pull `llama3.2:3b`:

```bash
brew install ollama
ollama serve
ollama pull llama3.2:3b
```

Then click **`Mode: Clean (Instant)`** in the pill popover to switch to **`Mode: Smart Format (Ollama)`**. If Ollama is offline or times out, Spokn falls back cleanly to Stage 1 `Clean` output without blocking.

### 2. Teaching Spokn Personal Vocabulary (`corrections.json`)

Spokn hot-reloads a local whole-word dictionary from `~/Library/Application Support/Spokn/corrections.json` (or migrates `corrections.json` from the repo on first run):

```bash
cp corrections.example.json corrections.json
```

```json
{
  "pie side": "PySide6",
  "code forces": "Codeforces",
  "anti gravity": "Antigravity",
  "shanto": "Shanto"
}
```

`corrections.json` is gitignored so your personal names and terms stay strictly on your Mac.

---

## Configuration

All configurable parameters live in `config.py` (with environment-variable overrides for engine, model, hotkey, and mode):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `APP_NAME` | `"Spokn"` | Application display name |
| `APP_VERSION` | `"1.2.2"` | Single source of truth for app, installer, and `Spokn.spec` |
| `ASR_ENGINE` | `"parakeet"` | `"parakeet"` (fast live English) or `"whisper"` (99 languages via `SPOKN_ASR_ENGINE`) |
| `PARAKEET_MODEL_REPO` | `"mlx-community/parakeet-tdt-0.6b-v2"` | Default Parakeet MLX model repo |
| `MODEL_REPO` | `"mlx-community/whisper-large-v3-turbo"` | Fallback MLX Whisper model repo |
| `LIVE_TRANSCRIPT_ENABLED` | `True` | Show minimal floating live transcript card while dictating |
| `LIVE_TRANSCRIPT_INTERVAL_MS` | `650` | Live preview refresh interval in milliseconds |
| `HOTKEY` / `HOTKEY_MODE` | `"cmd_r"` / `"double_tap"` | Right Command double-tap trigger (`"f5"` and `"alt_r"` also supported) |
| `DOUBLE_TAP_WINDOW` | `0.35` | Maximum seconds between two taps for double-tap detection |
| `SAMPLE_RATE` / `CHANNELS` | `16000` / `1` | 16 kHz mono 16-bit PCM audio capture |
| `CLIPBOARD_RESTORE_DELAY` | `0.55` | Seconds after native `Cmd+V` before restoring previous clipboard |
| `TRAILING_SPACE` | `True` | Appends a trailing space so consecutive dictations never run together |
| `DEFAULT_POSTPROCESS_MODE` | `"clean"` | Default mode (`"off"`, `"clean"`, or `"smart"`) |
| `OLLAMA_MODEL` | `"llama3.2:3b"` | Local loopback-only Ollama model used in `"smart"` mode |
| `HISTORY_TTL_HOURS` | `8` | Ephemeral local Clipboard History retention window (max `25` items) |

---

## Project Structure & Tests

```
Spokn/
├── assets/
│   ├── app-icon.png           # Rendered 256×256 macOS squircle icon
│   └── Spokn.icns             # Native macOS app bundle icon
├── tests/
│   └── test_spokn_core.py     # Unit tests (core fixes, post-processing, Parakeet MLX, live card)
├── config.py                  # Central configuration & single-source-of-truth metadata
├── dictate.py                 # Dictation coordinator, audio recorder & thread-affine MLX transcriber
├── postprocess.py             # 3-mode offline post-processing pipeline (Off / Clean / Smart Format)
├── overlay.py                 # Non-activating floating 60 FPS PySide6 Dictation Pill
├── clipboard_ui.py            # Live Transcript Card, Popover Menu & 8-hour Clipboard History window
├── macos_utils.py             # Shared AppKit non-activating panel helpers & vector icon rendering
├── install_app.py             # Standalone PyInstaller & --dev macOS .app / LaunchAgent installer
├── Spokn.spec                 # PyInstaller bundle specification
├── corrections.example.json   # Example personal dictionary template
├── requirements.txt           # Python package dependencies
└── logo.png                   # Spokn vector source logo asset
```

Run the unit test suite anytime:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## License

This project is open-source software licensed under the [MIT License](LICENSE). Built for Apple Silicon.
