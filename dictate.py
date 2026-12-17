"""
Spokn - Personal Offline Dictation for Apple Silicon

Architecture & V1 Flow:
1. UI Initialization & Model Warm-Up:
   - Initialize PySide6 QApplication and display the DictationPillOverlay in IDLE state.
   - Run MLX Whisper warm-up asynchronously in a background thread so the UI appears instantly.
2. Double-Tap Dictation (Right Command or Click-to-Toggle):
   - Double-tap Right Command (HOTKEY) or click the IDLE pill to start microphone recording (LISTENING).
   - Audio thread computes RMS volume internally without emitting Qt signals, avoiding deadlocks.
   - Qt main thread polls latest RMS on a 33 ms timer: transitions to SPEAKING once RMS >= SPEECH_THRESHOLD,
     modulating the live waveform smoothly.
3. Stop or Cancel:
   - Double-tap Right Command again (or click Stop on the pill) to stop recording and transition to COLLAPSING -> PROCESSING.
   - Click × Cancel at any time to discard audio and immediately return to IDLE.
4. Local Inference, Corrections & Paste:
   - In-memory float32 audio is transcribed with mlx-whisper on a background thread.
   - Word/phrase corrections from corrections.json are applied automatically.
   - Copies transcript to clipboard, posts native Cmd+V via CoreGraphics (Quartz), and restores prior clipboard.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import AppKit
import numpy as np
from pynput import keyboard
from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication
import sounddevice as sd

from clipboard_ui import ClipboardWindow, LiveTranscriptCard, PillPopoverMenu
import config
from overlay import DictationPillOverlay, PillState
import postprocess


_lock_file_fd: int | None = None


def get_lock_file_path() -> Path:
    """Return the user-scoped single-instance lock file path."""
    return config.get_app_data_dir() / "spokn.lock"


def acquire_single_instance_lock(lock_path: Path | None = None) -> int:
    """Acquire a non-blocking exclusive user-scoped file lock.

    Exits with 0 only when another instance already holds the lock (BlockingIOError).
    Fails loudly with exit code 1 on unexpected filesystem/permission OSErrors.
    """
    global _lock_file_fd
    target = lock_path or get_lock_file_path()
    fd: int | None = None
    try:
        fd = os.open(str(target), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _lock_file_fd = fd
        return fd
    except BlockingIOError:
        if fd is not None:
            os.close(fd)
        print(f"[{config.APP_NAME}] Already running. Exiting duplicate instance.", flush=True)
        sys.exit(0)
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        print(f"[{config.APP_NAME}] Failed to acquire lock file {target}: {exc}", flush=True)
        sys.exit(1)


def release_single_instance_lock() -> None:
    """Release the single-instance file lock if held."""
    global _lock_file_fd
    if _lock_file_fd is not None:
        try:
            fcntl.flock(_lock_file_fd, fcntl.LOCK_UN)
            os.close(_lock_file_fd)
        except OSError as exc:
            print(f"[{config.APP_NAME}] Warning releasing lock file: {exc}", flush=True)
        _lock_file_fd = None


class UiBridge(QObject):
    """Thread-safe signal bridge communicating between background threads and the Qt UI."""

    hotkey_toggled = Signal()
    state_changed = Signal(object)  # PillState
    status_changed = Signal(str)
    history_updated = Signal()
    live_transcript_updated = Signal(int, str)
    live_card_hidden = Signal()


# Post-processing pipeline lives in postprocess.py (off / clean / smart modes).


_history_lock = threading.RLock()


def get_history_file_path() -> Path:
    """Resolve history.json lazily on demand (avoids filesystem side effects on import)."""
    return config.get_data_file("history.json")


def _write_history_file(entries: list[dict[str, Any]]) -> None:
    """Persist history entries to history.json with restricted user-only permissions."""
    history_path = get_history_file_path()
    try:
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
        os.chmod(history_path, 0o600)
    except OSError as exc:
        print(f"[{config.APP_NAME}] Warning writing history.json: {exc}", flush=True)


def prune_expired_history(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove entries older than HISTORY_TTL_HOURS and cap to HISTORY_MAX_ITEMS."""
    now = time.time()
    ttl_seconds = config.HISTORY_TTL_HOURS * 3600
    valid_entries: list[dict[str, Any]] = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        text = entry.get("text")
        timestamp = entry.get("timestamp")
        duration = entry.get("duration", 0.0)
        if not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(timestamp, (int, float)):
            continue
        if now - timestamp > ttl_seconds:
            continue
        dur_val = round(max(0.0, float(duration)), 1) if isinstance(duration, (int, float)) else 0.0
        valid_entries.append({"text": text, "timestamp": float(timestamp), "duration": dur_val})

    return valid_entries[: config.HISTORY_MAX_ITEMS]


def load_history() -> list[dict[str, Any]]:
    """Load history.json, prune expired entries, and rewrite disk if anything expired."""
    with _history_lock:
        history_path = get_history_file_path()
        if not history_path.exists():
            return []

        try:
            with open(history_path, "r", encoding="utf-8") as f:
                raw_entries = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[{config.APP_NAME}] Warning reading history.json: {exc}", flush=True)
            return []

        if not isinstance(raw_entries, list):
            _write_history_file([])
            return []

        pruned = prune_expired_history(raw_entries)
        if len(pruned) != len(raw_entries):
            # Permanently delete expired/excess entries from disk
            _write_history_file(pruned)

        return pruned


def add_to_history(text: str, duration_sec: float = 0.0) -> None:
    """Prepend a new dictation entry with duration, prune expired entries, and save history.json."""
    cleaned_text = text.strip() if isinstance(text, str) else ""
    if not cleaned_text:
        return

    with _history_lock:
        entries = load_history()
        entries.insert(
            0,
            {
                "text": cleaned_text,
                "timestamp": time.time(),
                "duration": round(max(0.0, float(duration_sec)), 1),
            },
        )
        pruned = prune_expired_history(entries)
        _write_history_file(pruned)


def clear_history() -> None:
    """Permanently delete local dictation history from disk."""
    with _history_lock:
        try:
            get_history_file_path().unlink(missing_ok=True)
        except OSError as exc:
            print(f"[{config.APP_NAME}] Warning clearing history.json: {exc}", flush=True)


# 5 speech-range frequency bands spanning ~120 Hz to 3800 Hz
# (from strongest vocal fundamentals b0 to high presence b4)
SPEECH_BAND_EDGES = [120.0, 280.0, 650.0, 1400.0, 2600.0, 3800.0]


class AudioRecorder:
    """Handles real-time microphone audio capture and normalization using sounddevice.

    Thread Safety:
    - Never calls Qt functions or emits Qt signals from _audio_callback (the PortAudio
      real-time audio thread).
    - Computes peak-hold RMS volume and a 5-band speech spectrum, storing them
      atomically for the Qt main thread to poll safely via consume_audio_levels().
    """

    def __init__(self) -> None:
        """Initializes internal audio chunk buffer, recording flag, and stream handle."""
        self._buffer: list[np.ndarray] = []
        self._is_recording: bool = False
        self._stream: sd.InputStream | None = None
        self._peak_rms: float = 0.0
        self._peak_bands: list[float] = [0.0] * 5
        self._stream_lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        """Return whether audio is currently actively recording."""
        return self._is_recording

    @property
    def latest_rms(self) -> float:
        """Return the current peak RMS volume since the last consumption."""
        return self._peak_rms

    def consume_audio_levels(self) -> tuple[float, list[float]]:
        """Atomically read and reset peak RMS and 5-band spectrum since the last poll."""
        rms = self._peak_rms
        bands = list(self._peak_bands)
        self._peak_rms = 0.0
        self._peak_bands = [0.0] * 5
        return rms, bands

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: dict,
        status: sd.CallbackFlags,
    ) -> None:
        """Callback invoked by PortAudio on a dedicated audio thread for each block."""
        if status:
            print(f"[{config.APP_NAME}] Audio stream warning: {status}", flush=True)

        if self._is_recording:
            # indata is a view managed by sounddevice and gets overwritten;
            # store an explicit copy of each chunk.
            self._buffer.append(indata.copy())

            # Convert int16 audio to float32 in range [-1.0, 1.0]
            data_float = indata.astype(np.float32).flatten() / 32768.0
            n_samples = len(data_float)
            if n_samples == 0:
                return

            # Compute RMS amplitude of this chunk and update peak-hold
            chunk_rms = float(np.sqrt(np.mean(data_float ** 2)))
            if chunk_rms > self._peak_rms:
                self._peak_rms = chunk_rms

            # Compute 5-band speech spectrum (~120 Hz to 3800 Hz) via rfft
            rfft_mag = np.abs(np.fft.rfft(data_float))
            freqs = np.fft.rfftfreq(n_samples, d=1.0 / config.SAMPLE_RATE)
            fft_norm = rfft_mag / (n_samples / 2.0)

            for i in range(5):
                f_low = SPEECH_BAND_EDGES[i]
                f_high = SPEECH_BAND_EDGES[i + 1]
                mask = (freqs >= f_low) & (freqs < f_high)
                if np.any(mask):
                    val = float(np.mean(fft_norm[mask]))
                else:
                    idx = int(np.argmin(np.abs(freqs - (f_low + f_high) / 2.0)))
                    val = float(fft_norm[idx])
                if val > self._peak_bands[i]:
                    self._peak_bands[i] = val

    def start(self) -> bool:
        """Reset buffer and open/start the sounddevice InputStream."""
        with self._stream_lock:
            if self._is_recording:
                return True

            self._buffer.clear()
            self._peak_rms = 0.0
            self._peak_bands = [0.0] * 5
            try:
                self._stream = sd.InputStream(
                    samplerate=config.SAMPLE_RATE,
                    channels=config.CHANNELS,
                    dtype=config.DTYPE,
                    blocksize=1024,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self._is_recording = True
                return True
            except Exception as exc:
                print(
                    f"[{config.APP_NAME}] Failed to start audio recording: {exc}\n"
                    f"Please ensure microphone permissions are granted and PortAudio is installed.",
                    flush=True,
                )
                self._is_recording = False
                self._close_stream(stop_first=False)
                return False

    def _close_stream(self, *, stop_first: bool = True) -> None:
        """Single teardown path for stopping, aborting if needed, and closing the InputStream."""
        stream = self._stream
        if stream is None:
            return
        self._stream = None
        if stop_first:
            try:
                stream.stop()
            except Exception as stop_exc:
                print(f"[{config.APP_NAME}] Warning stopping audio stream: {stop_exc}", flush=True)
                try:
                    stream.abort()
                except Exception as abort_exc:
                    print(f"[{config.APP_NAME}] Warning aborting audio stream: {abort_exc}", flush=True)
        try:
            stream.close()
        except Exception as close_exc:
            print(f"[{config.APP_NAME}] Warning closing audio stream: {close_exc}", flush=True)

    def snapshot_audio(self, min_duration: float = 0.45) -> tuple[np.ndarray | None, int]:
        """Return a non-destructive normalized float32 snapshot of audio captured so far."""
        with self._stream_lock:
            if not self._is_recording or not self._buffer:
                return None, 0

            audio_int16 = np.concatenate(self._buffer, axis=0).flatten()
            n_samples = int(len(audio_int16))
            if n_samples / config.SAMPLE_RATE < min_duration:
                return None, n_samples

            return audio_int16.astype(np.float32) / 32768.0, n_samples

    def stop(self) -> np.ndarray | None:
        """Stop and close the audio stream, then concatenate and normalize captured audio."""
        with self._stream_lock:
            self._is_recording = False
            self._peak_rms = 0.0
            self._peak_bands = [0.0] * 5
            self._close_stream(stop_first=True)

            if not self._buffer:
                return None

            # Concatenate all captured chunks along axis 0 and flatten to 1D
            audio_int16 = np.concatenate(self._buffer, axis=0).flatten()

            duration = len(audio_int16) / config.SAMPLE_RATE
            if duration < config.MIN_RECORDING_DURATION:
                # Reject recordings that are too short to avoid false triggers
                return None

            # Normalize int16 PCM to float32 in range [-1.0, 1.0]
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            return audio_float32

    def cancel(self) -> None:
        """Stop and close the audio stream, discarding captured chunks without returning audio."""
        with self._stream_lock:
            self._is_recording = False
            self._peak_rms = 0.0
            self._peak_bands = [0.0] * 5
            self._close_stream(stop_first=True)
            self._buffer.clear()


class Transcriber:
    """Manages local speech-to-text inference on a single dedicated MLX worker thread.

    MLX binds compute streams (e.g. Stream(cpu, 1) / Stream(gpu, 0)) per OS thread.
    Pinning model loading, warm-up, live preview, and final transcription to one
    long-lived worker thread guarantees thread-affine MLX streams and naturally
    serializes Metal inference without cross-thread stream errors.
    """

    def __init__(self, model_repo: str | None = None, engine: str | None = None) -> None:
        """Initialize Transcriber with the configured offline MLX engine and model repo."""
        chosen_engine = (engine or config.ASR_ENGINE).strip().lower()
        if chosen_engine not in ("parakeet", "whisper"):
            print(
                f"[{config.APP_NAME}] Unknown ASR engine '{chosen_engine}', falling back to 'parakeet'.",
                flush=True,
            )
            chosen_engine = "parakeet"
        self.engine = chosen_engine
        if model_repo is not None:
            self.model_repo = model_repo
        elif self.engine == "parakeet":
            self.model_repo = config.PARAKEET_MODEL_REPO
        else:
            self.model_repo = config.MODEL_REPO

        self._parakeet_model: Any = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MLXInference")

    def close(self) -> None:
        """Shut down the dedicated MLX worker thread cleanly."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _ensure_parakeet_loaded(self) -> Any:
        """Lazily load and cache the parakeet-mlx model on the dedicated MLX worker thread."""
        if self._parakeet_model is None:
            from parakeet_mlx import from_pretrained

            self._parakeet_model = from_pretrained(self.model_repo)
        return self._parakeet_model

    def _transcribe_parakeet(self, audio: np.ndarray) -> str:
        """Run in-memory Parakeet TDT inference without disk I/O or ffmpeg."""
        model = self._ensure_parakeet_loaded()
        hop_length = int(getattr(model.preprocessor_config, "hop_length", 160))
        if len(audio) < hop_length:
            return ""

        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        audio_mx = mx.array(audio, dtype=mx.float32)
        mel = get_logmel(audio_mx, model.preprocessor_config)
        results = model.generate(mel)
        if not results:
            return ""
        text_val = getattr(results[0], "text", "")
        return text_val.strip() if isinstance(text_val, str) else ""

    def _transcribe_whisper(self, audio: np.ndarray) -> str:
        """Run in-memory mlx-whisper inference."""
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_repo,
            language=config.LANGUAGE,
            initial_prompt=config.INITIAL_PROMPT,
            condition_on_previous_text=False,
        )
        if isinstance(result, dict):
            text_val = result.get("text", "")
            if isinstance(text_val, str):
                return text_val.strip()
        return ""

    def _run_inference(self, audio: np.ndarray) -> str:
        """Execute inference on the dedicated MLX worker thread."""
        if self.engine == "parakeet":
            return self._transcribe_parakeet(audio)
        return self._transcribe_whisper(audio)

    def warm_up(self) -> bool:
        """Load and warm up the MLX model on the dedicated MLX worker thread."""
        print(
            f"[{config.APP_NAME}] Loading {self.engine} model ({self.model_repo})...",
            flush=True,
        )
        try:
            silent_audio = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
            self._executor.submit(self._run_inference, silent_audio).result()
            print(f"[{config.APP_NAME}] Model ready.", flush=True)
            return True
        except Exception as exc:
            print(
                f"[{config.APP_NAME}] Model warm-up failed ({self.engine}): {exc}",
                flush=True,
            )
            return False

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a normalized 1D float32 numpy audio buffer on the dedicated MLX worker thread."""
        try:
            return self._executor.submit(self._run_inference, audio).result()
        except Exception as exc:
            print(
                f"[{config.APP_NAME}] Transcription error ({self.engine}): {exc}",
                flush=True,
            )
            return ""


def get_clipboard() -> str | None:
    """Read the current text content from the macOS system clipboard using pbpaste."""
    try:
        result = subprocess.run(
            ["pbpaste"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout
        return None
    except Exception:
        return None


def set_clipboard(text: str) -> None:
    """Write text to the macOS system clipboard using pbcopy."""
    subprocess.run(
        ["pbcopy"],
        input=text,
        text=True,
        check=True,
    )


def is_accessibility_trusted() -> bool:
    """Return True if macOS Accessibility and PostEvent permissions are granted for this process."""
    try:
        import ApplicationServices
        import Quartz

        ax_ok = bool(ApplicationServices.AXIsProcessTrusted())  # type: ignore[attr-defined]
        post_ok = (
            bool(Quartz.CGPreflightPostEventAccess())
            if hasattr(Quartz, "CGPreflightPostEventAccess")
            else True
        )
        return ax_ok and post_ok
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning checking Accessibility trust: {exc}", flush=True)
        return False


def _send_cmd_v_quartz() -> None:
    """Post a native Cmd+V keystroke via macOS CoreGraphics (uses Accessibility, not Automation)."""
    import Quartz

    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    key_down = Quartz.CGEventCreateKeyboardEvent(source, config.VK_ANSI_V, True)
    key_up = Quartz.CGEventCreateKeyboardEvent(source, config.VK_ANSI_V, False)
    if key_down is None or key_up is None:
        raise RuntimeError("CGEventCreateKeyboardEvent returned None")
    Quartz.CGEventSetFlags(key_down, Quartz.kCGEventFlagMaskCommand)
    Quartz.CGEventSetFlags(key_up, Quartz.kCGEventFlagMaskCommand)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, key_down)
    time.sleep(0.015)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, key_up)


def paste_text(text: str, restore_clipboard: bool = True) -> bool:
    """Copy text to clipboard, post native Cmd+V via CoreGraphics, and restore prior clipboard."""
    if not is_accessibility_trusted():
        print(
            f"[{config.APP_NAME}] Paste skipped: Accessibility permission not granted. "
            f"Enable Spokn in System Settings -> Privacy & Security -> Accessibility.",
            flush=True,
        )
        return False

    previous_clipboard = get_clipboard() if restore_clipboard else None
    try:
        set_clipboard(text)
        time.sleep(0.06)
        _send_cmd_v_quartz()
        if restore_clipboard:
            time.sleep(config.CLIPBOARD_RESTORE_DELAY)
        return True
    except Exception as exc:
        print(f"[{config.APP_NAME}] Failed to paste text via CoreGraphics: {exc}", flush=True)
        return False
    finally:
        if restore_clipboard and previous_clipboard is not None:
            try:
                set_clipboard(previous_clipboard)
            except Exception as restore_exc:
                print(f"[{config.APP_NAME}] Warning restoring clipboard: {restore_exc}", flush=True)


def is_target_hotkey(key: keyboard.Key | keyboard.KeyCode | None) -> bool:
    """Return True if the pressed key matches the configured hotkey."""
    if key is None:
        return False

    if config.HOTKEY == "cmd_r":
        return key == keyboard.Key.cmd_r or getattr(key, "vk", None) == config.VK_CMD_R

    if config.HOTKEY == "f5":
        return key == keyboard.Key.f5 or getattr(key, "vk", None) in config.VK_F5_CODES

    target = getattr(keyboard.Key, config.HOTKEY, None)
    return key == target if target is not None else False


def get_hotkey() -> keyboard.Key:
    """Resolve the configured hotkey string to a pynput keyboard.Key enum value."""
    hotkey = getattr(keyboard.Key, config.HOTKEY, None)
    if hotkey is None:
        raise ValueError(
            f"Invalid hotkey '{config.HOTKEY}' specified in config.py. "
            f"Expected a valid attribute of pynput.keyboard.Key (e.g. 'f5', 'alt_r', 'ctrl_r')."
        )
    return hotkey


class DictationApp:
    """Coordinates the Dictation Pill UI, global hotkey listener, and audio transcription."""

    def __init__(
        self,
        overlay: DictationPillOverlay | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self.overlay = overlay or DictationPillOverlay()
        self.transcriber = transcriber or Transcriber()
        self.target_hotkey = get_hotkey()

        # Thread-safe Qt signal bridge for cross-thread events
        self.ui_bridge = UiBridge()
        self.ui_bridge.hotkey_toggled.connect(self.handle_hotkey_toggle)
        self.ui_bridge.state_changed.connect(self.overlay.set_state)
        self.ui_bridge.status_changed.connect(self._apply_ui_status)
        self.ui_bridge.history_updated.connect(self._refresh_clipboard_window)
        self.ui_bridge.live_transcript_updated.connect(self._on_live_transcript_updated)
        self.ui_bridge.live_card_hidden.connect(self._hide_live_card)

        # Connect overlay interactive mouse events directly on Qt main thread
        self.overlay.idle_clicked.connect(self._on_pill_idle_clicked)
        self.overlay.cancel_clicked.connect(self._on_pill_cancel_clicked)
        self.overlay.stop_clicked.connect(self._on_pill_stop_clicked)
        self.overlay.history_clicked.connect(self.open_clipboard_window)
        self.overlay.menu_requested.connect(self._on_pill_menu_requested)
        self.overlay.menu_dismissed.connect(self._on_pill_menu_dismissed)

        # Audio recorder (no Qt callbacks inside audio thread)
        self.recorder = AudioRecorder()

        # 33 ms (~30 FPS) polling timer on Qt main thread for reading latest RMS volume
        self._level_timer = QTimer()
        self._level_timer.setInterval(33)
        self._level_timer.timeout.connect(self._poll_audio_level)

        # Live transcript preview timer (runs periodic Stage 1 preview while recording)
        self._recording_generation: int = 0
        self._live_preview_busy: bool = False
        self._last_preview_samples: int = 0
        self._live_preview_timer = QTimer()
        self._live_preview_timer.setInterval(config.LIVE_TRANSCRIPT_INTERVAL_MS)
        self._live_preview_timer.timeout.connect(self._poll_live_preview)

        # State tracking
        self.is_ready = False
        self.is_processing = False
        self._current_state = PillState.IDLE
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None
        self._last_hotkey_press_time: float = 0.0

        # Double-tap tracking state
        self._last_tap_time: float = 0.0
        self._other_key_pressed: bool = False
        self._hotkey_is_down: bool = False

        # Event-driven tracking of the last active non-Spokn application
        self._last_active_app: Any = None
        self._workspace_observer: Any = None
        self._record_last_active_app()
        self._install_workspace_observer()

        # Custom Popover Menu & Clipboard History Window
        self.postprocess_mode: str = postprocess.load_postprocess_mode()
        self._current_status = "Ready"
        self._popover = PillPopoverMenu(
            ignore_rects_provider=lambda: [self.overlay.pill_global_rect()]
        )
        self._popover.open_clipboard_requested.connect(self.open_clipboard_window)
        self._popover.toggle_dictation_requested.connect(self.handle_hotkey_toggle)
        self._popover.postprocess_mode_changed.connect(self._set_postprocess_mode)
        self._popover.restart_requested.connect(lambda: self.restart_and_reexec(QApplication.instance()))
        self._popover.quit_requested.connect(lambda: self.stop_and_exit(QApplication.instance()))
        self._popover.dismissed.connect(self._sync_idle_or_menu_pill_state)

        self._clipboard_window = ClipboardWindow(
            copy_callback=set_clipboard,
            ignore_rects_provider=lambda: [self.overlay.pill_global_rect()],
        )
        self._clipboard_window.toggle_dictation_requested.connect(self.handle_hotkey_toggle)
        self._clipboard_window.postprocess_mode_changed.connect(self._set_postprocess_mode)
        self._clipboard_window.dismissed.connect(self._sync_idle_or_menu_pill_state)
        self._live_card = LiveTranscriptCard()
        self._apply_ui_status("Loading model...")

    def _install_workspace_observer(self) -> None:
        """Observe macOS app activations without a polling timer."""
        try:
            nc = AppKit.NSWorkspace.sharedWorkspace().notificationCenter()  # type: ignore[attr-defined]
            notif_name = getattr(
                AppKit,
                "NSWorkspaceDidActivateApplicationNotification",
                "NSWorkspaceDidActivateApplicationNotification",
            )
            app_key = getattr(
                AppKit,
                "NSWorkspaceApplicationKey",
                "NSWorkspaceApplicationKey",
            )

            def _on_app_activated(notification: Any) -> None:
                user_info = notification.userInfo() if notification is not None else None
                app = user_info.get(app_key) if user_info is not None else None
                if app is not None and app.processIdentifier() != os.getpid():
                    self._last_active_app = app

            self._workspace_observer = nc.addObserverForName_object_queue_usingBlock_(
                notif_name, None, None, _on_app_activated
            )
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning installing workspace observer: {exc}", flush=True)

    def _remove_workspace_observer(self) -> None:
        """Unregister the NSWorkspace activation observer on shutdown."""
        if self._workspace_observer is None:
            return
        try:
            nc = AppKit.NSWorkspace.sharedWorkspace().notificationCenter()  # type: ignore[attr-defined]
            nc.removeObserver_(self._workspace_observer)
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning removing workspace observer: {exc}", flush=True)
        self._workspace_observer = None

    def _record_last_active_app(self) -> None:
        """Capture the initial frontmost application that is not Spokn."""
        try:
            workspace = AppKit.NSWorkspace.sharedWorkspace()  # type: ignore[attr-defined]
            front_app = workspace.frontmostApplication()
            if front_app is not None and front_app.processIdentifier() != os.getpid():
                self._last_active_app = front_app
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning reading frontmost app: {exc}", flush=True)

    def _restore_last_active_app(self) -> None:
        """Re-activate the last active non-Spokn app only if Spokn itself is frontmost."""
        try:
            workspace = AppKit.NSWorkspace.sharedWorkspace()  # type: ignore[attr-defined]
            front_app = workspace.frontmostApplication()
            if front_app is not None and front_app.processIdentifier() != os.getpid():
                return

            target = self._last_active_app
            if target is None or (hasattr(target, "isTerminated") and target.isTerminated()):
                return

            # NSApplicationActivateIgnoringOtherApps = 1 << 1
            target.activateWithOptions_(1 << 1)
            time.sleep(0.08)
        except Exception as exc:
            print(f"[{config.APP_NAME}] Warning restoring active app: {exc}", flush=True)

    def _on_pill_idle_clicked(self) -> None:
        """Pill clicked while idle -> restore target app focus and start recording."""
        self._restore_last_active_app()
        self.start_dictation()

    def _on_pill_stop_clicked(self) -> None:
        """Stop button clicked on pill -> restore target app focus and stop recording."""
        self._restore_last_active_app()
        self.stop_dictation()

    def _on_pill_cancel_clicked(self) -> None:
        """Cancel button clicked on pill -> restore target app focus and cancel recording."""
        self._restore_last_active_app()
        self.cancel_dictation()

    def _set_postprocess_mode(self, mode: str) -> None:
        """Update and persist the offline post-processing mode across popover and clipboard UI."""
        self.postprocess_mode = postprocess.save_postprocess_mode(mode)
        self._apply_ui_status(self._current_status)
        print(f"[{config.APP_NAME}] Post-processing mode set to '{self.postprocess_mode}'.", flush=True)

    def _resting_pill_state(self) -> PillState:
        """Return MENU if popover or clipboard window is open, otherwise IDLE."""
        if self._popover.is_effectively_visible() or self._clipboard_window.is_effectively_visible():
            return PillState.MENU
        return PillState.IDLE

    def _sync_idle_or_menu_pill_state(self) -> None:
        """Return pill smoothly to IDLE once popover and clipboard are both closed."""
        if self.recorder.is_recording or self.is_processing:
            return
        target = self._resting_pill_state()
        self._current_state = target
        self.overlay.set_state(target)

    def _on_pill_menu_requested(self, _pos: object = None) -> None:
        """Toggle Popover Menu above the pill and expand the pill to MENU state."""
        if self._popover.is_effectively_visible():
            self._popover.hide_animated()
            return

        if self._clipboard_window.is_effectively_visible():
            self._clipboard_window.hide_immediately_for_handoff()

        if not self.recorder.is_recording and not self.is_processing:
            self._current_state = PillState.MENU
            self.overlay.set_state(PillState.MENU)
        self._apply_ui_status(self._current_status)
        self._popover.toggle_above_point(self.overlay.pill_top_center_global())

    def _on_pill_menu_dismissed(self) -> None:
        """Hide popover/clipboard when clicking left/empty area of MENU pill and return to IDLE."""
        self._popover.hide_animated()
        self._clipboard_window.hide_animated()
        if not self.recorder.is_recording and not self.is_processing:
            self._current_state = PillState.IDLE
            self.overlay.set_state(PillState.IDLE)

    def open_clipboard_window(self) -> None:
        """Toggle Clipboard Window anchored cleanly above the Dictation Pill."""
        if self._clipboard_window.is_effectively_visible():
            self._clipboard_window.hide_animated()
            return

        if self._popover.is_effectively_visible():
            self._popover.hide_immediately_for_handoff()

        self._refresh_clipboard_window()
        self._apply_ui_status(self._current_status)
        if not self.recorder.is_recording and not self.is_processing:
            self._current_state = PillState.MENU
            self.overlay.set_state(PillState.MENU)
        self._clipboard_window.toggle_above_point(self.overlay.pill_top_center_global())

    def _refresh_clipboard_window(self) -> None:
        """Reload and prune history.json into the Clipboard Window cards."""
        entries = load_history()
        self._clipboard_window.set_entries(entries)

    def _apply_ui_status(self, status: str) -> None:
        """Update live status on the Qt main thread across Popover and Clipboard windows."""
        self._current_status = status
        is_recording = self.recorder.is_recording
        self._popover.update_status(status, is_recording, self.postprocess_mode)
        self._clipboard_window.update_status(status, is_recording, self.postprocess_mode)

    def _update_tray_status(self, status: str) -> None:
        """Thread-safely forward status updates to the Qt main thread UI."""
        try:
            self.ui_bridge.status_changed.emit(status)
        except RuntimeError:
            pass

    def start(self) -> None:
        """Show overlay, start global keyboard listener, and warm up model in background."""
        self.overlay.show()

        # Check accessibility permissions
        if not is_accessibility_trusted():
            self._apply_ui_status("Grant Accessibility")
            print(
                f"[{config.APP_NAME}] Warning: macOS Accessibility permissions are not yet enabled for Spokn.\n"
                f"    Please grant access in System Settings -> Privacy & Security -> Accessibility\n"
                f"    so Spokn can monitor Right Command double-taps and paste text automatically.",
                flush=True,
            )

        # Start pynput global keyboard listener in background thread
        self._listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release,
        )
        self._listener.start()

        # Run model warm-up in a background thread so the UI is immediately visible
        def _warmup_worker() -> None:
            ok = self.transcriber.warm_up()
            if not ok:
                self._update_tray_status("Model load failed")
                return
            with self._lock:
                self.is_ready = True
            self._update_tray_status(
                "Ready" if is_accessibility_trusted() else "Grant Accessibility"
            )
            print(
                f"[{config.APP_NAME} v{config.APP_VERSION}] Ready. Double-tap Right Command or click pill to talk (Ctrl+C to quit).",
                flush=True,
            )

        warmup_thread = threading.Thread(
            target=_warmup_worker,
            daemon=True,
            name="ModelWarmupThread",
        )
        warmup_thread.start()

    # -------------------------------------------------------------------------
    # Dictation Control Logic (Always executed on Qt Main Thread)
    # -------------------------------------------------------------------------

    def handle_hotkey_toggle(self) -> None:
        """Toggle dictation on/off from the hotkey on the Qt main thread."""
        if self.recorder.is_recording:
            self.stop_dictation()
        else:
            self.start_dictation()

    def start_dictation(self) -> None:
        """Start audio recording, transition UI to LISTENING state, and start RMS + live preview polling."""
        with self._lock:
            if not self.is_ready or self.recorder.is_recording or self.is_processing:
                return

        if self._popover.is_effectively_visible():
            self._popover.hide_immediately_for_handoff()
        if self._clipboard_window.is_effectively_visible():
            self._clipboard_window.hide_immediately_for_handoff()

        if self.recorder.start():
            self._recording_generation += 1
            self._last_preview_samples = 0
            self._current_state = PillState.LISTENING
            self.overlay.set_state(PillState.LISTENING)
            self._update_tray_status("Listening")
            self._level_timer.start()
            if config.LIVE_TRANSCRIPT_ENABLED:
                self._live_card.start_session(self.overlay.pill_top_center_global())
                self._live_preview_timer.start()
            print(f"[{config.APP_NAME}] Listening...", flush=True)

    def _poll_live_preview(self) -> None:
        """Periodically snapshot captured audio and run Stage 1 cleaned live preview on a worker thread."""
        if (
            not config.LIVE_TRANSCRIPT_ENABLED
            or not self.recorder.is_recording
            or self.is_processing
            or self._live_preview_busy
        ):
            return

        audio, n_samples = self.recorder.snapshot_audio(min_duration=0.45)
        if audio is None:
            return
        if n_samples - self._last_preview_samples < int(config.SAMPLE_RATE * 0.25):
            return

        self._live_preview_busy = True
        self._last_preview_samples = n_samples
        generation = self._recording_generation
        preview_mode = "off" if self.postprocess_mode == "off" else "clean"

        def _preview_worker() -> None:
            try:
                raw_text = self.transcriber.transcribe(audio)
                cleaned = (
                    postprocess.process_transcript(raw_text, mode=preview_mode)
                    if raw_text
                    else ""
                )
                if cleaned:
                    try:
                        self.ui_bridge.live_transcript_updated.emit(generation, cleaned)
                    except RuntimeError:
                        pass
            finally:
                self._live_preview_busy = False

        threading.Thread(
            target=_preview_worker,
            daemon=True,
            name="LivePreviewThread",
        ).start()

    def _on_live_transcript_updated(self, generation: int, text: str) -> None:
        """Apply a live preview transcript update on the Qt main thread if still current."""
        if generation != self._recording_generation or not self.recorder.is_recording:
            return
        self._live_card.set_transcript(
            text,
            anchor_global=self.overlay.pill_top_center_global(),
        )

    def _hide_live_card(self) -> None:
        """Hide the floating live transcript card smoothly on the Qt main thread."""
        self._live_card.hide_animated()

    def stop_dictation(self) -> None:
        """Stop recording, trigger COLLAPSING -> PROCESSING immediately, and transcribe on worker thread."""
        with self._lock:
            if not self.recorder.is_recording or self.is_processing:
                return
            self.is_processing = True

        # Immediately update UI state on Qt main thread without waiting for PortAudio
        self._recording_generation += 1
        self._level_timer.stop()
        self._live_preview_timer.stop()
        self.overlay.set_audio_bands([0.0] * 10)
        self.overlay.set_audio_level(0.0)
        if config.LIVE_TRANSCRIPT_ENABLED:
            self._live_card.set_status(
                "Formatting..." if self.postprocess_mode == "smart" else "Finishing..."
            )

        # Transition to COLLAPSING (which auto-morphs to PROCESSING after 220 ms)
        self._current_state = PillState.PROCESSING
        self.overlay.set_state(PillState.COLLAPSING)
        self._update_tray_status("Transcribing")
        print(f"[{config.APP_NAME}] Transcribing...", flush=True)

        def _stop_and_process_worker() -> None:
            # Stop audio stream in background worker thread (never blocks Qt event loop)
            audio = self.recorder.stop()
            if audio is None:
                resting_state = self._resting_pill_state()
                with self._lock:
                    self.is_processing = False
                    self._current_state = resting_state
                self._update_tray_status("Ready")
                try:
                    self.ui_bridge.live_card_hidden.emit()
                    self.ui_bridge.state_changed.emit(resting_state)
                except RuntimeError:
                    pass
                print(f"[{config.APP_NAME}] Ignored short recording.", flush=True)
                print(f"[{config.APP_NAME}] Ready.", flush=True)
                return

            duration_sec = len(audio) / config.SAMPLE_RATE
            self.process_audio(audio, duration_sec=duration_sec)

        worker = threading.Thread(
            target=_stop_and_process_worker,
            daemon=True,
            name="AudioProcessorThread",
        )
        worker.start()

    def cancel_dictation(self) -> None:
        """Cancel recording immediately and return to IDLE without transcribing."""
        with self._lock:
            if not self.recorder.is_recording:
                return

        # Immediately reset UI state on Qt main thread
        self._recording_generation += 1
        self._level_timer.stop()
        self._live_preview_timer.stop()
        self._live_card.hide_animated()
        self.overlay.set_audio_bands([0.0] * 10)
        self.overlay.set_audio_level(0.0)
        resting_state = self._resting_pill_state()
        self._current_state = resting_state
        self.overlay.set_state(resting_state)
        self._update_tray_status("Ready")
        print(f"[{config.APP_NAME}] Dictation canceled.", flush=True)
        print(f"[{config.APP_NAME}] Ready.", flush=True)

        # Stop and close audio stream asynchronously on worker thread
        threading.Thread(
            target=self.recorder.cancel,
            daemon=True,
            name="AudioCancelThread",
        ).start()

    def _poll_audio_level(self) -> None:
        """Polled on Qt main thread every 33 ms while recording to update UI state and vocal waveform."""
        if not self.recorder.is_recording:
            return

        rms, raw_bands = self.recorder.consume_audio_levels()

        # Transition from LISTENING to SPEAKING once microphone volume exceeds threshold
        if self._current_state == PillState.LISTENING and rms >= config.SPEECH_THRESHOLD:
            self._current_state = PillState.SPEAKING
            self.overlay.set_state(PillState.SPEAKING)

        # Modulate live 60 FPS waveform using calibrated thresholds from config.py
        if self._current_state in (PillState.LISTENING, PillState.SPEAKING):
            noise_floor = config.MIC_NOISE_FLOOR
            peak_speech = config.MIC_PEAK_SPEECH

            if rms <= noise_floor:
                speech_level = 0.0
            else:
                raw_norm = min(1.0, max(0.0, (rms - noise_floor) / (peak_speech - noise_floor)))
                speech_level = raw_norm ** config.MIC_LEVEL_EXPONENT

            self.overlay.set_audio_level(speech_level)

    def process_audio(self, audio: np.ndarray, duration_sec: float | None = None) -> None:
        """Transcribe audio on worker thread, apply corrections, and paste text at cursor."""
        with self._lock:
            self.is_processing = True

        recorded_duration = (
            len(audio) / config.SAMPLE_RATE if duration_sec is None else float(duration_sec)
        )
        final_status = "Ready"

        try:
            text = self.transcriber.transcribe(audio)
            if not text:
                print(f"[{config.APP_NAME}] No speech detected.", flush=True)
            else:
                text = postprocess.process_transcript(text, mode=self.postprocess_mode)

                if text and text.strip():
                    add_to_history(text, duration_sec=recorded_duration)
                    try:
                        self.ui_bridge.history_updated.emit()
                    except RuntimeError:
                        pass

                if getattr(config, "TRAILING_SPACE", True) and text and not text[-1].isspace():
                    text += " "

                print(f"[{config.APP_NAME}] Transcribed: {text}", flush=True)
                self._restore_last_active_app()
                if not paste_text(text):
                    final_status = "Paste failed — check Accessibility"
        finally:
            resting_state = self._resting_pill_state()
            with self._lock:
                self.is_processing = False
                self._current_state = resting_state
            self._update_tray_status(final_status)
            try:
                self.ui_bridge.live_card_hidden.emit()
                self.ui_bridge.state_changed.emit(resting_state)
            except RuntimeError:
                pass
            print(f"[{config.APP_NAME}] {final_status}.", flush=True)

    # -------------------------------------------------------------------------
    # Hotkey Event Callbacks (Executed on pynput background listener thread)
    # -------------------------------------------------------------------------

    def on_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        """Handle key press event from pynput listener."""
        is_hotkey = is_target_hotkey(key)

        if not is_hotkey:
            # If any other key is pressed (e.g. 'c' in Cmd+C), invalidate double-tap
            self._other_key_pressed = True
            self._last_tap_time = 0.0
            return

        # Target hotkey pressed
        if self._hotkey_is_down:
            # Ignore macOS modifier key-repeat events so _last_tap_time is never reset during hold
            return
        self._hotkey_is_down = True
        self._other_key_pressed = False

        if config.HOTKEY_MODE == "toggle":
            now = time.monotonic()
            if now - self._last_hotkey_press_time >= config.HOTKEY_DEBOUNCE_SECONDS:
                self._last_hotkey_press_time = now
                self.ui_bridge.hotkey_toggled.emit()

    def on_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        """Handle key release event from pynput listener."""
        is_hotkey = is_target_hotkey(key)
        if not is_hotkey:
            return

        self._hotkey_is_down = False

        if config.HOTKEY_MODE == "double_tap":
            if not self._other_key_pressed:
                now = time.monotonic()
                if now - self._last_tap_time <= config.DOUBLE_TAP_WINDOW:
                    self._last_tap_time = 0.0
                    self.ui_bridge.hotkey_toggled.emit()
                else:
                    self._last_tap_time = now
        elif config.HOTKEY_MODE == "hold":
            self.ui_bridge.hotkey_toggled.emit()

    # -------------------------------------------------------------------------
    # Shutdown & Restart
    # -------------------------------------------------------------------------

    def restart_and_reexec(self, app: QCoreApplication | None) -> None:
        """Cleanly shut down Spokn, release the instance lock, and re-exec the process."""
        print(f"\n[{config.APP_NAME}] Restarting...", flush=True)
        self.stop_and_exit(app, do_sys_exit=False)
        release_single_instance_lock()
        try:
            if config.is_frozen():
                os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
            else:
                os.execv(sys.executable, [sys.executable, *sys.argv])
        except OSError as exc:
            print(f"[{config.APP_NAME}] Restart failed: {exc}", flush=True)
            sys.exit(1)

    def stop_and_exit(self, app: QCoreApplication | None, do_sys_exit: bool = True) -> None:
        """Clean up audio, listener, workspace observer, overlay, and lock, then exit."""
        print(f"\n[{config.APP_NAME}] Exiting cleanly...", flush=True)
        self._level_timer.stop()
        self._live_preview_timer.stop()
        self._remove_workspace_observer()
        self.overlay.set_audio_bands([0.0] * 10)

        if self.recorder.is_recording:
            self.recorder.cancel()

        if self._listener is not None and self._listener.is_alive():
            try:
                self._listener.stop()
            except Exception as exc:
                print(f"[{config.APP_NAME}] Warning stopping keyboard listener: {exc}", flush=True)

        self.transcriber.close()
        self._live_card.close()
        self._popover.close()
        self._clipboard_window.close()
        self.overlay.close()
        release_single_instance_lock()

        if do_sys_exit:
            if app is not None:
                app.quit()
            else:
                sys.exit(0)


def _setup_frozen_logging() -> None:
    """Redirect stdout/stderr to ~/Library/Logs/Spokn.log when running as a standalone .app."""
    if not config.is_frozen():
        return
    try:
        log_dir = Path.home() / "Library" / "Logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / f"{config.APP_NAME}.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = log_file
        sys.stderr = log_file
    except OSError as exc:
        print(f"[{config.APP_NAME}] Warning setting up frozen log file: {exc}", flush=True)


def main() -> None:
    """Entry point for Spokn."""
    _setup_frozen_logging()
    # Ensure only a single instance of Spokn runs at any time
    acquire_single_instance_lock()

    app = QApplication.instance() or QApplication(sys.argv)

    # Set macOS accessory activation policy immediately before constructing any UI elements
    try:
        activation_policy_accessory = getattr(AppKit, "NSApplicationActivationPolicyAccessory", 1)
        AppKit.NSApp.setActivationPolicy_(activation_policy_accessory)  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"[{config.APP_NAME}] Warning setting accessory policy: {exc}", flush=True)

    # Heartbeat timer so Python signal handlers can execute inside Qt event loop
    heartbeat_timer = QTimer()
    heartbeat_timer.timeout.connect(lambda: None)
    heartbeat_timer.start(200)

    dictation_app = DictationApp()
    signal.signal(signal.SIGINT, lambda *_: dictation_app.stop_and_exit(app))

    dictation_app.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
