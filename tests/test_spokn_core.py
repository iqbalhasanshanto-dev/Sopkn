"""Unit tests verifying Spokn's root-cause fixes and core invariants."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import macos_utils
import postprocess


class TestConfigAndMetadata(unittest.TestCase):
    def test_single_source_of_truth_metadata(self) -> None:
        import install_app

        self.assertEqual(install_app.APP_NAME, config.APP_NAME)
        self.assertEqual(install_app.APP_VERSION, config.APP_VERSION)
        self.assertEqual(install_app.BUNDLE_ID, config.BUNDLE_ID)

        spec_text = (ROOT / "Spokn.spec").read_text(encoding="utf-8")
        self.assertIn("import config", spec_text)
        self.assertIn("config.APP_VERSION", spec_text)
        self.assertIn("config.BUNDLE_ID", spec_text)
        self.assertNotIn('"1.2.1"', spec_text)

    def test_postprocess_label_formatter(self) -> None:
        self.assertEqual(macos_utils.format_postprocess_label("off"), "Mode: Off (Raw)")
        self.assertEqual(macos_utils.format_postprocess_label("clean"), "Mode: Clean (Instant)")
        self.assertEqual(
            macos_utils.format_postprocess_label("smart"),
            "Mode: Smart Format (Ollama)",
        )

    def test_extract_white_logo_mark(self) -> None:
        logo_path = ROOT / "logo.png"
        if logo_path.exists():
            img = macos_utils.extract_white_logo_mark(logo_path)
            self.assertIsNotNone(img)
            assert img is not None
            self.assertGreater(img.width(), 0)
            self.assertGreater(img.height(), 0)


class TestDictateCoreFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Import dictate without triggering MLX Metal initialization
        sys.modules.setdefault("mlx_whisper", mock.MagicMock())
        import dictate

        cls.dictate = dictate

    def test_lockfile_user_scoped_and_distinguishes_errors(self) -> None:
        lock_path = self.dictate.get_lock_file_path()
        self.assertNotIn("/tmp/", str(lock_path))
        self.assertEqual(lock_path.name, "spokn.lock")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.lock"
            # Hold lock from another fd -> BlockingIOError -> exit(0)
            holder = os.open(str(p), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                with self.assertRaises(SystemExit) as cm:
                    self.dictate.acquire_single_instance_lock(lock_path=p)
                self.assertEqual(cm.exception.code, 0)
            finally:
                fcntl.flock(holder, fcntl.LOCK_UN)
                os.close(holder)

            # Non-existent parent directory -> OSError -> exit(1), NOT 0
            bad_path = Path(tmp) / "missing_dir" / "test.lock"
            with self.assertRaises(SystemExit) as cm_err:
                self.dictate.acquire_single_instance_lock(lock_path=bad_path)
            self.assertEqual(cm_err.exception.code, 1)

    def test_history_lazy_load_save_prune(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist_file = Path(tmp) / "history.json"
            with mock.patch.object(self.dictate, "get_history_file_path", return_value=hist_file):
                self.assertEqual(self.dictate.load_history(), [])
                self.dictate.add_to_history("Hello world", duration_sec=2.34)
                entries = self.dictate.load_history()
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["text"], "Hello world")
                self.assertEqual(entries[0]["duration"], 2.3)

                # Inject an expired entry and ensure load_history prunes it
                old_ts = time.time() - (config.HISTORY_TTL_HOURS * 3600 + 60)
                entries.append({"text": "Old entry", "timestamp": old_ts, "duration": 1.0})
                hist_file.write_text(json.dumps(entries), encoding="utf-8")
                pruned = self.dictate.load_history()
                self.assertEqual(len(pruned), 1)
                self.assertEqual(pruned[0]["text"], "Hello world")

                self.dictate.clear_history()
                self.assertFalse(hist_file.exists())

    def test_audio_recorder_single_teardown_path(self) -> None:
        rec = self.dictate.AudioRecorder()
        fake_stream = mock.MagicMock()
        fake_stream.stop.side_effect = RuntimeError("PortAudio busy")
        rec._stream = fake_stream
        rec._is_recording = True

        rec.cancel()
        fake_stream.stop.assert_called_once()
        fake_stream.abort.assert_called_once()
        fake_stream.close.assert_called_once()
        self.assertIsNone(rec._stream)
        self.assertFalse(rec.is_recording)

    def test_paste_text_no_osascript_fallback_and_checks_accessibility(self) -> None:
        # 1. When Accessibility is not trusted -> returns False immediately
        with mock.patch.object(self.dictate, "is_accessibility_trusted", return_value=False):
            with mock.patch.object(self.dictate, "_send_cmd_v_quartz") as mock_quartz:
                self.assertFalse(self.dictate.paste_text("hello"))
                mock_quartz.assert_not_called()

        # 2. When Accessibility is trusted and Quartz succeeds -> restores clipboard
        with mock.patch.object(self.dictate, "is_accessibility_trusted", return_value=True), \
             mock.patch.object(self.dictate, "get_clipboard", return_value="old clip"), \
             mock.patch.object(self.dictate, "set_clipboard") as mock_set, \
             mock.patch.object(self.dictate, "_send_cmd_v_quartz") as mock_quartz, \
             mock.patch.object(self.dictate.time, "sleep"):
            self.assertTrue(self.dictate.paste_text("new text", restore_clipboard=True))
            mock_quartz.assert_called_once()
            self.assertEqual(mock_set.call_args_list[0].args[0], "new text")
            self.assertEqual(mock_set.call_args_list[-1].args[0], "old clip")

        # 3. When Quartz raises -> returns False without calling subprocess.run (osascript)
        with mock.patch.object(self.dictate, "is_accessibility_trusted", return_value=True), \
             mock.patch.object(self.dictate, "get_clipboard", return_value="old"), \
             mock.patch.object(self.dictate, "set_clipboard"), \
             mock.patch.object(self.dictate, "_send_cmd_v_quartz", side_effect=RuntimeError("CGEvent err")), \
             mock.patch.object(self.dictate.subprocess, "run") as mock_subproc, \
             mock.patch.object(self.dictate.time, "sleep"):
            self.assertFalse(self.dictate.paste_text("hello"))
            mock_subproc.assert_not_called()

    def test_removed_patches_stay_removed(self) -> None:
        dictate_src = (ROOT / "dictate.py").read_text(encoding="utf-8")
        clipboard_src = (ROOT / "clipboard_ui.py").read_text(encoding="utf-8")
        install_src = (ROOT / "install_app.py").read_text(encoding="utf-8")

        self.assertNotIn("os._exit(0)", dictate_src)
        self.assertNotIn('LOCK_FILE_PATH = "/tmp/spokn.lock"', dictate_src)
        self.assertNotIn("_app_tracker_timer", dictate_src)
        self.assertNotIn("osascript", dictate_src)
        self.assertNotIn("_last_hidden_at", clipboard_src)
        self.assertNotIn("/tmp", install_src)


class TestPostProcessPipeline(unittest.TestCase):
    def test_deterministic_clean_fillers_stutters_and_safe_words(self) -> None:
        raw = "Um, I I think, uh, we need an umbrella on earth, hmm, right now."
        cleaned = postprocess.clean_deterministic(raw)
        self.assertEqual(cleaned, "I think, we need an umbrella on earth, right now.")

        self.assertEqual(
            postprocess.clean_deterministic("uhh, go to university at 9."),
            "Go to university at 9.",
        )

    def test_mode_cycle_and_persistence(self) -> None:
        self.assertEqual(postprocess.next_mode("off"), "clean")
        self.assertEqual(postprocess.next_mode("clean"), "smart")
        self.assertEqual(postprocess.next_mode("smart"), "off")

        with tempfile.TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / "settings.json"
            self.assertEqual(
                postprocess.load_postprocess_mode(settings_file),
                config.DEFAULT_POSTPROCESS_MODE,
            )
            postprocess.save_postprocess_mode("smart", settings_file)
            self.assertEqual(postprocess.load_postprocess_mode(settings_file), "smart")

    def test_loopback_enforcement_and_guardrail(self) -> None:
        self.assertTrue(postprocess.is_loopback_url(config.OLLAMA_URL))
        self.assertTrue(
            postprocess.is_loopback_url(config.OLLAMA_URL.replace("localhost", "127.0.0.1"))
        )
        self.assertFalse(
            postprocess.is_loopback_url(config.OLLAMA_URL.replace("localhost", "remote.invalid"))
        )

        # Guardrail rejects chatty preamble
        self.assertFalse(
            postprocess._is_safe_rewrite(
                "Go to university at 9 and library at 12.",
                "Here is the cleaned text: Go to university at 9.",
            )
        )
        # Guardrail allows clean bullet list rewrite
        self.assertTrue(
            postprocess._is_safe_rewrite(
                "Things I have to do today is go to university at 9, at 12 go to the library.",
                "Things I have to do today:\n- 9:00: Go to university\n- 12:00: Go to the library",
            )
        )
        # Guardrail allows shorter rewrite when self-correction cue is present
        self.assertTrue(
            postprocess._is_safe_rewrite(
                "Send the report to Alex on Monday, sorry I mean send it to Sarah on Tuesday.",
                "Send it to Sarah on Tuesday.",
            )
        )

    def test_process_transcript_modes_and_ollama_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corr_file = Path(tmp) / "corrections.json"
            corr_file.write_text(json.dumps({"spoken": "Spokn"}), encoding="utf-8")

            # off mode: applies corrections only, preserves fillers
            out_off = postprocess.process_transcript(
                "Um, testing spoken", mode="off", corrections_path=corr_file
            )
            self.assertEqual(out_off, "Um, testing Spokn")

            # clean mode: applies corrections + strips fillers without touching network
            with mock.patch.object(postprocess.urllib.request, "urlopen") as mock_open:
                out_clean = postprocess.process_transcript(
                    "Um, I I am testing spoken today.",
                    mode="clean",
                    corrections_path=corr_file,
                )
                self.assertEqual(out_clean, "I am testing Spokn today.")
                mock_open.assert_not_called()

            # smart mode: skips LLM for short dictations (< 4 words)
            with mock.patch.object(postprocess.urllib.request, "urlopen") as mock_open:
                out_short = postprocess.process_transcript(
                    "Um, hello spoken", mode="smart", corrections_path=corr_file
                )
                self.assertEqual(out_short, "Hello Spokn")
                mock_open.assert_not_called()

            # smart mode: formats spoken list via mocked local Ollama
            fake_resp = mock.MagicMock()
            fake_resp.status = 200
            fake_resp.read.return_value = json.dumps({
                "response": (
                    "Things I have to do today:\n"
                    "- 9:00: Go to university\n"
                    "- 12:00: Go to the library"
                )
            }).encode("utf-8")
            fake_cm = mock.MagicMock()
            fake_cm.__enter__.return_value = fake_resp

            with mock.patch.object(
                postprocess.urllib.request, "urlopen", return_value=fake_cm
            ) as mock_open:
                out_smart = postprocess.process_transcript(
                    "Um, things I have to do today is go to university at 9 and at 12 go to the library.",
                    mode="smart",
                    corrections_path=corr_file,
                )
                self.assertIn("- 9:00: Go to university", out_smart)
                mock_open.assert_called_once()

            # smart mode: falls back cleanly to Stage 1 when Ollama is offline
            with mock.patch.object(
                postprocess.urllib.request, "urlopen", side_effect=OSError("Connection refused")
            ):
                out_fallback = postprocess.process_transcript(
                    "Um, I I am testing spoken right now.",
                    mode="smart",
                    corrections_path=corr_file,
                )
                self.assertEqual(out_fallback, "I am testing Spokn right now.")


class TestLiveTranscriptAndParakeet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import dictate

        cls.dictate = dictate

    def test_audio_recorder_snapshot_non_destructive(self) -> None:
        import numpy as np

        rec = self.dictate.AudioRecorder()
        self.assertEqual(rec.snapshot_audio(), (None, 0))

        rec._is_recording = True
        # 0.2 s of audio -> below default 0.45 s threshold
        short_chunk = np.full((3200, 1), 16384, dtype=np.int16)
        rec._buffer.append(short_chunk)
        snap, n = rec.snapshot_audio(min_duration=0.45)
        self.assertIsNone(snap)
        self.assertEqual(n, 3200)

        # Add another 0.4 s -> total 0.6 s >= 0.45 s
        more_chunk = np.full((6400, 1), 16384, dtype=np.int16)
        rec._buffer.append(more_chunk)
        snap, n = rec.snapshot_audio(min_duration=0.45)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(n, 9600)
        self.assertEqual(snap.dtype, np.float32)
        self.assertAlmostEqual(float(snap[0]), 0.5, places=3)
        # Buffer must remain intact for final stop()
        self.assertEqual(len(rec._buffer), 2)

    def test_transcriber_engine_selection_and_parakeet_path(self) -> None:
        import types
        import numpy as np

        t_default = self.dictate.Transcriber()
        self.assertEqual(t_default.engine, "parakeet")
        self.assertEqual(t_default.model_repo, config.PARAKEET_MODEL_REPO)

        t_whisper = self.dictate.Transcriber(engine="whisper")
        self.assertEqual(t_whisper.engine, "whisper")
        self.assertEqual(t_whisper.model_repo, config.MODEL_REPO)

        # Mock parakeet_mlx + mlx.core so test runs without Metal GPU in sandbox
        fake_model = mock.MagicMock()
        fake_model.preprocessor_config = types.SimpleNamespace(hop_length=160)
        fake_model.generate.return_value = [types.SimpleNamespace(text="  Hello Parakeet  ")]

        fake_parakeet_pkg = types.ModuleType("parakeet_mlx")
        fake_parakeet_pkg.from_pretrained = mock.MagicMock(return_value=fake_model)  # type: ignore[attr-defined]
        fake_parakeet_audio = types.ModuleType("parakeet_mlx.audio")
        fake_parakeet_audio.get_logmel = mock.MagicMock(return_value="fake_mel")  # type: ignore[attr-defined]
        fake_mlx = types.ModuleType("mlx")
        fake_mlx_core = types.ModuleType("mlx.core")
        fake_mlx_core.float32 = "float32"  # type: ignore[attr-defined]
        fake_mlx_core.array = mock.MagicMock(return_value="fake_mx_audio")  # type: ignore[attr-defined]
        fake_mlx.core = fake_mlx_core  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {
                "parakeet_mlx": fake_parakeet_pkg,
                "parakeet_mlx.audio": fake_parakeet_audio,
                "mlx": fake_mlx,
                "mlx.core": fake_mlx_core,
            },
        ):
            t_pk = self.dictate.Transcriber(engine="parakeet")
            # Audio shorter than hop_length returns empty string safely
            self.assertEqual(t_pk.transcribe(np.zeros(80, dtype=np.float32)), "")
            # Normal audio runs get_logmel + model.generate with float32 input
            out = t_pk.transcribe(np.zeros(16000, dtype=np.float32))
            self.assertEqual(out, "Hello Parakeet")
            self.assertEqual(fake_mlx_core.array.call_args.kwargs.get("dtype"), "float32")
            fake_parakeet_pkg.from_pretrained.assert_called_once_with(config.PARAKEET_MODEL_REPO)
            fake_parakeet_audio.get_logmel.assert_called_once()
            fake_model.generate.assert_called_once_with("fake_mel")

            # Verify warm_up and transcribe from different caller threads ALWAYS run on the same MLX thread
            seen_threads: list[int] = []

            def _record_thread(mel: object) -> list[object]:
                seen_threads.append(threading.get_ident())
                return [types.SimpleNamespace(text="ok")]

            fake_model.generate.side_effect = _record_thread
            self.assertTrue(t_pk.warm_up())

            caller_threads: list[int] = []

            def _call_from_other_thread() -> None:
                caller_threads.append(threading.get_ident())
                t_pk.transcribe(np.zeros(16000, dtype=np.float32))

            t1 = threading.Thread(target=_call_from_other_thread)
            t2 = threading.Thread(target=_call_from_other_thread)
            t1.start()
            t1.join()
            t2.start()
            t2.join()
            t_pk.close()

            self.assertEqual(len(seen_threads), 3)
            self.assertEqual(len(set(seen_threads)), 1)
            self.assertNotIn(seen_threads[0], caller_threads)

    def test_live_transcript_card_minimal_no_copy_or_close_buttons(self) -> None:
        from PySide6.QtWidgets import QApplication, QPushButton
        from clipboard_ui import LiveTranscriptCard

        _app = QApplication.instance() or QApplication([])
        card = LiveTranscriptCard()
        try:
            # User requirement: no Copy button and no Close button
            self.assertEqual(card.findChildren(QPushButton), [])
            card.set_status("Listening...")
            self.assertEqual(card._status_lbl.text(), "Listening...")
            card.set_transcript("Testing live Parakeet transcript.")
            self.assertEqual(card._text_lbl.text(), "Testing live Parakeet transcript.")
            compact_h = card.height()
            # Long multi-line transcript grows the card
            card.set_transcript(" ".join(["word"] * 80))
            self.assertGreater(card.height(), compact_h)
            # Starting a new session must reset height back down cleanly (no stale tall box)
            card._resize_to_scroll_height(card.MIN_TEXT_HEIGHT)
            self.assertEqual(card.height(), compact_h)
            card.set_status("Formatting...")
            self.assertEqual(card._status_lbl.text(), "Formatting...")
        finally:
            card.close()


if __name__ == "__main__":
    unittest.main()
