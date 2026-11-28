"""Regression cases from BUG_HUNT_REPORT, using only local generated media."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import os
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_caption_preview, render_video
from media import FFmpegRuntime, MediaError, VideoInfo, inspect_video, run_ffmpeg
from presets import DEFAULT, Presets
from subtitles import Caption
from ui import ClipsFlowUI


class ExportIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FFmpegRuntime()
        self.addCleanup(self.runtime.close)
        self.exe = self.runtime.start()
        self.folder = self.runtime.session_dir
        self.output = self.folder / "existing.mp4"
        self.output.write_bytes(b"previous export")
        self.cues = [Caption(0, 300, "Example")]

    def test_long_audio_and_marker_in_filename(self):
        name = "Stream mapping: Joe's [clip].mp4" if os.name != "nt" else "Joe's [clip].mp4"
        source = self.folder / name
        run_ffmpeg(self.exe, ["-v", "error", "-f", "lavfi", "-i", "color=red:s=160x90:r=10:d=1",
                              "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "libx264", "-c:a", "aac", str(source)])
        info = inspect_video(self.exe, source)
        self.assertEqual((info.duration_ms, len(info.frame_pts_us), info.has_audio), (1000, 10, True))
        for descriptor in (info, replace(info, duration_ms=3000, frame_pts_us=())):
            # The stale descriptor gets through input validation. The staged MP4
            # has only audio and must still be rejected before the atomic replace.
            with self.assertRaises((ValueError, MediaError)):
                render_video(self.exe, descriptor, self.cues, CaptionStyle(), self.output, lambda _: None, 1.5, 2.2)
            self.assertEqual(self.output.read_bytes(), b"previous export")
        with self.assertRaisesRegex(ValueError, "No MP4 caption"):
            render_video(self.exe, info, [Caption(0, 300, "...")], CaptionStyle(strip_trailing_punct=True),
                         self.output, lambda _: None)
        self.assertEqual(self.output.read_bytes(), b"previous export")
        self.assertFalse(list(self.folder.glob(".clipsflow-*")))

    def test_paused_end_frame_matches_last_exported_frame_at_scene_cut(self):
        source = self.folder / "cut.mp4"
        run_ffmpeg(self.exe, ["-v", "error", "-f", "lavfi", "-i", "color=red:s=160x90:r=10:d=1",
                              "-f", "lavfi", "-i", "color=blue:s=160x90:r=10:d=1", "-filter_complex",
                              "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "libx264", str(source)])
        info = inspect_video(self.exe, source)
        self.assertEqual(info.preview_time(.989, .15, .99), .9)
        ui = make_ui(self.runtime)
        ui._complete("inspect", info)
        ui.clip_start_ms, ui.clip_end_ms = 150, 990
        ui._schedule_preview(.84)
        self.assertEqual(ui._preview_pending[2], .9)
        still = self.folder / "preview.png"
        still.write_bytes(render_caption_preview(self.exe, info, "", CaptionStyle(), .99, 160,
                                                 clip_start=.15, clip_end=.99))
        render_video(self.exe, info, self.cues, CaptionStyle(), self.output, lambda _: None, .15, .99)
        last = self.folder / "last.rgb"
        run_ffmpeg(self.exe, ["-v", "error", "-i", str(self.output), "-pix_fmt", "rgb24", "-f", "rawvideo", str(last)])
        pixel = last.read_bytes()[-3:]
        still_pixel = run_ffmpeg(self.exe, ["-v", "error", "-i", str(still), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout[:3]
        for r, g, b in (pixel, still_pixel):
            self.assertGreater(r, 235)
            self.assertLess(max(g, b), 15)


def make_ui(runtime):
    page = SimpleNamespace(window=Mock(), overlay=[], add=Mock(), update=Mock(), open=Mock(),
                           close=Mock(), width=1260, height=900)
    return ClipsFlowUI(page, runtime, runtime.session_dir / "kits.json")


class KitMergeTests(unittest.TestCase):
    def test_concurrent_commits_and_stale_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kits.json"
            a, b = Presets(path), Presets(path)
            ready = threading.Barrier(2)
            def save(store, name):
                ready.wait(timeout=5)
                store.commit({name: DEFAULT}, name)
            with ThreadPoolExecutor(2) as pool:
                tasks = [pool.submit(save, store, name) for store, name in [(a, "Alpha"), (b, "Beta")]]
                for task in tasks:
                    task.result(timeout=10)
            self.assertEqual(set(Presets(path).kits), {"Alpha", "Beta"})
            latest = Presets(path)
            latest.commit(latest.kits | {"Beta": dict(DEFAULT, font_size=40)}, "Beta", save_name="Beta")
            a.commit({n: k for n, k in a.kits.items() if n != "Alpha"}, None)
            remaining = Presets(path).kits
            self.assertEqual(set(remaining), {"Beta"})
            self.assertEqual(remaining["Beta"]["font_size"], 40)


class EditorAndTransportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runtime = FFmpegRuntime()
        self.addCleanup(self.runtime.close)
        self.ui = make_ui(self.runtime)
        self.addCleanup(self.ui.close_workers)
        self.ui.executable = Path("ffmpeg")
        self.ui._complete("inspect", VideoInfo(Path("source.mp4"), 2000, 160, 90, True, 0, b""))
        self.ui._complete("transcribe", [Caption(0, 1450, "First"), Caption(1450, 1950, "Second")])

    def ready(self):
        ui = self.ui
        ui._player_ready = True
        ui.player.play = Mock()
        ui.player.pause = Mock()
        ui.player.seek = Mock()
        ui.player.is_playing_async = AsyncMock(return_value=True)
        ui.audio_cache.select = AsyncMock()
        return ui

    async def test_invisible_mp4_blocked_before_save_dialog(self):
        ui = self.ui
        ui._complete("transcribe", [Caption(0, 300, "...")])
        ui.strip_punct.value = True
        await ui._save_video(None)
        self.assertIn("No MP4 caption", ui.status.value)
        ui.page.open.assert_not_called()
        self.assertTrue(ui.dirty)
        self.assertIsNone(ui.pending_save)

    async def test_unsaved_format_and_visual_changes(self):
        ui = self.ui
        ui._complete("srt", Path("saved.srt"))
        ui.casing.value = "upper"
        await ui._style_changed(None)
        self.assertTrue(ui.dirty)
        await ui._window_event(SimpleNamespace(data="close"))
        ui.page.window.destroy.assert_not_called()
        ui.page.open.assert_called_once()
        ui._complete("srt", Path("saved.srt"))
        ui.strip_punct.value = True
        await ui._style_changed(None)
        self.assertTrue(ui.dirty)
        ui.font_size.value = 44
        await ui._style_changed(None)
        ui._complete("srt", Path("saved.srt"))
        self.assertTrue(ui.style_dirty)
        ui._complete("render", Path("saved.mp4"))
        self.assertFalse(ui.style_dirty)

    async def test_detached_text_field_cannot_overwrite_edit(self):
        ui = self.ui
        old = ui.rows.controls[0].content.controls[1]
        ui._rebuild_rows()
        current = ui.rows.controls[0].content.controls[1]
        for field, value in [(current, "latest"), (old, "late")]:
            field.value = value
            await field.on_change(SimpleNamespace(control=field))
        self.assertEqual(ui._captions()[0].text, "latest")
        self.assertEqual(current.value, "latest")

    async def test_locked_stale_proxy_cannot_strand_export(self):
        ui = self.ui
        ui._preview_pending = None
        ui.busy = True
        ui.events.put(("player_ready", ui._player_revision - 1, Path("obsolete.mp4")))
        ui.events.put(("done", "srt", Path("good.srt")))
        ui.page.update.side_effect = lambda: setattr(ui, "closed", True)
        with patch.object(Path, "unlink", side_effect=PermissionError("sharing violation")):
            await asyncio.wait_for(ui._pump(), 2)
        self.assertFalse(ui.busy)
        self.assertTrue(ui.events.empty())
        self.assertIn("good.srt", ui.status.value)

    async def test_failed_deferred_seek_leaves_loop_and_audio_cache_live(self):
        ui = self.ready()
        ui.player.seek.side_effect = RuntimeError("detached")
        ui._seek_due = 0
        polled = asyncio.Event()
        async def select(*_):
            if not ui._player_ready:
                polled.set()
        ui.audio_cache.select.side_effect = select
        task = asyncio.create_task(ui._player_loop())
        try:
            await asyncio.wait_for(polled.wait(), 2)
            self.assertFalse(task.done())
            self.assertFalse(ui.audio_cache.closed)
            self.assertIn("detached", ui.status.value)
        finally:
            ui.closed = True
            await task

    async def test_stale_post_seek_reading_yields_to_media_clock(self):
        ui = self.ready()
        ui.set_playback_state(True, seek_to=.1)
        ui._clock_anchor = (time.monotonic() - 1.05, 100)
        readings = iter([1750, 1200, 1250])
        observed = []
        async def read(*_, **kwargs):
            observed.append(ui.playback_position_ms)
            value = next(readings)
            if value == 1250:
                ui.closed = True
            return value
        ui.player.invoke_method_async = read
        await asyncio.wait_for(ui._poll_transport(), 2)
        self.assertEqual(observed, [100, 100, 1200])
        self.assertEqual((ui.playback_position_ms, ui.selected_draft.text), (1250, "First"))

    async def test_failed_pause_preserves_last_state_then_reconciles(self):
        ui = self.ready()
        ui.set_playback_state(True, seek_to=.1)
        ui.player.pause.side_effect = RuntimeError("pause failed")
        ui.set_playback_state(False)
        self.assertTrue(ui.is_playing)
        self.assertEqual(ui.play_button.tooltip, "Pause")
        self.assertIn("pause failed", ui.status.value)
        async def stopped(**_):
            ui.closed = True
            return False
        ui.player.is_playing_async.side_effect = stopped
        await ui._poll_transport()
        self.assertFalse(ui.is_playing)
        self.assertEqual(ui.play_button.tooltip, "Play")

    async def test_invalidating_after_failed_pause_unmounts_old_player(self):
        ui = self.ready()
        previous = ui.player
        ui.set_playback_state(True, seek_to=.1)
        previous.pause.side_effect = RuntimeError("device no longer responds")
        ui.drafts[0].text = "New proxy required"
        ui._sync_transport()
        self.assertNotIn(previous, ui.preview_media.content.controls)
        self.assertFalse(ui.is_playing)
        self.assertFalse(ui._player_ready)
        self.assertEqual(ui.play_button.tooltip, "Play")

    async def test_shutdown_drains_running_frame_and_skips_queued_job(self):
        ui = self.ui
        entered, release = threading.Event(), threading.Event()
        queued = []
        ui.page.run_thread = queued.append
        ui._start_preview_worker()
        job = queued.pop()
        def extract(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test worker was not released")
            return b"frame"
        with patch("ui.render_caption_preview", side_effect=extract) as render:
            with ThreadPoolExecutor(2) as pool:
                active = pool.submit(job)
                self.assertTrue(entered.wait(2))
                shutdown = pool.submit(ui.close_workers)
                try:
                    self.assertRaises(TimeoutError, shutdown.result, timeout=.05)
                finally:
                    release.set()
                active.result(timeout=2)
                shutdown.result(timeout=2)
            job()
            render.assert_called_once()
        self.assertTrue(ui.closed)
