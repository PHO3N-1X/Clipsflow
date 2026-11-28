from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exporter import CaptionStyle, export_srt, render_video
from media import FFmpegRuntime, MediaError, VideoInfo, extract_preview_frame, inspect_video, run_ffmpeg
from subtitles import Caption, format_time, parse_time, to_srt, validate_captions
import transcriber


class CaptionTests(unittest.TestCase):
    def test_timestamp_roundtrip_and_rounding(self):
        for milliseconds in [0, 999, 1000, 59999, 60000, 3600000, 90000123]:
            self.assertEqual(parse_time(format_time(milliseconds)), milliseconds)
        self.assertEqual(parse_time("59.9995"), 60000)
        self.assertEqual(parse_time("03:12.45"), 192450)
        self.assertEqual(parse_time("01:02:03.456"), 3723456)

    def test_bad_timestamps(self):
        for value in ["", "NaN", "Infinity", "-2", "00:60:00", "00:00:61", "abc"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_time(value)

    def test_rejects_invalid_ranges_and_empty_text(self):
        cases = [[Caption(0, 0, "A")], [Caption(-1, 1000, "A")], [Caption(0, 1000, " ")],
                 [Caption(0, 1500, "A"), Caption(1000, 2000, "B")]]
        for captions in cases:
            with self.subTest(captions=captions), self.assertRaises(ValueError):
                validate_captions(captions)
        with self.assertRaises(ValueError):
            validate_captions([Caption(0, 3000, "A")], duration_ms=2000)

    def test_srt_unicode_and_blank_lines(self):
        content = to_srt([Caption(1250, 2500, " Hello\n\nनमस्ते "), Caption(2500, 3500, "Next")])
        self.assertEqual(content, "1\n00:00:01,250 --> 00:00:02,500\nHello\nनमस्ते\n\n2\n00:00:02,500 --> 00:00:03,500\nNext\n")

    def test_invalid_export_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "existing.srt"
            target.write_text("keep", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_srt([Caption(0, 0, "bad")], target)
            self.assertEqual(target.read_text(), "keep")

    def test_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "captions é.srt"
            captions = [Caption(0, 1000, "Hello")]
            self.assertEqual(export_srt(captions, target), target.resolve())
            self.assertEqual(target.read_text(), to_srt(captions))
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_ass_color_and_filter_validation(self):
        style = CaptionStyle(color="#FFFF00", background=True, outline=3).force_style()
        self.assertIn("PrimaryColour=&H0000FFFF", style)
        self.assertIn("BorderStyle=3", style)
        with self.assertRaises(ValueError):
            CaptionStyle(color="white',movie=bad").force_style()
        with self.assertRaises(ValueError):
            CaptionStyle(font_size=500).force_style()


class TranscriberTests(unittest.TestCase):
    def test_missing_model_never_attempts_network(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(transcriber, "MODEL_DIRECTORY", Path(directory)), \
                patch("urllib.request.urlopen", side_effect=AssertionError("Network forbidden")):
            with self.assertRaisesRegex(transcriber.TranscriptionError, "First-time setup"):
                transcriber.transcribe(Path("video.mp4"), "tiny", lambda message: None)

    def test_corrupt_model_rejected_before_whisper_import(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(transcriber, "MODEL_DIRECTORY", Path(directory)):
            (Path(directory) / "tiny.pt").write_bytes(b"incomplete")
            with self.assertRaisesRegex(transcriber.TranscriptionError, "incomplete"):
                transcriber.transcribe(Path("video.mp4"), "tiny", lambda message: None)

    def test_cpu_path_and_fp16_are_explicit(self):
        import hashlib
        from unittest.mock import Mock
        model = Mock()
        model.transcribe.return_value = {"segments": [{"start": 0.5, "end": 1.25, "text": " hello "}]}
        whisper = Mock()
        whisper.load_model.return_value = model
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(transcriber, "MODEL_DIRECTORY", Path(directory)), \
                patch.dict(transcriber.MODEL_HASHES, tiny=hashlib.sha256(b"fixture").hexdigest()), \
                patch.dict(sys.modules, whisper=whisper):
            checkpoint = Path(directory) / "tiny.pt"
            checkpoint.write_bytes(b"fixture")
            import wave
            wav = Path(directory) / "slice.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(b"\x01\x00" * 24000)
            with patch.object(transcriber, "extract_clip_audio", return_value=wav):
                captions = transcriber.transcribe(Path("video.mp4"), "tiny", lambda message: None)
            self.assertEqual(captions, [Caption(500, 1250, "hello")])
            whisper.load_model.assert_called_once_with(str(checkpoint), device="cpu")
            self.assertIs(model.transcribe.call_args.kwargs["fp16"], False)
            self.assertIs(model.transcribe.call_args.kwargs["word_timestamps"], True)


class FFmpegIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = FFmpegRuntime()
        cls.ffmpeg = cls.runtime.start()
        cls.temporary = tempfile.TemporaryDirectory(prefix="ClipsFlow's [é] ")
        cls.folder = Path(cls.temporary.name)
        cls.source = cls.folder / "input video.mp4"
        run_ffmpeg(cls.ffmpeg, ["-v", "error", "-f", "lavfi", "-i",
                               "color=c=0x24364a:s=320x240:r=10:d=2", "-f", "lavfi", "-i",
                               "sine=frequency=440:duration=2", "-c:v", "libx264", "-c:a", "aac",
                               "-shortest", str(cls.source)])
        cls.info = inspect_video(cls.ffmpeg, cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        cls.runtime.close()

    def test_whisper_ffmpeg_alias_works(self):
        self.assertTrue(shutil.which("ffmpeg"))
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True)
        self.assertEqual(result.returncode, 0)

    def test_metadata_and_thumbnail(self):
        self.assertEqual((self.info.width, self.info.height), (320, 240))
        self.assertEqual(self.info.duration_ms, 2000)
        self.assertTrue(self.info.has_audio)
        self.assertTrue(self.info.thumbnail.startswith(b"\xff\xd8"))

    def test_preview_extracts_selected_scene_with_special_paths(self):
        source = self.folder / "two scenes [é].mp4"
        run_ffmpeg(self.ffmpeg, ["-v", "error", "-f", "lavfi", "-i",
                               "color=red:s=80x60:r=10:d=1", "-f", "lavfi", "-i",
                               "color=blue:s=80x60:r=10:d=1", "-filter_complex",
                               "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
                               "-c:v", "libx264", str(source)])
        target = self.folder / "preview's [é] cache" / "selected frame.jpg"
        for timestamp, expected in [(0.25, "red"), (1.25, "blue")]:
            with self.subTest(scene=expected):
                self.assertEqual(extract_preview_frame(source, target, timestamp), target)
                self.assertTrue(target.read_bytes().startswith(b"\xff\xd8"))
                pixels = run_ffmpeg(self.ffmpeg, ["-v", "error", "-i", str(target),
                    "-frames:v", "1", "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
                r, g, b = pixels
                self.assertGreater(r if expected == "red" else b, 200)
                self.assertLess(b if expected == "red" else r, 30)
                self.assertEqual(list(target.parent.iterdir()), [target])

    def test_preview_failure_keeps_destination_and_cleans_partial_files(self):
        target = self.folder / "keep preview.jpg"
        target.write_bytes(b"previous frame")
        for timestamp in [-1, float("nan"), float("inf"), 20]:
            with self.subTest(timestamp=timestamp):
                self.assertIsNone(extract_preview_frame(self.source, target, timestamp))
                self.assertEqual(target.read_bytes(), b"previous frame")
        self.assertIsNone(extract_preview_frame(self.folder / "missing.mp4", target))
        self.assertIsNone(extract_preview_frame(self.source, self.source))
        with patch("media.subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 30)):
            self.assertIsNone(extract_preview_frame(self.source, target))
        self.assertFalse(any(p.name.startswith("clipsflow-frame-") for p in self.folder.iterdir()))
        self.assertEqual(target.read_bytes(), b"previous frame")

    def test_burn_in_changes_pixels_and_preserves_audio(self):
        target = self.folder / "output captioned.mp4"
        progress = []
        render_video(self.ffmpeg, self.info, [Caption(0, 1800, "ClipsFlow")],
                     CaptionStyle(font_size=42, color="#FFFF00", background=True), target, progress.append)
        rendered = inspect_video(self.ffmpeg, target)
        self.assertTrue(rendered.has_audio)
        # AAC encoder padding can extend the container by a few milliseconds.
        self.assertLessEqual(abs(rendered.duration_ms - 2000), 50)
        self.assertEqual(progress[-1], 1)
        # The generated source is blue; yellow pixels prove the subtitle filter
        # actually drew text rather than merely producing a valid MP4 container.
        frame = run_ffmpeg(self.ffmpeg, ["-v", "error", "-ss", "0.5", "-i", str(target),
                                       "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
        yellow = sum(r > 160 and g > 160 and b < 120 for r, g, b in zip(frame[0::3], frame[1::3], frame[2::3]))
        self.assertGreater(yellow, 50)

    def test_failed_render_preserves_destination(self):
        target = self.folder / "keep.mp4"
        target.write_bytes(b"previous output")
        with patch("exporter.subprocess.Popen", side_effect=OSError("fixture failure")):
            # Mock only Popen during the render launch, not the filter preflight.
            with patch("exporter.run_ffmpeg", return_value=SimpleNamespace(stdout=b" ... subtitles V->V")):
                with self.assertRaises(MediaError):
                    render_video(self.ffmpeg, self.info, [Caption(0, 1000, "Hi")],
                                 CaptionStyle(), target, lambda progress: None)
        self.assertEqual(target.read_bytes(), b"previous output")
        self.assertFalse(any(path.name.startswith(".clipsflow-") for path in self.folder.iterdir()))

    def test_source_cannot_be_replaced(self):
        with self.assertRaisesRegex(ValueError, "source video"):
            render_video(self.ffmpeg, self.info, [Caption(0, 1000, "Hi")],
                         CaptionStyle(), self.source, lambda progress: None)

    def test_silent_video_can_be_captioned(self):
        source = self.folder / "silent.mp4"
        run_ffmpeg(self.ffmpeg, ["-v", "error", "-i", str(self.source), "-c:v", "copy", "-an", str(source)])
        info = inspect_video(self.ffmpeg, source)
        self.assertFalse(info.has_audio)
        target = self.folder / "silent_captioned.mp4"
        render_video(self.ffmpeg, info, [Caption(0, 1000, "Silent film")], CaptionStyle(), target, lambda value: None)
        self.assertFalse(inspect_video(self.ffmpeg, target).has_audio)


class UIStateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from ui import ClipsFlowUI
        class PageDouble:
            def __init__(self):
                self.window = SimpleNamespace()
                self.overlay = []
                self.width = 1260
                self.controls = []
            def add(self, *controls):
                self.controls.extend(controls)
            def update(self):
                pass
        self.page = PageDouble()
        self.runtime = FFmpegRuntime()
        self.ui = ClipsFlowUI(self.page, self.runtime, self.runtime.session_dir / "brand_presets.json")

    def tearDown(self):
        self.runtime.close()

    async def test_normalized_edit_stays_focused_and_uses_same_preview_snapshot(self):
        ui = self.ui
        ui._complete("inspect", VideoInfo(Path("clip.mp4"), 1500, 320, 180, False, 0, b""))
        ui._complete("transcribe", [Caption(0, 500, "One"), Caption(600, 1300, "Two")])
        first, second = ui.rows.controls
        start, end = second.content.controls[0].controls[1:3]
        text = second.content.controls[1]
        text.value = "edited  words,"
        await text.on_change(SimpleNamespace(control=text))
        start.value = "01:23.456"
        await start.on_change(SimpleNamespace(control=start))
        await start.on_blur(SimpleNamespace(control=start))
        cue = ui._captions()[1]
        self.assertEqual((cue.start_ms, cue.end_ms), (1450, 1500))
        self.assertEqual([w.start_ms for w in cue.words], [1450, 1475])
        self.assertEqual(ui._preview_pending[-1], cue)
        self.assertIs(ui.rows.controls[1], second)
        self.assertTrue(second.content.controls[2].visible)
        self.assertEqual(end.value, "00:00:01,500")
        await first.content.controls[0].controls[-1].on_click(None)
        self.assertEqual(ui.rows.controls[0].key, second.key)
        self.assertEqual(ui.drafts[0].text, text.value)

    async def test_worker_failure_releases_controls_without_media_dependency_for_srt(self):
        ui = self.ui
        async def wait_for_completion():
            pump = asyncio.create_task(ui._pump())
            try:
                while ui.busy:
                    await asyncio.sleep(.01)
            finally:
                ui.closed = True
                await pump
        def fail():
            raise OSError("disk full")
        self.page.run_thread = lambda worker: worker()
        with patch("media.shutil.which", return_value=None):
            ui._submit("render", fail)
            self.assertFalse(ui.busy)
            self.assertIn("FFmpeg", ui.status.value)
            ui._submit("srt", fail)
            self.assertTrue(ui.busy)
            await asyncio.wait_for(wait_for_completion(), 2)
        self.assertFalse(ui.editor_content.disabled)
        self.assertEqual(ui.status.value, "disk full")

    async def test_layout_and_paginated_edits_serialize(self):
        for index in range(22):
            await self.ui._add_caption(None)
            self.ui.drafts[-1].text = f"Caption {index}"
        self.assertEqual(self.ui.page_index, 1)
        self.assertEqual(len(self.ui.rows.controls), 2)
        await self.ui._previous(None)
        self.ui.drafts[0].text = "Kept edit"
        await self.ui._next(None)
        await self.ui._previous(None)
        self.assertEqual(self.ui.drafts[0].text, "Kept edit")
        self.page.width = 800
        await self.ui._resize(None)
        for control in self.page.controls:
            control._build_add_commands(index={}, added_controls=[])
        self.page.width = 1260
        await self.ui._resize(None)
        self.assertIs(self.ui.body.content, self.ui.split)

    async def test_save_uses_in_app_dialog_and_cancel_keeps_captions(self):
        from unittest.mock import Mock
        self.page.open = Mock()
        self.page.close = Mock()
        await self.ui._add_caption(None)
        self.ui.drafts[0].text = "Keep this caption"
        await self.ui._save_srt(None)
        dialog = self.page.open.call_args.args[0]
        self.assertEqual(dialog.title.value, "Save captions")
        self.assertFalse(self.ui.busy)
        await dialog.actions[0].on_click(None)
        self.assertIsNone(self.ui.pending_save)
        self.assertEqual(self.ui.drafts[0].text, "Keep this caption")
        self.assertFalse(self.ui.busy)

    async def test_model_range_and_missing_checkpoint(self):
        from models_catalog import MODEL_LABELS
        self.assertEqual({option.key for option in self.ui.model.options}, set(MODEL_LABELS))
        self.assertIn("large-v3", MODEL_LABELS)
        self.assertIn("large-v3-turbo", MODEL_LABELS)
        with tempfile.TemporaryDirectory() as folder, patch.object(transcriber, "MODEL_DIRECTORY", Path(folder)):
            self.ui.model.value = "large-v3"
            self.ui.video = SimpleNamespace(has_audio=True)
            await self.ui._model_changed(None)
            self.assertTrue(self.ui.transcribe_button.disabled)
            self.assertIn("large-v3.pt", self.ui.model_notice.value)

    async def test_presets_update_controls_preview_and_export_style(self):
        self.assertEqual(self.ui.active_style["font_size"], 28)
        for name, size, preview_size, color, box in [("reels", 28, 12, "#FFFF00", False),
                                                     ("clean", 24, 12, "#FFFFFF", False),
                                                     ("box", 24, 12, "#FFFFFF", True)]:
            await self.ui._preset_handler(name)(None)
            self.assertEqual(self.ui.active_style, {"font_size": size, "color": color,
                                                    "outline": 2, "background": box,
                                                    "highlight_words": False, "highlight_color": "#FFFF00",
                                                    "casing": "original", "strip_trailing_punct": False,
                                                    "canvas_format": "vertical", "pos_x": .5, "pos_y": .82})
            self.assertEqual(self.ui.swatch_text.color, color)
            self.assertEqual(self.ui.preview_text.size, preview_size)
            self.assertEqual(len(self.ui.preview_text.style.shadow), 1)
            self.assertEqual(self.ui.preview_box.bgcolor, "#000000" if box else "transparent")
            style = CaptionStyle.from_mapping(self.ui.active_style).force_style()
            self.assertIn(f"FontSize={size}", style)
            self.assertIn(f"BorderStyle={3 if box else 1}", style)
        self.ui.color.value = "#00FFFF"
        self.assertIn("PrimaryColour=&H00FFFF00&", CaptionStyle.from_mapping(self.ui.active_style).force_style())

    async def test_individual_style_changes_are_immediate_without_frame_work(self):
        from unittest.mock import Mock
        self.page.update = Mock()
        self.page.run_thread = Mock()
        self.ui.font_size.value = 35
        self.ui.color.value = "#00FFFF"
        self.ui.outline.value = 0
        self.ui.box.value = True
        await self.ui.color.on_change(None)
        self.assertEqual(self.ui.preview_text.size, 12)
        self.assertEqual(self.ui.preview_text.color, "#00FFFF")
        self.assertEqual(self.ui.preview_text.style.shadow, [])
        self.assertEqual(self.ui.preview_box.bgcolor, "#000000")
        self.page.update.assert_called_once()
        self.page.run_thread.assert_not_called()

    async def test_caption_click_focus_edit_and_delete_update_preview(self):
        self.ui._complete("transcribe", [Caption(0, 1000, "First"), Caption(1000, 2000, "Second")])
        first, second = self.ui.rows.controls
        self.assertEqual(self.ui.preview_text.value, "First")
        await second.on_click(None)
        self.assertEqual(self.ui.preview_text.value, "Second")
        await first.content.controls[1].on_focus(None)
        self.assertEqual(self.ui.preview_text.value, "First")
        field = second.content.controls[1]
        field.value = "Live edit नमस्ते"
        await field.on_change(SimpleNamespace(control=field))
        self.assertEqual(self.ui.preview_text.value, field.value)
        self.assertEqual(self.ui.drafts[1].text, field.value)
        self.assertTrue(self.ui.dirty)
        await second.content.controls[0].controls[-1].on_click(None)
        self.assertEqual(self.ui.preview_text.value, "First")
        await self.ui.rows.controls[0].content.controls[0].controls[-1].on_click(None)
        self.assertEqual(self.ui.preview_text.value, "Sample Caption Preview")

    async def test_scene_selection_coalesces_and_ignores_stale_results(self):
        self.ui.video = VideoInfo(Path("fixture.mp4"), 3000, 320, 240, False, 0, b"")
        self.ui._complete("transcribe", [Caption(0, 1000, "First"), Caption(1000, 2000, "Second")])
        old_id = self.ui._preview_request_id
        await self.ui.rows.controls[1].on_click(None)
        new_id = self.ui._preview_request_id
        self.assertGreater(new_id, old_id)
        self.assertEqual(self.ui._preview_pending[:3], (new_id, self.ui.video, 1.0))
        field = self.ui.rows.controls[1].content.controls[1]
        field.value = "Text changes request matching libass pixels"
        await field.on_change(SimpleNamespace(control=field))
        self.assertGreater(self.ui._preview_request_id, new_id)
        new_id = self.ui._preview_request_id
        self.ui._accept_preview(old_id, (b"stale", 0, None))
        self.assertFalse(self.ui.preview_image.visible)
        self.ui._accept_preview(new_id, (b"current", 1.0, None))
        self.assertEqual(base64.b64decode(self.ui.preview_image.src_base64), b"current")
        self.assertFalse(self.ui.preview_placeholder.visible)
        self.ui._accept_preview(new_id, (None, 1.0, "fixture failure"))
        self.assertEqual(base64.b64decode(self.ui.preview_image.src_base64), b"current")
        self.assertIn("previous image may be out of date", self.ui.preview_hint.value)

    async def test_partial_timestamp_keeps_text_preview_and_invalidates_scene(self):
        self.ui.video = VideoInfo(Path("fixture.mp4"), 3000, 320, 240, False, 0, b"")
        self.ui._complete("transcribe", [Caption(0, 1000, "Keep editing")])
        old_id = self.ui._preview_request_id
        start = self.ui.rows.controls[0].content.controls[0].controls[1]
        start.value = "00:"
        await start.on_change(SimpleNamespace(control=start))
        self.assertEqual(self.ui.preview_text.value, "Keep editing")
        self.assertIsNone(self.ui._preview_pending)
        self.ui._accept_preview(old_id, (b"stale", 0, None))
        self.assertFalse(self.ui.preview_image.visible)
        self.assertIn("Correct the start time", self.ui.preview_hint.value)
        start.value = "0.5"
        await start.on_change(SimpleNamespace(control=start))
        self.assertEqual(self.ui._preview_pending[2], 0.5)

    async def test_video_replacement_resets_caption_and_clamps_short_clip_scene(self):
        self.ui.video = VideoInfo(Path("old.mp4"), 5000, 320, 240, False, 0, b"")
        self.ui._complete("transcribe", [Caption(0, 1000, "Old caption")])
        old_id = self.ui._preview_request_id
        self.ui._complete("inspect", VideoInfo(Path("new portrait.mp4"), 250, 1080, 1920,
                                               False, 0, b"first frame"))
        self.assertEqual(self.ui.preview_text.value, "Sample Caption Preview")
        self.assertEqual((self.ui._preview_pending[1].path, self.ui._preview_pending[2]), (Path("new portrait.mp4"), 0.0))
        self.ui._accept_preview(old_id, (b"wrong video", 0, None))
        self.assertEqual(base64.b64decode(self.ui.preview_image.src_base64), b"first frame")
        self.assertAlmostEqual(self.ui.preview_width / self.ui.preview_height, 1080 / 1920, delta=0.002)
        self.assertFalse(self.ui.preview_overlay.visible)
        self.assertEqual(self.ui.preview_image.fit.value, "contain")

    async def test_preview_worker_snapshots_edits_and_queues_ui_update(self):
        self.ui.video = VideoInfo(Path("fixture.mp4"), 3000, 320, 240, False, 0, b"")
        self.ui.executable = Path("ffmpeg")
        jobs = []
        self.page.run_thread = jobs.append
        self.ui._complete("transcribe", [Caption(0, 2000, "Original")])
        with patch("ui.render_caption_preview", return_value=b"test frame") as mocked:
            self.ui._start_preview_worker()
            mocked.assert_not_called()
            self.assertTrue(self.ui._preview_running)
            self.ui.drafts[0].text = "Edited while rendering"
            self.ui.font_size.value = 42
            self.ui.sync_preview()
            jobs.pop()()
        args = mocked.call_args.args
        self.assertEqual(args[2], "Original")
        self.assertEqual(args[3].font_size, 28)
        self.assertFalse(self.ui.preview_image.visible)
        event, request_id, result = self.ui.events.get_nowait()
        self.assertEqual(event, "preview")
        self.ui._accept_preview(request_id, result)
        self.assertFalse(self.ui.preview_image.visible)  # superseded request
        self.assertFalse(self.ui._preview_running)
        self.assertEqual(self.ui._preview_pending[3], "Edited while rendering")
        self.assertEqual(self.ui._preview_pending[4].font_size, 42)

    async def test_preview_queue_does_not_clear_render_busy_state(self):
        self.ui.busy = True
        self.ui.events.put(("preview", self.ui._preview_request_id, (b"frame", 1.0, None)))
        async def stop_pump(_):
            self.ui.closed = True
        with patch("ui.asyncio.sleep", side_effect=stop_pump):
            await self.ui._pump()
        self.assertTrue(self.ui.busy)
        self.assertTrue(self.ui.preview_image.visible)

    async def test_fonts_are_local_and_timestamp_fields_use_monospace(self):
        self.assertEqual(self.page.theme.font_family, "Inter")
        assets = Path(__file__).resolve().parents[1] / "assets"
        for relative in self.page.fonts.values():
            self.assertTrue((assets / relative).is_file())
            self.assertEqual((assets / relative).read_bytes()[:4], b"\x00\x01\x00\x00")
        await self.ui._add_caption(None)
        timing = self.ui.rows.controls[0].content.controls[0]
        self.assertEqual(timing.controls[1].text_style.font_family, "JetBrainsMono")
        self.assertEqual(timing.controls[2].text_style.font_family, "JetBrainsMono")

    async def test_invalid_edit_does_not_open_save_dialog(self):
        await self.ui._add_caption(None)
        await self.ui._save_srt(None)
        self.assertIsNone(self.ui.pending_save)
        self.assertIn("enter text", self.ui.status.value)

    async def test_formatting_away_all_cues_preserves_srt_and_unsaved_edits(self):
        self.ui._complete("transcribe", [Caption(0, 500, "...")])
        self.ui.strip_punct.value = True
        await self.ui._save_srt(None)
        self.assertIsNone(self.ui.pending_save)
        self.assertIn("No SRT entries", self.ui.status.value)
        self.assertTrue(self.ui.dirty)
        self.assertFalse(self.ui.busy)
        style = CaptionStyle.from_mapping(self.ui.active_style)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "existing.srt"
            destination.write_bytes(b"previous contents")
            with self.assertRaisesRegex(ValueError, "No SRT entries"):
                export_srt(self.ui._captions(), destination, style)
            self.assertEqual(destination.read_bytes(), b"previous contents")
            self.assertEqual(list(Path(folder).iterdir()), [destination])
            cues = [*self.ui._captions(), Caption(500, 1000, "Visible!")]
            export_srt(cues, destination, style)
            self.assertEqual(destination.read_text(), "1\n00:00:00,500 --> 00:00:01,000\nVisible!\n")

    async def test_adjacent_short_cues_import_edit_and_export(self):
        ui = self.ui
        ui._complete("inspect", VideoInfo(Path("clip.mp4"), 150, 320, 180, False, 0, b""))
        ui._complete("transcribe", [Caption(0, 30, "A"), Caption(30, 90, "B"), Caption(142, 150, "C")])
        self.assertEqual([(c.start_ms, c.end_ms) for c in ui._captions()], [(0, 50), (50, 100), (100, 150)])
        first, second = ui.rows.controls[:2]
        first.content.controls[0].controls[2].value = "0.03"
        second.content.controls[0].controls[1].value = "0.03"
        for value in [first.content.controls[0].controls[2], second.content.controls[0].controls[1]]:
            await value.on_change(SimpleNamespace(control=value))
        await first.content.controls[0].controls[2].on_blur(None)
        self.assertIs(ui.rows.controls[1], second)
        self.assertEqual(second.content.controls[0].controls[1].value, "00:00:00,050")
        with tempfile.TemporaryDirectory() as folder:
            output = export_srt(ui._captions(), Path(folder) / "adjacent.srt")
            self.assertIn("00:00:00,050 --> 00:00:00,100", output.read_text())
        with self.assertRaisesRegex(ValueError, "too short"):
            ui._complete("transcribe", [Caption(i, i + 1, str(i)) for i in range(4)])
        self.assertEqual([c.text for c in ui._captions()], ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
