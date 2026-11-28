"""Real FFmpeg pixel checks for preview/export agreement and 720p scaling."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_caption_preview, render_video
from media import FFmpegRuntime, inspect_video, run_ffmpeg
from subtitles import Caption


class PreviewRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = FFmpegRuntime()
        cls.ffmpeg = cls.runtime.start()
        cls.temporary = tempfile.TemporaryDirectory(prefix="ClipsFlow's [é] preview ")
        cls.folder = Path(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        cls.runtime.close()

    def video(self, width, height):
        source = self.folder / f"source {width}x{height}.mp4"
        if not source.exists():
            run_ffmpeg(self.ffmpeg, ["-v", "error", "-f", "lavfi", "-i",
                       f"color=c=0x24364a:s={width}x{height}:r=4:d=1",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)])
        return inspect_video(self.ffmpeg, source)

    def pixels(self, path, width, height):
        return run_ffmpeg(self.ffmpeg, ["-v", "error", "-ss", "0", "-i", str(path),
            "-frames:v", "1", "-vf", f"scale={width}:{height}:flags=lanczos,setsar=1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout

    def yellow_bounds(self, pixels, width):
        indices = [i for i, (r, g, b) in enumerate(zip(pixels[0::3], pixels[1::3], pixels[2::3]))
                   if r > 150 and g > 150 and b < 110]
        self.assertTrue(indices, "No yellow caption pixels found")
        xs, ys = [i % width for i in indices], [i // width for i in indices]
        rows = sorted(set(ys))
        lines = 1 + sum(b - a > 2 for a, b in zip(rows, rows[1:]))
        return (min(xs), min(ys), max(xs), max(ys)), lines

    def test_long_caption_preview_matches_export_and_stays_inside_edges(self):
        text = ("A clear caption stays inside the video edges, wraps naturally across several lines, "
                "and keeps the same font, outline, and placement in the preview and the finished video.")
        for width, height, box in [(1080, 720, False), (720, 1280, False), (720, 720, True)]:
            with self.subTest(size=(width, height), box=box):
                video = self.video(width, height)
                # Center this deliberately long block: explicit placement now anchors
                # its middle, rather than fixing its bottom at a margin.
                style = CaptionStyle(font_size=36, background=box, pos_y=.5)
                png = self.folder / f"preview {width}x{height}.png"
                png.write_bytes(render_caption_preview(self.ffmpeg, video, text, style, 0.0, width))
                self.assertEqual(struct.unpack('>II', png.read_bytes()[16:24]), (width, height))
                target = self.folder / f"captioned {width}x{height}.mp4"
                render_video(self.ffmpeg, video, [Caption(0, 900, text)], style, target, lambda _: None)
                preview_bounds, preview_lines = self.yellow_bounds(self.pixels(png, width, height), width)
                export_bounds, export_lines = self.yellow_bounds(self.pixels(target, width, height), width)
                self.assertGreaterEqual(preview_lines, 3)
                self.assertEqual(preview_lines, export_lines)
                # H.264 is lossy; glyph-edge color thresholds can shift a pixel.
                for a, b in zip(preview_bounds, export_bounds):
                    self.assertLessEqual(abs(a - b), 2)
                for bounds in (preview_bounds, export_bounds):
                    left, top, right, bottom = bounds
                    self.assertGreaterEqual(left, int(width * 0.06) - 2)
                    self.assertLess(right, width - int(width * 0.06) + 2)
                    self.assertGreater(top, 0)
                    self.assertLess(bottom, height - int(height * 0.06) + 2)

    def test_720_1080_and_4k_keep_relative_caption_size(self):
        normalized_bounds = []
        for width, height in [(1280, 720), (1920, 1080), (3840, 2160)]:
            video = self.video(width, height)
            png = self.folder / f"normalized {height}.png"
            png.write_bytes(render_caption_preview(self.ffmpeg, video, "Same relative size",
                                                   CaptionStyle(font_size=36), 0.0, 640))
            self.assertEqual(struct.unpack('>II', png.read_bytes()[16:24]), (640, 360))
            bounds, lines = self.yellow_bounds(self.pixels(png, 640, 360), 640)
            self.assertEqual(lines, 1)
            normalized_bounds.append(bounds)
        for bounds in normalized_bounds[1:]:
            for a, b in zip(normalized_bounds[0], bounds):
                self.assertLessEqual(abs(a - b), 2)

    def test_metadata_and_preview_follow_phone_rotation(self):
        original = self.video(320, 180)
        rotated = self.folder / "rotated phone.mp4"
        run_ffmpeg(self.ffmpeg, ["-v", "error", "-display_rotation", "90",
                                "-i", str(original.path), "-c", "copy", str(rotated)])
        info = inspect_video(self.ffmpeg, rotated)
        self.assertEqual((info.width, info.height), (180, 320))
        png = render_caption_preview(self.ffmpeg, info, "Phone", CaptionStyle(), 0.0, 180)
        self.assertEqual(struct.unpack('>II', png[16:24]), (180, 320))
        target = self.folder / "phone_captioned.mp4"
        render_video(self.ffmpeg, info, [Caption(0, 900, "Phone")], CaptionStyle(), target, lambda _: None)
        final = inspect_video(self.ffmpeg, target)
        self.assertEqual((final.width, final.height), (180, 320))

    def test_anamorphic_pixels_are_normalized_for_preview_and_export(self):
        original = self.video(320, 240)
        source = self.folder / "anamorphic.mp4"
        run_ffmpeg(self.ffmpeg, ["-v", "error", "-i", str(original.path), "-vf", "setsar=2/1",
                                "-c:v", "libx264", str(source)])
        info = inspect_video(self.ffmpeg, source)
        self.assertEqual((info.width, info.height), (320, 240))
        self.assertEqual((info.render_width, info.render_height), (640, 240))
        png = render_caption_preview(self.ffmpeg, info, "Wide", CaptionStyle(), 0.0, 320)
        self.assertEqual(struct.unpack('>II', png[16:24]), (320, 120))
        target = self.folder / "anamorphic_captioned.mp4"
        render_video(self.ffmpeg, info, [Caption(0, 900, "Wide")], CaptionStyle(), target, lambda _: None)
        final = inspect_video(self.ffmpeg, target)
        self.assertEqual((final.width, final.height, final.sar_num, final.sar_den), (640, 240, 1, 1))

    def test_preview_cache_removed_after_failure(self):
        import exporter
        video = self.video(320, 240)
        real_filter = exporter.subtitle_filter
        directories = []
        def capture(work, *args):
            directories.append(work)
            return real_filter(work, *args)
        with patch('exporter.subtitle_filter', side_effect=capture), \
             patch('exporter.run_ffmpeg', side_effect=OSError('fixture failure')):
            with self.assertRaises(OSError):
                render_caption_preview(self.ffmpeg, video, "Hello", CaptionStyle(), 0.0, 260)
        self.assertTrue(directories)
        self.assertFalse(directories[0].exists())

    def test_preview_at_end_of_short_clip_and_empty_edit(self):
        video = self.video(320, 240)  # final frame PTS is 0.75s; duration is 1s
        for text in ("Last frame", ""):
            with self.subTest(text=text):
                png = render_caption_preview(self.ffmpeg, video, text, CaptionStyle(), 0.99, 260)
                self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertEqual(struct.unpack('>II', png[16:24]), (260, 195))


if __name__ == '__main__':
    unittest.main()
