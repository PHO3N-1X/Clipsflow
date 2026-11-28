from pathlib import Path
import array
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media import FFmpegRuntime, VideoInfo, extract_clip_audio, inspect_video, run_ffmpeg, validate_clip_range
from exporter import CaptionStyle, render_video, render_caption_preview
from subtitles import Caption, WordTiming


class RangeUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from ui import ClipsFlowUI
        self.runtime = FFmpegRuntime()
        self.page = SimpleNamespace(window=SimpleNamespace(), overlay=[], width=1260, add=Mock(), update=Mock())
        self.ui = ClipsFlowUI(self.page, self.runtime, self.runtime.session_dir / "brand_presets.json")
        self.ui._complete('inspect', VideoInfo(Path('video.mp4'), 10000, 640, 360, True, 0, b''))

    def tearDown(self):
        self.runtime.close()

    async def test_range_validation_reset_and_source_offset(self):
        ui = self.ui
        self.assertTrue(ui.clip_controls.visible)
        ui.clip_start.value, ui.clip_end.value = '2.25', '5.75'
        await ui._range_changed(None)
        self.assertEqual(ui._clip_range(), (2250, 5750))
        self.assertIn('03,500', ui.clip_length.value)
        self.assertEqual(ui._preview_pending[2], 2.25)
        ui._complete('transcribe', [Caption(500, 1500, 'Hello')])
        self.assertEqual(ui._preview_pending[2], 2.75)
        ui.clip_end.value = '11'
        await ui._range_changed(None)
        self.assertFalse(ui.range_valid)
        self.assertTrue(ui.render_button.disabled)
        with self.assertRaises(ValueError): ui._captions()
        await ui._reset_range(None)
        self.assertEqual(ui._clip_range(), (0, 10000))
        self.assertFalse(ui._range_matches())
        self.assertEqual(ui.drafts[0].text, 'Hello')
        ui.clip_start.value, ui.clip_end.value = '2.25', '5.75'
        await ui._range_changed(None)
        self.assertTrue(ui._range_matches())

    async def test_preview_keeps_highlighting_relative_and_freezes_offset(self):
        ui = self.ui
        ui.clip_start.value, ui.clip_end.value = '2', '5'
        await ui._range_changed(None)
        ui.reels_mode.value = True
        ui._complete('transcribe', [Caption(0, 1000, 'Hello', (WordTiming(0, 1000, 'Hello'),))])
        jobs = []
        self.page.run_thread = jobs.append
        ui.executable = Path('ffmpeg')
        with patch('ui.render_caption_preview', return_value=b'frame') as renderer:
            ui._start_preview_worker()
            ui.clip_start_ms = 3000
            jobs.pop()()
        self.assertEqual(renderer.call_args.args[4], 2.5)
        self.assertEqual(renderer.call_args.kwargs['caption_time'], .5)


class TrimIntegrationTests(unittest.TestCase):
    def test_invalid_ranges(self):
        for start, end in [(2, 2), (-1, 2), (3, 2), (0, 11), (float('nan'), 3)]:
            with self.assertRaises(ValueError): validate_clip_range(start, end, 10)

    def test_non_keyframe_cut_audio_pulse_and_caption_alignment(self):
        runtime = FFmpegRuntime()
        exe = runtime.start()
        try:
            with tempfile.TemporaryDirectory(prefix="trim's [é] ") as folder:
                work = Path(folder)
                source = work / 'long source.mp4'
                run_ffmpeg(exe, ['-v','error','-f','lavfi','-i','testsrc2=s=320x180:r=20:d=3',
                    '-f','lavfi','-i',r'aevalsrc=if(between(t\,1.5\,1.6)\,0.7*sin(2*PI*440*t)\,0):s=16000:d=3',
                    '-c:v','libx264','-g','200','-sc_threshold','0','-c:a','aac', str(source)])
                info = inspect_video(exe, source)
                start, end = 1.15, 2.25
                wav = extract_clip_audio(exe, source, work / 'slice.wav', start, end)
                with wave.open(str(wav)) as stream:
                    self.assertEqual((stream.getnchannels(), stream.getframerate(), stream.getnframes()), (1,16000,17600))
                    samples = array.array('h', stream.readframes(stream.getnframes()))
                def onset(values):
                    return next(i/16000 for i,v in enumerate(values) if abs(v)>3000)
                self.assertAlmostEqual(onset(samples), .35, delta=.012)
                caption = Caption(200, 600, 'CUT', (WordTiming(200,600,'CUT'),))
                style = CaptionStyle(font_size=60, highlight_words=True)
                target = work / 'clip.mp4'
                render_video(exe, info, [caption], style, target, lambda _:None, start, end)
                result = inspect_video(exe, target)
                self.assertTrue(result.has_audio)
                self.assertAlmostEqual(result.duration_ms, 1100, delta=51)
                audio = run_ffmpeg(exe, ['-v','error','-i',str(target),'-vn','-ar','16000','-ac','1','-f','s16le','-']).stdout
                self.assertAlmostEqual(onset(array.array('h', audio)), .35, delta=.02)
                def pixels(path, t):
                    return run_ffmpeg(exe, ['-v','error','-ss',str(t),'-i',str(path),'-frames:v','1',
                        '-f','rawvideo','-pix_fmt','rgb24','-']).stdout
                # First decoded frame comes from the requested non-keyframe, not the preceding GOP.
                a,b = pixels(source,start), pixels(target,0)
                self.assertLess(sum(abs(x-y) for x,y in zip(a[:320*60*3],b[:320*60*3]))/(320*60*3), 6)
                # Compare burned glyphs against a preview whose source time includes the offset.
                png = work/'preview.png'
                png.write_bytes(render_caption_preview(exe, info, caption.text, style, start+.3, 320,
                                                       caption=caption, caption_time=.3))
                def lime(data):
                    return sum(150<r<225 and g>r+8 and g>180 and b<140
                               for r,g,b in zip(data[0::3],data[1::3],data[2::3]))
                # Source is multicolored: compare the bottom caption region only.
                region = 320*145*3
                preview_count=lime(pixels(png,0)[region:])
                output_count=lime(pixels(target,.3)[region:])
                self.assertGreater(preview_count, 5)
                self.assertAlmostEqual(preview_count, output_count, delta=35)
        finally:
            runtime.close()

if __name__ == '__main__': unittest.main()
