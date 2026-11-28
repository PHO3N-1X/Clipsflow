"""Canvas geometry, shared rendering pixels, and asynchronous UI selection."""
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_caption_preview, render_video, subtitle_filter
from media import FFmpegRuntime, VideoInfo, canvas_dimensions, inspect_video, run_ffmpeg
from subtitles import Caption, WordTiming


class CanvasUITests(unittest.IsolatedAsyncioTestCase):
    async def test_canvas_change_preserves_trim_and_caption_edits_rejects_old_preview(self):
        from ui import ClipsFlowUI
        runtime = FFmpegRuntime()
        try:
            page = SimpleNamespace(window=SimpleNamespace(), overlay=[], width=1260, height=900,
                                   add=Mock(), update=Mock())
            ui = ClipsFlowUI(page, runtime, runtime.session_dir / "brand_presets.json")
            self.assertEqual(ui.canvas_format.value, 'vertical')
            ui._complete('inspect', VideoInfo(Path('clip.mp4'), 5000, 640, 360, True, 0, b''))
            ui.clip_start.value, ui.clip_end.value = '1', '4'
            await ui._range_changed(None)
            ui._complete('transcribe', [Caption(0, 1000, 'Keep my edit')])
            old_request = ui._preview_request_id
            ui.canvas_format.value = 'square'
            await ui.canvas_format.on_change(None)
            self.assertEqual(ui.thumbnail.width, ui.thumbnail.height)
            self.assertEqual(ui._clip_range(), (1000, 4000))
            self.assertEqual(ui._captions()[0].text, 'Keep my edit')
            self.assertEqual(ui._preview_pending[4].canvas_format, 'square')
            ui._accept_preview(old_request, (b'obsolete', 0, None))
            self.assertFalse(ui.preview_image.visible)
            ui.canvas_format.value = 'original'
            await ui.canvas_format.on_change(None)
            self.assertAlmostEqual(ui.preview_width / ui.preview_height, 16/9, delta=.01)
            self.assertLess(ui.thumbnail.height, 240)
            ui.canvas_format.value = 'vertical'
            await ui.canvas_format.on_change(None)
            self.assertAlmostEqual(ui.thumbnail.height, 250, delta=2)
            self.assertAlmostEqual(ui.preview_width / ui.preview_height, 9/16, delta=.003)
            ui.left._build_add_commands(index={}, added_controls=[])
        finally:
            runtime.close()


class CanvasRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = FFmpegRuntime()
        cls.exe = cls.runtime.start()
        cls.temp = tempfile.TemporaryDirectory(prefix="Canvas's [é] ")
        cls.folder = Path(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        cls.runtime.close()

    def test_invalid_format_and_original_even_dimensions(self):
        info = VideoInfo(Path('odd.mp4'), 1000, 319, 179, False, 0, b'')
        self.assertEqual(canvas_dimensions(info, 'original'), (320,180))
        self.assertEqual(canvas_dimensions(info, 'vertical'), (1080,1920))
        self.assertEqual(canvas_dimensions(info, 'square'), (1080,1080))
        with self.assertRaises(ValueError): CaptionStyle(canvas_format='bad').force_style()

    def pixels(self, path, timestamp, width, height):
        return run_ffmpeg(self.exe, ['-v','error','-ss',str(timestamp),'-i',str(path),'-frames:v','1',
            '-vf',f'scale={width}:{height}:flags=lanczos,setsar=1', '-f','rawvideo','-pix_fmt','rgb24','-']).stdout

    def bounds(self, data, width, kind):
        points=[]
        for i,(r,g,b) in enumerate(zip(data[0::3],data[1::3],data[2::3])):
            matches = (b > r+25 and g > r+8) if kind=='blue' else (r>150 and g>150 and b<110)
            if matches: points.append((i%width,i//width))
        self.assertTrue(points, kind)
        return tuple(fn(p[d] for p in points) for fn,d in ((min,0),(min,1),(max,0),(max,1)))

    def test_padding_caption_bounds_and_export_parity_for_all_formats(self):
        cases=[(640,360,'vertical','1/1'), (640,360,'square','1/1'),
               (180,320,'square','1/1'), (640,360,'original','1/1'),
               (320,240,'vertical','4/3')]
        for number,(width,height,mode,sar) in enumerate(cases):
            with self.subTest(source=(width,height),format=mode,sar=sar):
                source=self.folder/f'source {number}.mp4'
                run_ffmpeg(self.exe, ['-v','error','-f','lavfi','-i',f'color=c=0x24364a:s={width}x{height}:r=10:d=1.5',
                    '-f','lavfi','-i','sine=frequency=440:duration=1.5','-vf',f'setsar={sar}',
                    '-c:v','libx264','-c:a','aac',str(source)])
                info=inspect_video(self.exe,source)
                style=CaptionStyle(font_size=36, canvas_format=mode, background=number==1,
                                   highlight_words=number==4, highlight_color='#FFFF00')
                text='A clear caption stays inside the chosen canvas'
                words=tuple(WordTiming(i*50,(i+1)*50,w) for i,w in enumerate(text.split()))
                caption=Caption(0,500,text,words)
                target=self.folder/f'output {number}.mp4'
                render_video(self.exe,info,[caption],style,target,lambda _:None,.5,1.1)
                out=inspect_video(self.exe,target)
                cw,ch=canvas_dimensions(info,mode)
                self.assertEqual((out.width,out.height),(cw,ch))
                self.assertTrue(out.has_audio)
                self.assertAlmostEqual(out.duration_ms,600,delta=101)
                pw=270; ph=round(pw*ch/cw)
                png=self.folder/f'preview {number}.png'
                png.write_bytes(render_caption_preview(self.exe,info,text,style,.6,pw,
                                                       caption=caption,caption_time=.1))
                self.assertEqual(struct.unpack('>II',png.read_bytes()[16:24]),(pw,ph))
                preview=self.pixels(png,0,pw,ph); output=self.pixels(target,.1,pw,ph)
                for kind in ('blue','yellow'):
                    a,b=self.bounds(preview,pw,kind),self.bounds(output,pw,kind)
                    for x,y in zip(a,b):self.assertLessEqual(abs(x-y),2)
                blue=self.bounds(preview,pw,'blue')
                expected_scale=min(pw/info.square_width,ph/info.height)
                self.assertAlmostEqual(blue[2]-blue[0]+1,info.square_width*expected_scale,delta=3)
                # Caption may occlude bottom pixels, but outer content edges stay centered.
                self.assertAlmostEqual(blue[0]+blue[2],pw-1,delta=3)
                if mode!='original':
                    for actual,expected in zip(preview[:3],(38,28,21)):
                        self.assertLessEqual(abs(actual-expected),4)
                yellow=self.bounds(preview,pw,'yellow')
                self.assertGreaterEqual(yellow[0],pw*.06-2)
                self.assertLessEqual(yellow[2],pw*.94+2)
                with tempfile.TemporaryDirectory() as work:
                    vf=subtitle_filter(Path(work),info,[caption],style)
                    self.assertIn(f'PlayResX={cw},PlayResY={ch}',vf)
                    if style.highlight_words:
                        ass=(Path(work)/'captions.ass').read_text()
                        self.assertIn(f'PlayResY: {ch}',ass)
                        self.assertIn(f'PlayResX: {cw}',ass)

if __name__=='__main__':unittest.main()
