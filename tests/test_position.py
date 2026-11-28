"""Normalized placement, drag behavior, and real libass preview/export coordinates."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_video, render_caption_preview, to_highlight_ass
from media import FFmpegRuntime, VideoInfo, canvas_dimensions, inspect_video, run_ffmpeg
from subtitles import Caption, WordTiming, to_srt


class PositionUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from ui import ClipsFlowUI
        self.runtime=FFmpegRuntime()
        self.page=SimpleNamespace(window=SimpleNamespace(),overlay=[],width=1260,height=900,add=Mock(),update=Mock())
        self.ui=ClipsFlowUI(self.page, self.runtime, self.runtime.session_dir / "brand_presets.json")

    def tearDown(self):self.runtime.close()

    async def test_presets_sliders_drag_clamping_and_center_escape(self):
        ui=self.ui
        self.assertEqual((ui.pos_x,ui.pos_y),(.5,.82))
        await ui._position_preset(.92)(None)
        self.assertEqual(ui.position_y.value,92)
        self.assertEqual(ui.position_y.max,92)
        await ui._position_preset(.5)(None)
        await ui.position_gesture.on_pan_start(None)
        # Keep an unsnapped accumulator: small deltas must eventually escape center.
        delta=SimpleNamespace(delta_x=ui.preview_width*.009,delta_y=0)
        await ui.position_gesture.on_pan_update(delta)
        self.assertEqual(ui.pos_x,.5)
        self.assertTrue(ui.position_guide.visible)
        await ui.position_gesture.on_pan_update(delta)
        await ui.position_gesture.on_pan_update(delta)
        self.assertAlmostEqual(ui.pos_x,.527)
        self.assertFalse(ui.position_guide.visible)
        await ui.position_gesture.on_pan_update(SimpleNamespace(delta_x=-10000,delta_y=10000))
        self.assertEqual((ui.pos_x,ui.pos_y),(.08,.92))
        self.assertEqual((ui.position_x.value,ui.position_y.value),(8,92))
        await ui.position_gesture.on_pan_end(None)
        self.assertFalse(ui.position_marker.visible)
        ui.position_x.value=34
        await ui.position_x.on_change(SimpleNamespace(control=ui.position_x))
        self.assertEqual(ui.pos_x,.34)
        ui.left._build_add_commands(index={},added_controls=[])

    async def test_canvas_and_style_keep_position_and_drag_job_finishes(self):
        ui=self.ui
        ui._complete('inspect',VideoInfo(Path('video.mp4'),3000,640,360,True,0,b''))
        ui._complete('transcribe',[Caption(0,1000,'MOVE')])
        ui.pos_x,ui.pos_y=.25,.35
        ui.canvas_format.value='square'
        await ui._preset_handler('box')(None)
        self.assertEqual((ui.pos_x,ui.pos_y),(.25,.35))
        self.assertEqual(ui._preview_pending[4].pos_x,.25)
        await ui._position_drag_start(None)
        old=ui._preview_request_id
        ui._preview_running=True
        await ui._position_drag_update(SimpleNamespace(delta_x=15,delta_y=10))
        self.assertEqual(ui._preview_request_id,old)
        ui._accept_preview(old,(b'previous drag frame',0,None))
        self.assertFalse(ui._preview_running)
        await ui._position_drag_end(None)
        self.assertGreater(ui._preview_request_id,old)
        self.assertEqual(ui._preview_pending[4].pos_x,ui.pos_x)


class PositionRenderingTests(unittest.TestCase):
    def test_ass_position_is_center_anchor_for_plain_and_highlighted_text(self):
        caption=Caption(0,500,'MOVE',(WordTiming(0,500,'MOVE'),))
        for mode in ('original','vertical','square'):
            for highlight in (False,True):
                style=CaptionStyle(canvas_format=mode,pos_x=.25,pos_y=.8,highlight_words=highlight)
                w,h=canvas_dimensions(VideoInfo(Path('s.mp4'),1000,640,360,False,0,b''),mode)
                ass=to_highlight_ass([caption],style,w,h)
                self.assertIn(r'{\an5\pos('+f'{round(.25*w)},{round(.8*h)}'+')}',ass)
                self.assertIn('Alignment=5',style.force_style(w,h))
        self.assertNotIn('pos(',to_srt([caption]))
        for value in (float('nan'),float('inf'),-0.1,1.1):
            with self.assertRaises(ValueError):CaptionStyle(pos_x=value).force_style()

    def test_real_positions_wrapping_and_preview_export_parity(self):
        runtime=FFmpegRuntime();exe=runtime.start()
        try:
            with tempfile.TemporaryDirectory(prefix="Placement's [é] ") as folder:
                work=Path(folder);source=work/'source.mp4'
                run_ffmpeg(exe,['-v','error','-f','lavfi','-i','color=c=0x24364a:s=640x360:r=10:d=1',
                                '-c:v','libx264',str(source)])
                video=inspect_video(exe,source)
                def pixels(path,w,h):
                    return run_ffmpeg(exe,['-v','error','-i',str(path),'-frames:v','1',
                        '-vf',f'scale={w}:{h}:flags=lanczos','-f','rawvideo','-pix_fmt','rgb24','-']).stdout
                def bounds(data,w):
                    points=[(i%w,i//w) for i,(r,g,b) in enumerate(zip(data[0::3],data[1::3],data[2::3]))
                            if r>150 and g>150 and b<110]
                    self.assertTrue(points)
                    return tuple(fn(p[d] for p in points) for fn,d in ((min,0),(min,1),(max,0),(max,1)))
                for mode in ('original','vertical','square'):
                    cw,ch=canvas_dimensions(video,mode);pw=270;ph=round(pw*ch/cw)
                    reference=None
                    for x,y in ((.5,.5),(.2,.3),(.8,.7)):
                        style=CaptionStyle(canvas_format=mode,font_size=28,pos_x=x,pos_y=y,
                                           highlight_words=x==.8,highlight_color='#FFFF00')
                        caption=Caption(0,700,'MOVE',(WordTiming(0,700,'MOVE'),))
                        png=work/'preview.png';mp4=work/'output.mp4'
                        png.write_bytes(render_caption_preview(exe,video,caption.text,style,0,pw,caption=caption))
                        render_video(exe,video,[caption],style,mp4,lambda _:None)
                        a,b=bounds(pixels(png,pw,ph),pw),bounds(pixels(mp4,pw,ph),pw)
                        for first,second in zip(a,b):self.assertLessEqual(abs(first-second),2)
                        center=((a[0]+a[2])/2,(a[1]+a[3])/2)
                        if reference is None:reference=center
                        else:
                            self.assertAlmostEqual(center[0]-reference[0],(x-.5)*pw,delta=2)
                            self.assertAlmostEqual(center[1]-reference[1],(y-.5)*ph,delta=2)
                    text='one two three four five six seven eight'
                    for x in (.2,.8):
                        style=CaptionStyle(canvas_format=mode,font_size=28,pos_x=x,pos_y=.5)
                        png.write_bytes(render_caption_preview(exe,video,text,style,0,pw))
                        box=bounds(pixels(png,pw,ph),pw)
                        self.assertGreaterEqual(box[0],pw*.06-2)
                        self.assertLessEqual(box[2],pw*.94+2)
        finally:runtime.close()

if __name__=='__main__':unittest.main()
