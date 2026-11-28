from pathlib import Path
import array
import asyncio
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, AsyncMock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_playback_preview, render_caption_preview
from media import FFmpegRuntime, VideoInfo, inspect_video, run_ffmpeg, MediaError
from subtitles import Caption, WordTiming
import flet as ft
from playback import player_time


class PlaybackStateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from ui import ClipsFlowUI
        self.runtime=FFmpegRuntime()
        self.page=SimpleNamespace(window=SimpleNamespace(),overlay=[],width=1260,height=900,add=Mock(),update=Mock())
        self.ui=ClipsFlowUI(self.page, self.runtime, self.runtime.session_dir / "brand_presets.json")
        self.ui.executable=Path('ffmpeg')
        self.ui._complete('inspect',VideoInfo(Path('source.mp4'),5000,640,360,True,0,b''))
        self.ui._complete('transcribe',[Caption(0,1000,'First'),Caption(1500,2500,'Second')])

    def tearDown(self):
        self.ui.close_player();self.runtime.close()

    def native_ready(self):
        ui=self.ui
        ui.player.play=Mock();ui.player.pause=Mock();ui.player.seek=Mock()
        ui.player.is_playing_async=AsyncMock(return_value=True)
        ui.player.is_completed_async=AsyncMock(return_value=False)
        ui._player_ready=True;ui.player.visible=True

    async def test_play_pause_seek_gaps_end_and_resume(self):
        ui=self.ui;self.native_ready()
        await ui._toggle_playback(None)
        self.assertTrue(ui.is_playing)
        ui.player.play.assert_called_once()
        ui.transport_slider.value=1.2
        await ui._transport_scrubbed(SimpleNamespace(control=ui.transport_slider))
        self.assertFalse(ui.is_playing)
        self.assertEqual(ui.play_button.tooltip, "Play")
        self.assertIsNone(ui.selected_draft)
        self.assertIsNone(ui._preview_pending)
        self.assertTrue(ui.resume_after_scrub)
        ui.player.pause.assert_called_once()
        self.assertEqual(ui.transport_clock.value,'00:01.2 / 00:05.0')
        await ui._transport_seek_finished(SimpleNamespace(control=ui.transport_slider))
        ui.player.seek.assert_called_with(1200)
        self.assertTrue(ui.is_playing)
        await ui._player_completed(SimpleNamespace(control=ui.player, data="false"))
        self.assertTrue(ui.is_playing)
        await ui._player_completed(SimpleNamespace(control=ui.player, data="true"))
        self.assertTrue(ui.is_playing)  # stale completion from before the seek
        ui.player.is_completed_async.return_value = True
        await ui._player_completed(SimpleNamespace(control=ui.player, data="true"))
        self.assertFalse(ui.is_playing)
        self.assertEqual(ui.playback_position_ms,5000)
        self.assertTrue(ui.player.visible)
        await ui._toggle_playback(None)
        ui.player.seek.assert_called_with(0)

    async def test_paused_seek_coalesces_and_keeps_event_release_value(self):
        ui = self.ui
        self.native_ready()
        await ui._begin_seek(None)
        for value in ("0.9", "1.1", "1.95"):
            await ui._transport_scrubbed(SimpleNamespace(control=ui.transport_slider, data=value))
        ui.player.seek.assert_not_called()
        self.assertEqual(ui.selected_draft.text, "Second")
        await ui._transport_seek_finished(SimpleNamespace(control=ui.transport_slider, data="2.1"))
        ui.player.seek.assert_called_once_with(2100)
        ui.player.play.assert_not_called()
        self.assertFalse(ui.is_playing)
        self.assertFalse(ui.is_scrubbing)
        self.assertEqual(ui.transport_clock.value, "00:02.1 / 00:05.0")

    async def test_old_position_reply_cannot_undo_completed_seek(self):
        ui = self.ui
        self.native_ready()
        await ui._toggle_playback(None)
        async def delayed_position(*args, **kwargs):
            await ui._transport_scrubbed(SimpleNamespace(control=ui.transport_slider, data="2.2"))
            await ui._transport_seek_finished(SimpleNamespace(control=ui.transport_slider, data="2.3"))
            ui.closed = True
            return "200"
        ui.player.invoke_method_async = delayed_position
        await ui._player_loop()
        self.assertEqual(ui.playback_position_ms, 2300)
        self.assertTrue(ui.is_playing)

    async def test_revisiting_paused_frame_uses_cache_after_rapid_drag(self):
        ui = self.ui
        ui.page.run_thread = lambda work: work()
        event = lambda value: SimpleNamespace(control=ui.transport_slider, data=str(value))
        with patch("ui.render_caption_preview", return_value=b"frame") as render:
            await ui._transport_seek_finished(event(1.7))
            ui._start_preview_worker()
            _, request, result = ui.events.get_nowait()
            ui._accept_preview(request, result)
            await ui._transport_scrubbed(event(2.1))
            await ui._transport_scrubbed(event(2.2))
            self.assertAlmostEqual(ui._preview_pending[2], 2.2)
            await ui._transport_seek_finished(event(1.7))
            self.assertIsNone(ui._preview_pending)
            self.assertTrue(ui.preview_image.visible)
            self.assertFalse(ui.is_playing)
            render.assert_called_once()

    async def test_prewarm_builds_once_before_play(self):
        ui = self.ui
        def render(exe, video, captions, style, path, start, end, cancel):
            path.write_bytes(b"preview")
            return path
        ui._warm_due = 0
        with patch("playback.render_playback_preview", side_effect=render) as encode:
            poll = asyncio.create_task(ui._player_loop())
            try:
                _, revision, path = await asyncio.to_thread(ui.events.get, True, 3)
                self.assertTrue(ui.transport_notice.visible)
                self.assertIn("background", ui.transport_notice.value)
                ui._accept_player_result(revision, path)
                await ui._toggle_playback(None)
                self.assertIn("queued", ui.transport_notice.value)
                await ui._toggle_playback(None)
                ui.player.seek, ui.player.play = Mock(), Mock()
                await ui._player_loaded(SimpleNamespace(control=ui.player))
                self.assertFalse(ui.transport_notice.visible)
                ui.player.play.assert_not_called()
                await ui._toggle_playback(None)
                ui.player.play.assert_called_once()
                encode.assert_called_once()
            finally:
                ui.closed = True
                await poll

    async def test_prewarmed_unstyled_video_survives_irrelevant_style_edits(self):
        ui = self.ui
        ui._complete("inspect", VideoInfo(Path("new.mp4"), 5000, 320, 240, True, 0, b""))
        ui._sync_transport()
        self.native_ready()
        revision = ui._player_revision
        ui.font_size.value = 46
        ui.sync_preview()
        self.assertEqual(ui._player_revision, revision)
        self.assertTrue(ui._player_ready)
        ui.canvas_format.value = "square"
        ui.sync_preview()
        self.assertGreater(ui._player_revision, revision)
        self.assertFalse(ui._player_ready)

    async def test_drag_to_end_and_restart(self):
        ui = self.ui
        self.native_ready()
        await ui._toggle_playback(None)
        await ui._transport_scrubbed(SimpleNamespace(control=ui.transport_slider, data="4"))
        self.assertTrue(ui.resume_after_scrub)
        self.assertEqual(ui.play_button.tooltip, "Play")
        await ui._transport_seek_finished(SimpleNamespace(control=ui.transport_slider, data="7"))
        self.assertFalse(ui.is_playing)
        self.assertFalse(ui.resume_after_scrub)
        self.assertEqual(ui.playback_position_ms, 5000)
        self.assertEqual(ui.play_button.icon, ft.Icons.PLAY_ARROW)
        await ui._toggle_playback(None)
        self.assertEqual(ui.playback_position_ms, 0)
        self.assertTrue(ui.is_playing)
        self.assertEqual(ui.play_button.tooltip, "Pause")
        self.assertEqual(ui.play_button.icon, ft.Icons.PAUSE)

    async def test_native_stop_after_seek_recovers_button(self):
        ui = self.ui
        self.native_ready()
        ui.set_playback_state(True, seek_to=1.8)
        ui._next_state_check = 0
        ui.player.is_playing_async = AsyncMock(return_value=False)
        async def completed(**kwargs):
            ui.closed = True
            return False
        ui.player.is_completed_async = completed
        await ui._player_loop()
        self.assertFalse(ui.is_playing)
        self.assertEqual(ui.play_button.tooltip, "Play")
        self.assertEqual(ui.playback_position_ms, 1800)

    async def test_native_clock_controls_selection_not_elapsed_wall_time(self):
        ui=self.ui;self.native_ready()
        ui.is_playing=True;ui._transport_active=True
        calls=0
        async def position(*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls==2:ui.closed=True
            return '1700'
        ui.player.invoke_method_async=position
        await ui._player_loop()
        self.assertEqual(ui.playback_position_ms,1700)
        self.assertEqual(ui.selected_draft.text,'Second')
        self.assertEqual(ui.transport_slider.value,1.7)

    async def test_edit_invalidates_cached_media_and_old_job_cannot_install(self):
        ui=self.ui;self.native_ready()
        ui.is_playing=True
        old=ui._player_revision
        ui.drafts[0].text='Changed'
        ui.sync_preview()
        self.assertFalse(ui.is_playing)
        self.assertFalse(ui._player_ready)
        self.assertTrue(ui._player_cancel.is_set())
        with tempfile.TemporaryDirectory() as folder:
            stale=Path(folder)/'old.mp4';stale.write_bytes(b'old')
            ui._accept_player_result(old,stale)
            self.assertFalse(stale.exists())
        self.assertFalse(ui.player.visible)

    async def test_prepare_freezes_inputs_and_load_seeks_latest_requested_time(self):
        ui=self.ui
        def render(exe,video,captions,style,path,start,end,cancel):
            path.write_bytes(b'local preview');return path
        with patch('playback.render_playback_preview',side_effect=render):
            await ui._toggle_playback(None)
            await asyncio.to_thread(ui._player_worker.join)
        event,revision,path=ui.events.get_nowait()
        self.assertEqual(event,'player_ready')
        ui._accept_player_result(revision,path)
        self.assertEqual(ui.player.playlist[0].resource,str(path.resolve()))
        self.assertFalse(ui._player_ready)
        ui.player.seek=Mock();ui.player.play=Mock();ui.player.pause=Mock()
        ui.playback_position_ms=1800
        await ui._player_loaded(SimpleNamespace(control=ui.player))
        self.assertTrue(ui.is_playing)
        ui.player.seek.assert_called_once_with(1800)

    async def test_active_caption_follows_across_editor_pages(self):
        ui=self.ui
        ui._complete('transcribe',[Caption(i*100,(i+1)*100,f'Word {i}') for i in range(25)])
        ui._transport_active=True
        ui._follow_playback(2250)
        self.assertEqual(ui.page_index,1)
        self.assertEqual(ui.selected_draft.text,'Word 22')
        self.assertEqual(len(ui.rows.controls),5)
        self.assertEqual(ui.rows.controls[2].key,ui.drafts[22].key)

    async def test_cached_audio_and_silent_fallback_play_to_end(self):
        import wave
        ui = self.ui
        ui.executable = self.runtime.start()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "audio and frames.mp4"
            await asyncio.to_thread(run_ffmpeg, ui.executable, [
                "-f", "lavfi", "-i", "color=red:s=64x48:r=20",
                "-f", "lavfi", "-i", "sine=frequency=220", "-t", "0.8", str(source)])
            video = await asyncio.to_thread(inspect_video, ui.executable, source)
            ui._complete("inspect", video)
            ui.clip_start.value, ui.clip_end.value = "0.2", "0.6"
            await ui._range_changed(None)
            cache = ui.audio_cache
            try:
                await cache.select(ui.executable, video, ui._clip_range())
                wav = await cache.task
                with wave.open(str(wav), "rb") as stream:
                    self.assertEqual((stream.getframerate(), stream.getnframes()), (16000, 6400))
                task = cache.task
                await cache.select(ui.executable, video, ui._clip_range())
                self.assertIs(cache.task, task)
                await cache.select(ui.executable, video, (0, 200))
                self.assertFalse(wav.exists())
                await cache.task
                ui._fallback_path = source
                with patch.object(ui, "_fallback_audio", new=AsyncMock(return_value=None)):
                    await ui._toggle_playback(None)
                    await asyncio.wait_for(ui._fallback_task, 5)
                self.assertFalse(ui.is_playing)
                self.assertTrue(ui.preview_image.src_base64)
                self.assertEqual(ui.playback_position_ms, 400)
                self.assertEqual(ui.transport_clock.value, "00:00.4 / 00:00.4")
            finally:
                await cache.close()

    async def test_clip_change_resets_transport_and_invalidates_player(self):
        ui=self.ui;self.native_ready()
        ui._transport_active=True;ui.playback_position_ms=2000
        ui.clip_start.value='1';ui.clip_end.value='4'
        await ui._range_changed(None)
        self.assertEqual(ui.playback_position_ms,0)
        self.assertFalse(ui._player_ready)
        self.assertEqual(ui._preview_pending[2],1)
        self.assertFalse(ui.play_button.disabled)


class PlaybackMediaTests(unittest.TestCase):
    def test_local_proxy_audio_highlighting_rate_and_cancellation(self):
        runtime=FFmpegRuntime();exe=runtime.start()
        try:
            with tempfile.TemporaryDirectory(prefix="Player's [é] ") as folder:
                work=Path(folder);source=work/'source.mp4'
                run_ffmpeg(exe,['-v','error','-f','lavfi','-i','color=c=0x24364a:s=640x360:r=20:d=2',
                    '-f','lavfi','-i',r'aevalsrc=if(between(t\,1\,1.1)\,0.7*sin(2*PI*440*t)\,0):s=16000:d=2',
                    '-c:v','libx264','-c:a','aac',str(source)])
                video=inspect_video(exe,source)
                caption=Caption(0,1000,'WE PLAY',(WordTiming(0,400,'WE'),WordTiming(600,1000,'PLAY')))
                style=CaptionStyle(highlight_words=True,canvas_format='vertical',font_size=48)
                target=work/'playback.mp4'
                render_playback_preview(exe,video,[caption],style,target,.5,1.5,threading.Event())
                info=inspect_video(exe,target)
                self.assertEqual((info.width,info.height),(360,640))
                self.assertTrue(info.has_audio)
                self.assertAlmostEqual(info.duration_ms,1000,delta=51)
                report=run_ffmpeg(exe,['-hide_banner','-i',str(target),'-f','null','-']).stderr.decode()
                self.assertIn('20 fps',report)
                pcm=run_ffmpeg(exe,['-v','error','-i',str(target),'-vn','-ac','1','-ar','16000','-f','s16le','-']).stdout
                samples=array.array('h',pcm)
                onset=next(i/16000 for i,v in enumerate(samples) if abs(v)>3000)
                self.assertAlmostEqual(onset,.5,delta=.02)
                for t in (.1,.5,.8):
                    png=work/'frame.png'
                    png.write_bytes(render_caption_preview(exe,video,caption.text,style,.5+t,360,
                                                          caption=caption,caption_time=t))
                    masks=[]
                    for path,seek in ((png,0),(target,t)):
                        rgb=run_ffmpeg(exe,['-v','error','-ss',str(seek),'-i',str(path),'-frames:v','1',
                                           '-f','rawvideo','-pix_fmt','rgb24','-']).stdout
                        mask=[(i%360,i//360) for i,(r,g,b) in enumerate(zip(rgb[0::3],rgb[1::3],rgb[2::3]))
                              if 140<r<230 and g>r+5 and g>170 and b<150]
                        masks.append(mask)
                    if t==.5:self.assertEqual([len(m) for m in masks],[0,0])
                    else:
                        self.assertTrue(all(masks))
                        for d in (0,1):
                            for fn in (min,max):self.assertLessEqual(abs(fn(p[d] for p in masks[0])-fn(p[d] for p in masks[1])),2)
                cancel=threading.Event();cancel.set()
                with self.assertRaises(MediaError):
                    render_playback_preview(exe,video,[],style,work/'cancelled.mp4',0,1,cancel)
                self.assertFalse((work/'cancelled.mp4').exists())
                self.assertFalse(list(work.glob('clipsflow-player-*')))
        finally:runtime.close()

    def test_silent_video_without_captions_can_play(self):
        runtime=FFmpegRuntime();exe=runtime.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                work=Path(folder);source=work/'silent.mp4'
                run_ffmpeg(exe,['-v','error','-f','lavfi','-i','color=c=blue:s=320x180:r=20:d=1',
                                '-c:v','libx264',str(source)])
                video=inspect_video(exe,source)
                target=work/'preview.mp4'
                render_playback_preview(exe,video,[],CaptionStyle(),target,.2,.8,threading.Event())
                info=inspect_video(exe,target)
                self.assertFalse(info.has_audio)
                self.assertAlmostEqual(info.duration_ms,600,delta=51)
        finally:runtime.close()

    def test_timecode(self):
        self.assertEqual(player_time(4220),'00:04.2')
        self.assertEqual(player_time(61010),'01:01.0')
        self.assertEqual(player_time(0),'00:00.0')

if __name__=='__main__':unittest.main()
