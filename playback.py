"""Offline native playback and clip-relative transport; no independent audio clock."""
from __future__ import annotations

import asyncio
import base64
import inspect
from pathlib import Path
import tempfile
import threading
import time
import uuid

import flet as ft

from exporter import CaptionStyle, render_playback_preview
from media import PreviewAudioCache, process_options
from subtitles import active_word_index, caption_bounds


def player_time(milliseconds: int) -> str:
    tenths = max(0, milliseconds) // 100
    seconds, decimal = divmod(tenths, 10)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02}:{seconds:02}.{decimal}"


class PlaybackMixin:
    def _build_playback(self) -> None:
        self.audio_cache = PreviewAudioCache(self.runtime.session_dir)
        self.audio = None
        self._fallback_path = None
        self._fallback_task = None
        self.is_scrubbing = False
        self.resume_after_scrub = False
        self.seek_seq = 0
        self.latest_seek_t = 0.0
        self._seek_due = None
        self._clock_anchor = None
        self._next_state_check = 0.0
        self._needs_state_check = False
        self._warm_due = None
        self.is_playing = False
        self.playback_position_ms = 0
        self._transport_active = False
        self._following_player = False
        self._player_signature = None
        self._player_revision = 0
        self._player_ready = False
        self._player_preparing = False
        self._player_load_started = None
        self._play_requested = False
        self._player_cancel = threading.Event()
        self._player_worker = None
        self._player_temp = None
        self._player_paths = []
        self.player = ft.Video(playlist=[], autoplay=False, show_controls=False,
            fit=ft.ImageFit.CONTAIN, fill_color="#261C15", visible=False,
            wakelock=False, volume=100, on_loaded=self._player_loaded,
            on_completed=self._player_completed, on_error=self._player_error)
        self.play_button = ft.IconButton(ft.Icons.PLAY_ARROW, icon_color="#C5D86D", bgcolor="#261C15",
                                        width=40, height=40, tooltip="Play", on_click=self._toggle_playback)
        self.transport_clock = ft.Text("00:00.0 / 00:00.0", font_family="JetBrainsMono",
                                       size=11, color="#261C15")
        self.transport_slider = ft.Slider(min=0, max=1, value=0, expand=True, height=36,
            active_color="#C5D86D", on_change=self._transport_scrubbed, on_change_start=self._begin_seek,
            on_change_end=self._transport_seek_finished)
        self.transport = ft.Row([self.play_button, self.transport_clock, self.transport_slider], spacing=6)
        self.transport_notice = ft.Text(size=11, font_family="Inter", color="#261C15", visible=False)

    def _playback_duration(self) -> int:
        start, end = self._clip_range()
        return max(0, end - start)

    def _playback_signature(self):
        # Without visible captions only the canvas format affects the proxy.
        style = self.canvas_format.value
        rows = ()
        if self.drafts and self._range_matches():
            style = CaptionStyle.from_mapping(self.active_style)
            rows = tuple((row.start, row.end, row.text, row.words, row.edited) for row in self.drafts)
        return (id(self.video), self._clip_range(), self.range_valid,
                self.captions_range, style, rows)

    def _sync_transport(self) -> None:
        signature = self._playback_signature()
        if signature != self._player_signature:
            self._player_signature = signature
            self._player_revision += 1
            # Start promptly after import, but coalesce typing in populated captions.
            self._warm_due = time.monotonic() + (.75 if self.drafts else .25)
            self._player_cancel.set()
            self._pause_player()
            self._detach_unresponsive_player()
            self._fallback_path = None
            self._player_ready = False
            self._needs_state_check = False
            self._player_preparing = False
            self._player_load_started = None
            self.player.visible = False
            self._play_requested = False
        self._update_transport_controls()

    def _update_transport_controls(self):
        duration = self._playback_duration()
        self.playback_position_ms = max(0, min(self.playback_position_ms, duration))
        self.play_button.disabled = self.video is None
        self.transport_slider.disabled = self.video is None
        self.transport_slider.max = max(.001, duration / 1000)
        self.transport_slider.value = self.playback_position_ms / 1000
        self.transport_clock.value = f"{player_time(self.playback_position_ms)} / {player_time(duration)}"
        self.transport_notice.visible = self._player_preparing or self._player_load_started is not None or self._play_requested
        self.transport_notice.value = ("Play queued · press again to cancel" if self._play_requested
                                       else "Preparing playback in the background…")

    def _pause_player(self) -> None:
        """Abort both a pending gesture and any playback request on editor changes."""
        if self.is_playing or self._play_requested or self.is_scrubbing or self._fallback_task:
            self.is_scrubbing = self.resume_after_scrub = False
            self.set_playback_state(False)

    def set_playback_state(self, playing: bool, *, seek_to: float | None = None) -> None:
        """Apply a transport transition on the page event loop, before publishing its UI."""
        self.seek_seq += 1
        self._seek_due = self._clock_anchor = None
        self._play_requested = False
        duration = self._playback_duration()
        if seek_to is not None:
            self.playback_position_ms = max(0, min(duration, round(seek_to * 1000)))
        confirmed = self.is_playing
        playing = playing and not self.is_scrubbing and self.playback_position_ms < duration
        try:
            if not playing:
                if self._player_ready and self.is_playing:
                    self.player.pause()
                    confirmed = False
                if self._fallback_task:
                    self._fallback_task.cancel()
                    self._fallback_task = None
                if self.audio and self.audio in self.page.overlay:
                    self.page.overlay.remove(self.audio)
                    self.audio = None
            if self._player_ready and (seek_to is not None or playing):
                self.player.visible = True
                self._seek_native()
            if playing:
                if self._player_ready:
                    self.player.play()
                elif self._fallback_path:
                    if self._fallback_task is None:
                        self._fallback_task = asyncio.create_task(self._stream_fallback())
                    # The decoder calls back here after audio and the first frame are ready.
                    playing = self._fallback_task is asyncio.current_task()
                    self._play_requested = not playing
                else:
                    self._play_requested = True
                    playing = False
                    if not self._player_preparing and self._player_load_started is None:
                        self._prepare_player()
        except (AssertionError, RuntimeError, OSError) as exc:
            playing = confirmed
            self._needs_state_check = self._player_ready
            self._play_requested = False
            self._message(f"Could not change preview playback: {exc}", True)
        else:
            self._needs_state_check = False
        self._publish_playback_state(playing)

    def _publish_playback_state(self, playing: bool) -> None:
        self.is_playing = playing
        self.play_button.icon = ft.Icons.PAUSE if playing else ft.Icons.PLAY_ARROW
        self.play_button.tooltip = "Pause" if playing else "Play"
        self._update_transport_controls()
        if not self.closed:
            self.page.update()

    async def _toggle_playback(self, _) -> None:
        if self.play_button.disabled:
            return
        if not self.range_valid or not self.executable:
            self._message("Choose a valid clip range and wait for video tools to be ready.")
            self.page.update()
            return
        if self.is_scrubbing:
            self.resume_after_scrub = not self.resume_after_scrub
            return
        self._sync_transport()
        start = not (self.is_playing or self._play_requested)
        self._transport_active = True
        restart = start and self.playback_position_ms >= self._playback_duration()
        self.set_playback_state(start, seek_to=0 if restart else None)

    def _prepare_player(self):
        if self._player_worker and self._player_worker.is_alive():
            self._warm_due = time.monotonic() + .1
            return
        self._warm_due = None
        try:
            captions = self._captions() if self.drafts and self._range_matches() else []
        except ValueError as exc:
            if self._play_requested:
                self._message(str(exc), True)
                self._play_requested = False
            return
        self._player_preparing = True
        self._player_cancel = threading.Event()
        cancel = self._player_cancel
        if self._player_temp is None:
            self._player_temp = tempfile.TemporaryDirectory(prefix="clipsflow-playback-", dir=self.runtime.session_dir, ignore_cleanup_errors=True)
        destination = Path(self._player_temp.name) / f"{uuid.uuid4().hex}.mp4"
        revision = self._player_revision
        video, executable = self.video, self.executable
        style = CaptionStyle.from_mapping(self.active_style)
        start, end = self._clip_range()
        def prepare():
            try:
                result = render_playback_preview(executable, video, captions, style, destination,
                                                 start / 1000, end / 1000, cancel)
                if cancel.is_set() or self.closed:
                    result.unlink(missing_ok=True)
                    return
                self.events.put(("player_ready", revision, result))
            except Exception as exc:
                self.events.put(("player_failed", revision, str(exc)))
        self._player_worker = threading.Thread(target=prepare, daemon=True, name="clipsflow-playback")
        self._player_worker.start()
        self._update_transport_controls()
        self.page.update()

    def _accept_player_result(self, revision, result, failed=False) -> None:
        if revision != self._player_revision or self.closed:
            if not failed:
                try:
                    Path(result).unlink(missing_ok=True)
                except OSError:
                    pass  # The session temp directory retries after native handles close.
            return
        self._player_preparing = False
        if failed:
            self.set_playback_state(False)
            self._message(f"Playback preparation failed: {result}", True)
        else:
            # Replace the control so callbacks from an old native player cannot
            # be mistaken for the newly loaded media.
            old = self.player
            self.player = ft.Video(playlist=[ft.VideoMedia(str(result.resolve()))],
                autoplay=False, show_controls=False, fit=ft.ImageFit.CONTAIN,
                fill_color="#261C15", visible=True, opacity=0, wakelock=False, volume=100,
                aspect_ratio=self.preview_width / self.preview_height,
                on_loaded=self._player_loaded, on_completed=self._player_completed,
                on_error=self._player_error)
            self.preview_media.content.controls[self.preview_media.content.controls.index(old)] = self.player
            self._player_paths.append(result)
            self._player_load_started = time.monotonic()
            if self._play_requested:
                self._message("Loading local preview player…")
        self._sync_transport()

    async def _player_loaded(self, event) -> None:
        if event.control is not self.player or self.closed or self._player_load_started is None:
            return
        self._player_load_started = None
        self._player_ready = True
        self.set_playback_state(self._play_requested, seek_to=self.playback_position_ms / 1000)
        self.player.opacity = 1 if self._transport_active else 0
        if self.is_playing and not self.is_scrubbing:
            self._message("Playing local preview.")
        elif not self.is_scrubbing:
            self.preview_hint.value = "Preview ready · press Play"
        # Previous controls have been detached by the client; Windows may retain
        # a handle briefly, so retry pruning on the next successful load.
        retained = []
        for path in self._player_paths[:-1]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                retained.append(path)
        self._player_paths = retained + self._player_paths[-1:]
        self.page.update()

    def _detach_unresponsive_player(self) -> None:
        # A hidden player can still own the audio device after a failed pause.
        # Unmount it before installing a replacement proxy or starting fallback.
        if self._needs_state_check:
            controls = self.preview_media.content.controls
            slot = controls.index(self.player)
            self.player = ft.Video(playlist=[], autoplay=False, visible=False)
            controls[slot] = self.player
            self._needs_state_check = self._player_ready = False
            self._publish_playback_state(False)

    async def _player_error(self, event) -> None:
        if (event.control is not self.player or self._fallback_path or
                not (self._player_ready or self._player_load_started is not None)):
            return
        wanted = self.is_playing or self._play_requested
        self.set_playback_state(False)
        self._detach_unresponsive_player()
        self._player_ready = False
        self._player_load_started = None
        self.player.visible = False
        if self._player_paths:
            self._fallback_path = self._player_paths[-1]
            if wanted and not self.is_scrubbing:
                self.set_playback_state(True)
        else:
            self._message(f"Local player could not open the preview: {event.data}", True)
        self._sync_transport()
        self.page.update()

    async def _player_completed(self, event) -> None:
        if event.control is not self.player or not self._player_ready or self.is_scrubbing or not self.is_playing:
            return
        if str(getattr(event, "data", "")).lower() == "false":
            return
        seq = self.seek_seq
        try:
            completed = await event.control.is_completed_async(wait_timeout=.75)
        except (RuntimeError, TimeoutError, AssertionError):
            return  # The transport poll retries if the client is unloading.
        if not completed or seq != self.seek_seq or event.control is not self.player:
            return
        self.set_playback_state(False, seek_to=self._playback_duration() / 1000)
        self._follow_playback(self.playback_position_ms)
        self._sync_transport()
        self.page.update()

    def _seek_native(self):
        position = min(self.playback_position_ms, max(0, self._playback_duration() - 1))
        self.player.seek(position)
        self.player.opacity = 1
        self._clock_anchor = (time.monotonic(), position)
        self._next_state_check = self._clock_anchor[0] + .65

    async def _begin_seek(self, _):
        if self.is_scrubbing or self.transport_slider.disabled or not self.range_valid:
            return
        self.resume_after_scrub = self.is_playing or self._play_requested
        self.is_scrubbing = True
        self._transport_active = True
        self.set_playback_state(False)

    async def _transport_seek_finished(self, event):
        await self._seek_transport(event, final=True)

    async def _transport_scrubbed(self, event):
        await self._seek_transport(event, final=False)

    async def _seek_transport(self, event, final: bool):
        if self.transport_slider.disabled or not self.range_valid:
            return
        raw = getattr(event, "data", None)
        value = float(raw if raw not in (None, "") else event.control.value)
        await self._begin_seek(event)
        self.playback_position_ms = max(0, min(round(value * 1000), self._playback_duration()))
        self.latest_seek_t = self.playback_position_ms / 1000
        self.seek_seq += 1
        self._follow_playback(self.playback_position_ms)
        if self._player_ready:
            self.player.visible = True
            self._preview_pending = self._preview_key = None
            self._preview_request_id += 1
            if self._seek_due is None:
                self._seek_due = time.monotonic() + .04
        else:
            self._schedule_preview(self.latest_seek_t)
            self._preview_due = time.monotonic() + (0 if final else .04)
        if final:
            resume = self.resume_after_scrub and self.playback_position_ms < self._playback_duration()
            self.is_scrubbing = self.resume_after_scrub = False
            self.set_playback_state(resume, seek_to=self.latest_seek_t)
            return
        self._update_transport_controls()
        self.page.update()

    def _follow_playback(self, position: int) -> None:
        active = None
        for index, row in enumerate(self.drafts):
            try:
                first, last = caption_bounds(row.start, row.end, self._playback_duration() if self.video else None)
                if first <= position < last:
                    active = row
                    break
            except ValueError:
                continue
        if not self._range_matches():
            active = None
        changed = active is not self.selected_draft
        self.selected_draft = active
        self._preview_time_ms = position
        if active is not None and changed:
            previous_page = self.page_index
            self.page_index = self.drafts.index(active) // 20
            self._following_player = True
            try:
                if previous_page != self.page_index:
                    self._rebuild_rows()
                    self._refresh_controls()
                    self.page.update()
            finally:
                self._following_player = False
            if self.rows.uid:
                self.rows.scroll_to(key=active.key, duration=160)
        for row, container in self._row_views:
            container.border = ft.border.all(1, "#C5D86D" if row is active else "#E2E8F0")
        if active:
            caption = self._draft_caption(active)
            word = active_word_index(caption, position)
            self.preview_clock.value = caption.words[word].text if word is not None else ""
        else:
            self.preview_clock.value = ""
        self.preview_clock.visible = bool(active and self.reels_mode.value)

    async def _fallback_audio(self):
        task = self.audio_cache.task
        if not task:
            return None
        try:
            from flet_audio import Audio
        except ImportError:
            Audio = getattr(ft, "Audio", None)
        if Audio is None:
            return None
        try:
            path = await asyncio.shield(task)
            if path is None:
                return None
            loaded = asyncio.Event()
            async def on_loaded(_):
                loaded.set()
            self._audio_finished = False
            async def on_state(event):
                if event.control is not self.audio:
                    return
                state = getattr(event.state, "value", event.state)
                if state == "completed":
                    self._audio_finished = True
                elif state == "paused" and self.is_playing:
                    self.set_playback_state(False)
            self.audio = Audio(src=str(path), autoplay=False, on_loaded=on_loaded, on_state_changed=on_state)
            self.page.overlay.append(self.audio)
            self.page.update()
            await asyncio.wait_for(loaded.wait(), 3)
            return self.audio
        except (OSError, RuntimeError, TypeError, asyncio.TimeoutError):
            if self.audio in self.page.overlay:
                self.page.overlay.remove(self.audio)
                self.page.update()
            self.audio = None
            return None

    async def _stream_fallback(self):
        """Decode one local proxy stream when the desktop video plugin is unavailable."""
        process = None
        start = self.playback_position_ms
        try:
            audio = await self._fallback_audio()
            process = await asyncio.create_subprocess_exec(str(self.executable), "-nostdin",
                "-loglevel", "error", "-ss", str(start / 1000), "-i", str(self._fallback_path),
                "-an", "-vf", "fps=10", "-c:v", "mjpeg", "-threads", "1", "-f", "image2pipe", "-",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                limit=4 * 1024 * 1024, **process_options())
            async def next_frame():
                try:
                    return await process.stdout.readuntil(bytes.fromhex("ffd9"))
                except asyncio.IncompleteReadError:
                    return None
            frame = await next_frame()
            if frame is None:
                raise RuntimeError("No frames available at this position.")
            if audio:
                for command, args in ((audio.seek, (start,)), (audio.resume, ())):
                    result = command(*args)
                    if inspect.isawaitable(result):
                        await result
            self.set_playback_state(True)
            self._message("Playing local audio preview." if audio else "Playing silent preview.")
            epoch = time.monotonic()
            next_time = start
            duration = self._playback_duration()
            while self.is_playing and not self.closed:
                position = min(duration, start + round((time.monotonic() - epoch) * 1000))
                if audio and self._audio_finished:
                    position = duration
                elif audio:
                    try:
                        getter = getattr(audio, "get_current_position_async", None)
                        reading = (await getter(wait_timeout=.5) if getter else
                                   await audio.get_current_position())
                        if hasattr(reading, "in_milliseconds"):
                            reading = reading.in_milliseconds
                        if reading is not None:
                            position = max(start, min(duration, int(reading)))
                    except (AttributeError, TimeoutError, RuntimeError):
                        pass
                while frame and next_time <= position:
                    self.preview_image.src_base64 = base64.b64encode(frame).decode("ascii")
                    self.preview_image.visible = True
                    next_time += 100
                    frame = await next_frame()
                self.playback_position_ms = position
                self._follow_playback(position)
                self._update_transport_controls()
                self.page.update()
                if position >= duration:
                    break
                await asyncio.sleep(.04)
        except Exception as exc:
            self._message(f"Preview playback stopped: {exc}", True)
        finally:
            if process and process.returncode is None:
                process.kill()
                # Drain the pipe so a paused stream cannot block process exit.
                await process.communicate()
            if self._fallback_task is asyncio.current_task():
                self._fallback_task = None
                self.set_playback_state(False)

    async def _player_loop(self) -> None:
        try:
            await self._poll_transport()
        finally:
            await self.audio_cache.close()

    async def _poll_transport(self) -> None:
        failures = 0
        while not self.closed:
            await self.audio_cache.select(self.executable, self.video, self._clip_range() if self.range_valid else None)
            if self.closed:
                break
            before = time.monotonic()
            if (self._warm_due is not None and before >= self._warm_due
                    and self.video and self.executable and self.range_valid and not self.busy
                    and not self._dragging and not self.is_scrubbing and not self._player_ready
                    and not self._player_preparing and self._player_load_started is None and not self._fallback_path):
                self._prepare_player()
            if self._seek_due is not None and before >= self._seek_due and self._player_ready:
                self._seek_due = None
                try:
                    self._seek_native()
                except (RuntimeError, OSError, AssertionError) as exc:
                    self._message(f"Could not seek the native preview: {exc}", True)
                    await self._player_error(type("PlayerError", (), {"control": self.player, "data": str(exc)})())
            if self._needs_state_check and self._player_ready:
                revision, seq = self._player_revision, self.seek_seq
                try:
                    actual = await self.player.is_playing_async(wait_timeout=.75)
                except (TimeoutError, RuntimeError, OSError, AssertionError):
                    pass
                else:
                    if seq == self.seek_seq and revision == self._player_revision:
                        self._needs_state_check = False
                        self._publish_playback_state(bool(actual))
            if self._player_load_started and before - self._player_load_started > 15:
                await self._player_error(type("PlayerError", (), {"control": self.player,
                    "data": "The installed native player did not respond"})())
            if self.is_playing and not self.is_scrubbing and self._player_ready:
                revision, seq, player = self._player_revision, self.seek_seq, self.player
                try:
                    if before >= self._next_state_check:
                        self._next_state_check = before + .65
                        running = await player.is_playing_async(wait_timeout=.75)
                        if seq != self.seek_seq or revision != self._player_revision:
                            continue
                        if not running:
                            completed = await player.is_completed_async(wait_timeout=.75)
                            if seq == self.seek_seq and revision == self._player_revision:
                                end = self._playback_duration() / 1000 if completed else None
                                self.set_playback_state(False, seek_to=end)
                                self._follow_playback(self.playback_position_ms)
                                self.page.update()
                            continue
                    # Read the media position without blocking the UI event loop.
                    value = await player.invoke_method_async("get_current_position", wait_for_result=True, wait_timeout=.75)
                    if revision == self._player_revision and seq == self.seek_seq and self.is_playing and player is self.player:
                        if value is not None:
                            position = int(value)
                            if self._clock_anchor:
                                epoch, target = self._clock_anchor
                                elapsed = time.monotonic() - epoch
                                # Native seek is asynchronous. Reject a pre-seek sample
                                # even when its RPC began after slider release.
                                if elapsed < 3 and not target - 75 <= position <= target + elapsed * 1000 + 125:
                                    await asyncio.sleep(.03)
                                    continue
                                self._clock_anchor = None
                            # The media clock may correct backward after a late seek reply.
                            self.playback_position_ms = max(0, min(position, self._playback_duration()))
                            self._follow_playback(self.playback_position_ms)
                            self._update_transport_controls()
                            self.page.update()
                            failures = 0
                except Exception as exc:
                    failures += 1
                    if failures >= 3 and revision == self._player_revision and seq == self.seek_seq:
                        await self._player_error(type("PlayerError", (), {"control": player, "data": str(exc)})())
                        failures = 0
            await asyncio.sleep(max(.01, .05 - (time.monotonic() - before)))

    def close_player(self) -> None:
        self.closed = True
        self._player_cancel.set()
        if self._player_worker:
            self._player_worker.join()
        if self._player_temp:
            try:
                self._player_temp.cleanup()
            except OSError:
                pass  # A native client may briefly retain its last file handle.
