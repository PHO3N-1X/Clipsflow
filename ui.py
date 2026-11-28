"""Flet 0.28.3 desktop UI. All control updates run on the page event loop."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import threading
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
import queue
import uuid
import time
from types import SimpleNamespace
from typing import Callable

import flet as ft

from presets import Presets, BUILTINS
from exporter import format_caption_text, CaptionStyle, export_srt, render_video, render_caption_preview, visible_captions
from media import MediaError, FFmpegRuntime, VideoInfo, inspect_video, validate_clip_range, canvas_dimensions
from subtitles import (caption_bounds, distribute_words, Caption, WordTiming, active_word_index, format_time, has_word_timing,
                       normalize_cue_ranges, parse_time, rebind_word_text, validate_captions)
from transcriber import captions_from_segments, chunk_transcript_for_reels, model_path, transcribe
from models_catalog import MODEL_LABELS
from playback import PlaybackMixin


BG_COLOR = "#261C15"
SURFACE_COLOR = "#F7F7F2"
ACCENT_COLOR = "#C5D86D"
TEXT_DARK = "#261C15"
TEXT_LIGHT = "#F7F7F2"
BORDER_COLOR = "#E2E8F0"
PAGE_SIZE = 20


@dataclass(eq=False)
class Draft:
    start: str
    end: str
    text: str
    words: tuple[WordTiming, ...] = ()
    key: str = field(default_factory=lambda: "caption-" + uuid.uuid4().hex)
    edited: bool = False
    timing_note: str = ""
    estimated_words: bool = False
    measured_range: tuple[int, int] | None = field(init=False, default=None)

    def __post_init__(self):
        if self.words:
            self.measured_range = parse_time(self.start), parse_time(self.end)


class ClipsFlowUI(PlaybackMixin):
    def __init__(self, page: ft.Page, runtime: FFmpegRuntime, preset_path: Path | None = None) -> None:
        self.presets = Presets(preset_path or Path(__file__).with_name("brand_presets.json"))
        self.page = page
        self.runtime = runtime
        self.executable: Path | None = None
        self.video: VideoInfo | None = None
        self.clip_start_ms = 0
        self.clip_end_ms: int | None = None
        self.captions_range: tuple | None = None
        self.range_valid = True
        self.pos_x, self.pos_y = 0.50, 0.82
        self._dragging = False
        self.drafts: list[Draft] = []
        self.page_index = 0
        self.dirty = False
        self.busy = False
        self.closed = False
        self.pending_save: tuple | None = None
        self.events: queue.Queue = queue.Queue()
        self.selected_draft: Draft | None = None
        self._row_views: list[tuple[Draft, ft.Container]] = []
        self._frame_cache = OrderedDict()
        self._frame_lock = threading.Lock()
        self._preview_work_lock = threading.Lock()
        self._row_generation = 0
        self._last_style = None
        self.style_dirty = False
        self._preview_request_id = 0
        self._preview_pending: tuple | None = None
        self._preview_running = False
        self._preview_key: tuple | None = None
        self._preview_due = 0.0
        self._preview_time_ms = 0
        self._preview_time_owner: Draft | None = None
        self.sidebar_width = 360
        self._build_playback()
        self._build()

    @staticmethod
    def _field(**kwargs):
        return ft.TextField(color=TEXT_DARK, bgcolor=SURFACE_COLOR,
                            border_color=BORDER_COLOR, focused_border_color=ACCENT_COLOR,
                            cursor_color=TEXT_DARK, label_style=ft.TextStyle(color=TEXT_DARK),
                            hint_style=ft.TextStyle(color=TEXT_DARK), **kwargs)

    @staticmethod
    def _dropdown(**kwargs):
        return ft.Dropdown(color=TEXT_DARK, bgcolor=SURFACE_COLOR,
                           border_color=BORDER_COLOR, focused_border_color=ACCENT_COLOR,
                           label_style=ft.TextStyle(color=TEXT_DARK), **kwargs)

    def _panel(self, content, **kwargs):
        return ft.Container(content, bgcolor=SURFACE_COLOR, padding=22, border_radius=18,
                            border=ft.border.all(1, BORDER_COLOR), **kwargs)

    def _build(self) -> None:
        page = self.page
        page.title = "ClipsFlow"
        page.fonts = {
            "Inter": "fonts/Inter-Regular.ttf",
            "Inter-SemiBold": "fonts/Inter-SemiBold.ttf",
            "Inter-Bold": "fonts/Inter-Bold.ttf",
            "JetBrainsMono": "fonts/JetBrainsMono-Regular.ttf",
        }
        page.theme_mode = ft.ThemeMode.LIGHT
        page.theme = ft.Theme(
            font_family="Inter", color_scheme=ft.ColorScheme(
                primary=ACCENT_COLOR, on_primary=TEXT_DARK,
                secondary=ACCENT_COLOR, on_secondary=TEXT_DARK,
                surface=SURFACE_COLOR, on_surface=TEXT_DARK,
                surface_variant=SURFACE_COLOR, on_surface_variant=TEXT_DARK,
                outline=BORDER_COLOR, outline_variant=BORDER_COLOR,
                surface_tint=SURFACE_COLOR),
            text_theme=ft.TextTheme(**{name: ft.TextStyle(color=TEXT_DARK)
                for name in ft.TextTheme.__dataclass_fields__}),
            icon_theme=ft.IconTheme(color=TEXT_DARK),
            elevated_button_theme=ft.ElevatedButtonTheme(
                bgcolor=ACCENT_COLOR, foreground_color=TEXT_DARK,
                icon_color=TEXT_DARK, surface_tint_color=ACCENT_COLOR),
            outlined_button_theme=ft.OutlinedButtonTheme(
                foreground_color=TEXT_DARK, icon_color=TEXT_DARK,
                border_side=ft.BorderSide(1, BORDER_COLOR),
                overlay_color=ft.Colors.with_opacity(0.12, ACCENT_COLOR)),
            text_button_theme=ft.TextButtonTheme(foreground_color=TEXT_DARK,
                icon_color=TEXT_DARK, overlay_color=ft.Colors.with_opacity(0.12, ACCENT_COLOR)),
            dialog_theme=ft.DialogTheme(bgcolor=SURFACE_COLOR,
                surface_tint_color=SURFACE_COLOR,
                title_text_style=ft.TextStyle(color=TEXT_DARK),
                content_text_style=ft.TextStyle(color=TEXT_DARK)),
            hover_color=ft.Colors.with_opacity(0.12, ACCENT_COLOR),
            hint_color=TEXT_DARK, divider_color=BORDER_COLOR,
        )
        page.bgcolor = BG_COLOR
        page.padding = 26
        page.spacing = 18
        page.window.width, page.window.height = 1260, 900
        page.window.min_width, page.window.min_height = 740, 680
        page.window.prevent_close = True
        page.window.on_event = self._window_event
        page.on_resized = self._resize

        self.video_picker = ft.FilePicker(on_result=self._video_selected)
        self.save_picker = ft.FilePicker(on_result=self._save_selected)
        page.overlay.extend([self.video_picker, self.save_picker])

        self.status = ft.Text("Starting bundled video tools…", color=TEXT_LIGHT, size=13, selectable=True)
        self.progress = ft.ProgressBar(value=None, color=ACCENT_COLOR, bgcolor=BORDER_COLOR, height=3)
        self.pick_button = ft.OutlinedButton("Choose video", icon=ft.Icons.VIDEO_FILE_OUTLINED,
                                             on_click=self._choose_video)
        self.filename = ft.Text("Your next story starts here", size=17, font_family="Inter-SemiBold", weight=ft.FontWeight.W_600)
        self.metadata = ft.Text("MP4, MOV, MKV, AVI or WebM", color=TEXT_DARK, size=12)
        # Final preview pixels come from the same libass filter as MP4 export.
        self.preview_image = ft.Image(src_base64="", fit=ft.ImageFit.CONTAIN,
                                      visible=False, width=float("inf"),
                                      gapless_playback=True)
        self.preview_placeholder = ft.Container(
            ft.Text("No video loaded", color="#8C827A", size=11,
                    font_family="JetBrainsMono", text_align=ft.TextAlign.CENTER,
                    max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
            alignment=ft.alignment.center, left=12, right=12, top=38, bottom=76,
            clip_behavior=ft.ClipBehavior.HARD_EDGE)
        self.preview_media = ft.Container(
            ft.Stack([self.preview_image, self.preview_placeholder, self.player],
                     fit=ft.StackFit.EXPAND, clip_behavior=ft.ClipBehavior.HARD_EDGE),
            left=0, top=0, right=0, bottom=0,
            clip_behavior=ft.ClipBehavior.HARD_EDGE)
        self.preview_metadata = ft.Container(
            ft.Container(ft.Text("LIVE PREVIEW", font_family="JetBrainsMono", size=9,
                                 weight=ft.FontWeight.BOLD, color=ACCENT_COLOR,
                                 max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                         bgcolor=BG_COLOR,
                         padding=ft.padding.symmetric(horizontal=8, vertical=3),
                         border_radius=4, clip_behavior=ft.ClipBehavior.HARD_EDGE),
            top=8, left=8, right=8, height=22, alignment=ft.alignment.center_left,
            clip_behavior=ft.ClipBehavior.HARD_EDGE)
        self.preview_text = ft.Text("Sample Caption Preview", size=16, color="#FFFF00",
                                    font_family="Inter-Bold", text_align=ft.TextAlign.CENTER)
        self.preview_box = ft.Container(
            self.preview_text, alignment=ft.alignment.center,
            padding=0, border_radius=0,
            bgcolor=ft.Colors.TRANSPARENT, clip_behavior=ft.ClipBehavior.HARD_EDGE)
        # Flutter text is only a no-video sample, never drawn over rendered captions.
        self.preview_overlay = ft.Container(self.preview_box,
            alignment=ft.alignment.center, offset=ft.Offset(-0.5, -0.5),
            clip_behavior=ft.ClipBehavior.HARD_EDGE)
        guide_color = ft.Colors.with_opacity(0.4, ACCENT_COLOR)
        self.position_guide = ft.Container(width=1, top=0, bottom=0, bgcolor=guide_color, visible=False)
        self.position_crossbar = ft.Container(width=20, height=1, bgcolor=guide_color, visible=False)
        self.position_marker = ft.Container(width=12, height=12, border_radius=6,
            border=ft.border.all(1, ACCENT_COLOR), visible=False)
        self.position_gesture = ft.GestureDetector(
            ft.Container(ft.Stack([self.preview_overlay, self.position_guide,
                                   self.position_crossbar, self.position_marker], fit=ft.StackFit.EXPAND),
                         bgcolor=ft.Colors.TRANSPARENT),
            left=0, right=0, top=0, bottom=0, mouse_cursor=ft.MouseCursor.MOVE,
            drag_interval=16, on_pan_start=self._position_drag_start,
            on_pan_update=self._position_drag_update, on_pan_end=self._position_drag_end)
        self.preview_stage = ft.Stack([
            self.preview_media, self.position_gesture,
        ], expand=True, clip_behavior=ft.ClipBehavior.HARD_EDGE)
        self.thumbnail = ft.Container(
            self.preview_stage, bgcolor="#1A120B",
            border_radius=10, border=ft.border.all(1, "#3A2E2B"),
            clip_behavior=ft.ClipBehavior.HARD_EDGE,
        )
        self.preview_hint = ft.Text("Select or edit a caption to preview it.",
                                    size=10, color=TEXT_DARK, font_family="JetBrainsMono",
                                    max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
        self.preview_scrubber = ft.Slider(min=0, max=1, value=0, visible=False,
                                          height=28,
                                          active_color=ACCENT_COLOR, on_change=self._preview_scrubbed)
        self.preview_clock = ft.Text(size=10, color=TEXT_DARK, font_family="JetBrainsMono", visible=False,
                                    max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
        self.reels_mode = ft.Switch(label="Reels mode · short phrases", value=False, on_change=self._reels_changed)
        self.words_per_line = self._dropdown(label="Words per line", value="3", disabled=True,
            options=[ft.dropdown.Option(str(n)) for n in (2, 3, 4)], on_change=self._reels_changed)
        self.split_reels_button = ft.OutlinedButton("Apply Reels splitting", icon=ft.Icons.CONTENT_CUT,
                                                    disabled=True, on_click=self._split_reels_clicked)
        self.highlight = ft.Switch(label="Highlight spoken word", value=True, disabled=True,
                                   on_change=self._style_changed)
        self.highlight_color = self._dropdown(label="Highlight color", value="#C5D86D", disabled=True,
            options=[ft.dropdown.Option("#C5D86D", "Cool Lime"), ft.dropdown.Option("#FFFF00", "Bright Yellow")],
            on_change=self._style_changed)
        self.model = self._dropdown(label="Whisper model", value="small", expand=True,
                                 options=[ft.dropdown.Option(name, label +
                                          (" · installed" if model_path(name).is_file() else " · not installed"))
                                          for name, label in MODEL_LABELS.items()],
                                 on_change=self._model_changed)
        self.model_notice = ft.Text(size=11, color=TEXT_DARK, selectable=True)
        self.transcribe_button = ft.ElevatedButton(
            "Generate captions", icon=ft.Icons.AUTO_AWESOME, bgcolor=ACCENT_COLOR, color=BG_COLOR,
            height=46, on_click=self._transcribe_clicked,
        )
        self.font_size = ft.Slider(min=12, max=72, divisions=60, value=28,
                                   label="{value}", active_color=ACCENT_COLOR, on_change=self._style_changed)
        self.outline = ft.Slider(min=0, max=3, divisions=3, value=2,
                                 label="{value}", active_color=ACCENT_COLOR, on_change=self._style_changed)
        self.color = self._dropdown(label="Text color", value="#FFFF00",
                                 options=[ft.dropdown.Option("#FFFFFF", "White"),
                                          ft.dropdown.Option("#FFFF00", "Yellow"),
                                          ft.dropdown.Option("#00FFFF", "Cyan")],
                                 on_change=self._style_changed)
        self.box = ft.Switch(label="Black background box", value=False, on_change=self._style_changed)
        # Keep one preview surface; the old swatch aliases reference its live overlay.
        self.swatch_text = self.preview_text
        self.swatch = self.preview_box
        self.clip_start = self._field(label="Start Time", value="00:00:00", on_change=self._range_changed)
        self.clip_end = self._field(label="End Time", value="00:00:00", on_change=self._range_changed)
        self.clip_length = ft.Text("", font_family="JetBrainsMono", size=11, color=TEXT_DARK)
        self.clip_controls = ft.Column([
            ft.Row([ft.Text("CLIP RANGE", font_family="JetBrainsMono", size=11, color=TEXT_DARK),
                    ft.TextButton("Reset", icon=ft.Icons.RESTART_ALT, on_click=self._reset_range)]),
            self.clip_start, self.clip_end, self.clip_length,
            ft.Text("Caption times start at zero within this clip.", size=11, color=TEXT_DARK)
        ], visible=False, spacing=8)
        self.position_readout = ft.Text(font_family="JetBrainsMono", size=11, color=TEXT_DARK)
        self.position_x = ft.Slider(min=10, max=90, value=50, label="{value}%",
                                   active_color=ACCENT_COLOR, on_change=self._position_slider_changed)
        self.position_y = ft.Slider(min=10, max=90, value=82, label="{value}%",
                                   active_color=ACCENT_COLOR, on_change=self._position_slider_changed)
        self.position_controls = ft.Column([
            ft.Text("Caption Position", font_family="Inter-SemiBold", color=TEXT_DARK),
            ft.Row([ft.OutlinedButton(label, on_click=self._position_preset(y))
                    for label,y in (("Top", .12), ("Center", .50),
                                    ("Safe Lower-Third", .80), ("Bottom", .92))],
                   wrap=True, spacing=6, run_spacing=6),
            self.position_readout, ft.Text("X %", size=11), self.position_x,
            ft.Text("Y %", size=11), self.position_y,
            ft.TextButton("Reset Center", icon=ft.Icons.CENTER_FOCUS_STRONG,
                          on_click=self._position_preset(.5)),
            ft.Text("Drag in the preview to move captions. Position applies to all captions.",
                    size=11, color=TEXT_DARK),
        ], spacing=6)
        self.canvas_format = self._dropdown(label="Canvas Format", value="vertical",
            options=[ft.dropdown.Option("vertical", "9:16 Vertical (1080×1920)"),
                     ft.dropdown.Option("square", "1:1 Square (1080×1080)"),
                     ft.dropdown.Option("original", "Original · Source aspect ratio")],
            on_change=self._style_changed)
        self.casing = self._dropdown(label="Text Casing", value="original", on_change=self._style_changed,
            options=[ft.dropdown.Option(k,v) for k,v in (("original","Original"),("upper","ALL CAPS"),
                                                         ("title","Title Case"),("lower","lowercase"))])
        self.strip_punct = ft.Switch(label="Strip trailing punctuation", value=False, on_change=self._style_changed)
        self.kit_select = self._dropdown(label="Brand Kit", on_change=self._load_kit)
        self.kit_name = self._field(label="Preset name")
        self.kit_notice = ft.Text(self.presets.notice, size=11, color=TEXT_DARK)
        self.kit_delete = ft.IconButton(ft.Icons.DELETE_OUTLINE, tooltip="Delete selected kit", on_click=self._delete_kit)
        self._kit_controls = dict(font_size=self.font_size, text_color=self.color,
            highlight_spoken_word=self.highlight, highlight_color=self.highlight_color,
            outline_padding=self.outline, black_bg_box=self.box, casing=self.casing,
            strip_trailing_punct=self.strip_punct, reels_mode=self.reels_mode,
            words_per_line=self.words_per_line, canvas_format=self.canvas_format)
        self._kit_menu()
        if self.presets.active:
            self._apply_kit(self.presets.active)
        sidebar_controls = [
            ft.Text("01  /  SOURCE VIDEO", size=11, color=TEXT_DARK, font_family="Inter-Bold", weight=ft.FontWeight.BOLD),
            self.filename, self.metadata, self.pick_button, self.canvas_format, self.clip_controls,
            ft.TextButton("Open video by path", icon=ft.Icons.FOLDER_OPEN,
                          on_click=self._open_by_path),
            ft.Divider(color=BORDER_COLOR),
            ft.Text("02  /  TRANSCRIBE", size=11, color=TEXT_DARK, font_family="Inter-Bold", weight=ft.FontWeight.BOLD),
            self.model, self.model_notice, self.reels_mode, self.words_per_line,
            self.transcribe_button, self.split_reels_button,
            ft.Divider(color=BORDER_COLOR),
            ft.Text("03 / STYLE", size=11, color=TEXT_DARK, font_family="Inter-Bold", weight=ft.FontWeight.BOLD),
            self.kit_select, self.kit_name,
            ft.Row([ft.ElevatedButton("Save / Update", bgcolor=ACCENT_COLOR, color=TEXT_DARK,
                                      on_click=self._save_kit), self.kit_delete]),
            self.kit_notice, self.casing, self.strip_punct,
            self.position_controls, self.highlight, self.highlight_color,
            ft.Text("Font size", size=12, color=TEXT_DARK), self.font_size, self.color,
            ft.Text("Outline / box padding", size=12, color=TEXT_DARK), self.outline, self.box,
            ft.Text("Preview and export share the same font, wrapping, and margins. Sizes use a 720p reference.",
                    size=11, color=TEXT_DARK),
        ]
        # Only settings scroll. The monitor and its scrubber stay docked above
        # this expanded viewport, with a gutter for the scrollbar.
        self.left_content = ft.Column([
            ft.Container(control, width=float("inf"), padding=ft.padding.only(right=10,
                top=12 if i == 0 else 0, bottom=16 if i == len(sidebar_controls)-1 else 0))
            for i, control in enumerate(sidebar_controls)
        ], spacing=13, scroll=ft.ScrollMode.AUTO, expand=True)
        self.preview_size = ft.Slider(min=180, max=340, divisions=32, value=250,
            label="{value}px", expand=True, height=24, active_color=ACCENT_COLOR,
            on_change=self._preview_size_changed)
        self.monitor = ft.Container(ft.Stack([
            ft.Container(self.thumbnail, alignment=ft.alignment.center,
                         top=0, left=0, right=0, bottom=0),
            self.preview_metadata,
        ], expand=True), width=float("inf"), height=250, bgcolor="#1A120B",
            border_radius=10, clip_behavior=ft.ClipBehavior.HARD_EDGE)
        self.preview_dock = ft.Column([
            self.monitor, self.transport, self.transport_notice,
            ft.Row([ft.Text("Preview Size", size=11, color=TEXT_DARK), self.preview_size]),
            self.preview_hint, self.preview_clock,
        ], spacing=6, tight=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        self.sidebar = ft.Column([
            self.preview_dock, ft.Divider(color=BORDER_COLOR), self.left_content,
        ], spacing=10, expand=True)
        self.left = self._panel(
            self.sidebar, width=360, expand=False,
            theme=ft.Theme(font_family="Inter", scrollbar_theme=ft.ScrollbarTheme(
                track_visibility=False, thickness=3, radius=3,
                thumb_color=ft.Colors.with_opacity(0.28, TEXT_DARK),
                cross_axis_margin=1, main_axis_margin=4, interactive=True,
            )),
        )

        self.count = ft.Text("0 captions", color=TEXT_DARK, size=12)
        self.add_button = ft.TextButton("Add caption", icon=ft.Icons.ADD, on_click=self._add_caption)
        self.rows = ft.ListView(expand=True, spacing=9, padding=0)
        self.previous_button = ft.IconButton(ft.Icons.CHEVRON_LEFT, tooltip="Previous 20 captions",
                                              on_click=self._previous)
        self.next_button = ft.IconButton(ft.Icons.CHEVRON_RIGHT, tooltip="Next 20 captions",
                                          on_click=self._next)
        self.pagination = ft.Text("Page 1 of 1", color=TEXT_DARK, size=12)
        self.srt_button = ft.ElevatedButton("Export .srt", bgcolor=ACCENT_COLOR, color=TEXT_DARK, icon=ft.Icons.SUBTITLES_OUTLINED,
                                            on_click=self._save_srt)
        self.render_button = ft.ElevatedButton("Render video", icon=ft.Icons.DOWNLOAD,
                                                bgcolor=ACCENT_COLOR, color=BG_COLOR,
                                                on_click=self._save_video)
        self.editor_content = ft.Column([
            ft.Row([ft.Column([ft.Text("Caption editor", size=24, font_family="Inter-SemiBold", weight=ft.FontWeight.W_600),
                               self.count], spacing=3), self.add_button],
                   alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ft.Text("Fine-tune each line and its timing before you export.", color=TEXT_DARK, size=13),
            ft.Divider(color=BORDER_COLOR),
            self.rows,
            ft.Row([self.previous_button, self.pagination, self.next_button],
                   alignment=ft.MainAxisAlignment.CENTER),
            ft.Divider(color=BORDER_COLOR),
            ft.Row([self.srt_button, self.render_button], wrap=True,
                   alignment=ft.MainAxisAlignment.END),
        ], spacing=12, expand=True)
        self.right = self._panel(self.editor_content, expand=True)
        self.resize_handle = ft.GestureDetector(
            content=ft.Container(bgcolor=ft.Colors.TRANSPARENT), width=18,
            mouse_cursor=ft.MouseCursor.RESIZE_LEFT_RIGHT, drag_interval=16,
            on_pan_update=self._resize_sidebar)
        self.split = ft.Row([self.left, self.resize_handle, self.right], spacing=0, expand=True,
                            vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        self.body = ft.Container(self.split, expand=True)
        self.tool_notice = ft.Text(size=11, color=TEXT_LIGHT, visible=False)
        page.add(
            ft.Row([
                ft.Row([ft.Container(ft.Icon(ft.Icons.CLOSED_CAPTION, color=BG_COLOR, size=25),
                                     bgcolor=ACCENT_COLOR, border_radius=11, padding=10),
                        ft.Column([ft.Text("ClipsFlow", color=TEXT_LIGHT, size=28, font_family="Inter-Bold", weight=ft.FontWeight.BOLD),
                                   ft.Text("A little polish. Every word.", color=TEXT_LIGHT, size=12)], spacing=0)]),
                ft.Container(ft.Text("●  OFFLINE STUDIO", size=11, color=TEXT_DARK),
                             bgcolor=ACCENT_COLOR, padding=ft.padding.symmetric(10, 14), border_radius=20),
            ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            self.body,
            ft.Column([self.progress, self.tool_notice, self.status], spacing=7),
        )
        self._model_notice()
        self._rebuild_rows()
        self._refresh_controls()

    async def start(self) -> None:
        self.page.run_task(self._pump)
        self.page.run_task(self._player_loop)
        self._submit("startup", self.runtime.start)

    def _message(self, text: str, error: bool = False) -> None:
        self.status.value = text
        self.status.color = ACCENT_COLOR if error else TEXT_LIGHT

    def _refresh_controls(self) -> None:
        self.pick_button.disabled = self.busy or self.executable is None
        self.transcribe_button.disabled = (self.busy or self.video is None or not self.video.has_audio
                                            or not model_path(self.model.value).is_file())
        self.transcribe_button.disabled = (self.transcribe_button.disabled or not self.range_valid
                                           or self._playback_duration() < 500 or self.executable is None
                                           or importlib.util.find_spec("whisper") is None)
        self.model.disabled = self.busy
        self.words_per_line.disabled = not self.reels_mode.value or self.busy
        self.split_reels_button.disabled = self.busy or not self.reels_mode.value or not self.drafts
        self.highlight.disabled = not self.reels_mode.value
        self.highlight_color.disabled = not self.reels_mode.value or not self.highlight.value
        self.color.disabled = self.reels_mode.value and self.highlight.value
        self.left_content.disabled = self.busy
        self.editor_content.disabled = self.busy
        self.srt_button.disabled = self.busy or not self.drafts
        self.render_button.disabled = self.busy or not self.drafts or self.video is None
        self.srt_button.disabled = self.srt_button.disabled or not self.range_valid or not self._range_matches()
        self.render_button.disabled = self.render_button.disabled or not self.range_valid or not self._range_matches()
        self.previous_button.disabled = self.page_index == 0
        self.next_button.disabled = (self.page_index + 1) * PAGE_SIZE >= len(self.drafts)
        self.progress.visible = self.busy
        self._sync_transport()

    def _submit(self, kind: str, function: Callable, *arguments) -> None:
        if self.busy:
            return
        if kind != "startup":
            try:
                self.tool_notice.value = self.runtime.check_tools(require_video=kind != "srt")
                self.tool_notice.visible = bool(self.tool_notice.value)
            except MediaError as exc:
                self._message(str(exc), True)
                self.page.update()
                return
        self._pause_player()
        self.busy = True
        self.progress.value = None
        self._refresh_controls()
        self.page.update()

        def work() -> None:
            event, result = "error", "Operation cancelled."
            try:
                result = function(*arguments)
                event = "done"
            except (Exception, asyncio.CancelledError) as exc:
                result = str(exc) or "Operation cancelled."
            finally:
                self.events.put((event, kind, result))

        try:
            self.page.run_thread(work)
        except Exception as exc:
            self.events.put(("error", kind, f"Could not start the worker: {exc}"))

    async def _pump(self) -> None:
        while not self.closed:
            changed = False
            while True:
                try:
                    event, kind, result = self.events.get_nowait()
                except queue.Empty:
                    break
                changed = True
                try:
                    if event in {"player_ready", "player_failed"}:
                        self._accept_player_result(kind, result, failed=event == "player_failed")
                    elif event == "preview":
                        self._accept_preview(kind, result)
                    elif event == "status":
                        self._message(result)
                    elif event == "progress":
                        self.progress.value = result
                        self._message(f"Rendering locally… {round(result * 100)}%")
                    elif event == "error":
                        self._message(result, error=True)
                    elif event == "done":
                        self._complete(kind, result)
                except Exception as exc:
                    self._message(f"Could not process {event} for {kind}: {exc}", True)
                finally:
                    if event in {"done", "error"}:
                        self.busy = False
                        self._refresh_controls()
            if self._preview_pending and not self._preview_running and time.monotonic() >= self._preview_due:
                self._start_preview_worker()
            if changed:
                self.page.update()
            await asyncio.sleep(0.12)

    def _complete(self, kind: str, result) -> None:
        if kind == "startup":
            self.executable = result
            self.tool_notice.value = self.runtime.check_tools(require_video=False)
            self.tool_notice.visible = bool(self.tool_notice.value)
            self._message("Ready. Choose a local video or add captions manually.")
        elif kind == "inspect":
            self._pause_player()
            self._transport_active = False
            self.playback_position_ms = 0
            self.video = result
            retained = []
            for path in self._player_paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    retained.append(path)  # Retry after the native client releases its file.
            self._player_paths = retained
            with self._frame_lock:
                self._frame_cache.clear()
            self.clip_start_ms, self.clip_end_ms = 0, result.duration_ms
            self.clip_start.value, self.clip_end.value = "00:00:00", format_time(result.duration_ms)
            self.clip_start.error_text = self.clip_end.error_text = None
            self.clip_controls.visible = self.range_valid = True
            self.clip_length.value = f"Clip length: {format_time(result.duration_ms)}"
            self.captions_range = None
            self.drafts = []
            self.selected_draft = None
            self._preview_key = None
            self.dirty = self.style_dirty = False
            self.page_index = 0
            self.filename.value = result.path.name
            audio = "Audio detected" if result.has_audio else "No audio · add captions manually"
            self.metadata.value = (f"{result.width} × {result.height}  ·  {format_time(result.duration_ms)}"
                                   f"  ·  {result.size_bytes / 1048576:.1f} MB\n{audio}")
            self.preview_image.src_base64 = base64.b64encode(result.thumbnail).decode("ascii")
            self.preview_image.visible = bool(result.thumbnail)
            self.preview_placeholder.visible = False
            self._rebuild_rows()
            if not result.has_audio:
                self._message("No audio track. Use + Add caption to caption this video manually.")
            elif result.duration_ms < 500:
                self._message("Video is shorter than 0.5 seconds. Use + Add caption for manual captions.")
            else:
                self._message("Video ready. Generate captions or add your own.")
        elif kind == "transcribe":
            if not result:
                self._message("No speech was detected. Use + Add caption to enter captions manually.")
                return
            ranges = normalize_cue_ranges([(cue.start_ms, cue.end_ms) for cue in result],
                                         self._playback_duration() if self.video else None)
            drafts = []
            for cue, (start, end) in zip(result, ranges):
                words = cue.words if has_word_timing(Caption(start, end, cue.text, cue.words)) else ()
                row = Draft(format_time(start), format_time(end), cue.text, words,
                            estimated_words=bool(words and cue.estimated_words))
                if (start, end) != (cue.start_ms, cue.end_ms):
                    row.timing_note = "Timing adjusted to fit adjacent captions and the 50 ms minimum."
                drafts.append(row)
            self.drafts = drafts
            self.captions_range = self._clip_range()
            self.page_index = 0
            self.dirty = True
            self.selected_draft = self.drafts[0] if self.drafts else None
            self._rebuild_rows()
            self._message(f"Generated {len(result)} captions. Review the wording and timing before export.")
        elif kind == "srt":
            self.dirty = False
            self._message(f"SRT saved: {result}")
        elif kind == "render":
            self.style_dirty = False
            self._message(f"Captioned video saved: {result}")

    async def _confirm(self, title: str, detail: str, action: Callable) -> None:
        async def accept(_):
            self.page.close(dialog)
            await action()

        async def cancel(_):
            self.page.close(dialog)

        dialog = ft.AlertDialog(modal=True, title=ft.Text(title), content=ft.Text(detail),
                                 actions=[ft.TextButton("Cancel", on_click=cancel),
                                          ft.TextButton("Continue", on_click=accept)])
        self.page.open(dialog)

    async def _choose_video(self, _) -> None:
        async def pick():
            try:
                self.video_picker.pick_files(allow_multiple=False, dialog_title="Choose a local video",
                                             file_type=ft.FilePickerFileType.ANY)
                self._message("Choose a video in the file dialog. If it does not appear, use Open video by path.")
            except Exception as exc:
                self._message(f"Could not open the file dialog: {exc}. Use Open video by path.", True)
            self.page.update()
        if self.dirty or self.style_dirty:
            await self._confirm("Replace unsaved captions?", "Export an SRT to keep the captions. Save a Brand Kit to reuse the current styling.", pick)
        else:
            await pick()

    async def _open_by_path(self, _) -> None:
        if self.busy:
            return
        field = self._field(label="Full video path", autofocus=True,
                             hint_text="/Users/yourname/Movies/video.mp4", width=540)

        async def cancel(_):
            self.page.close(dialog)

        async def load(_):
            raw = (field.value or "").strip()
            if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                raw = raw[1:-1]
            path = Path(raw).expanduser()
            if not raw or not path.is_file():
                field.error_text = "Enter the full path of an existing video file."
                self.page.update()
                return
            self.page.close(dialog)
            async def begin():
                self._message("Reading video metadata and thumbnail…")
                self._submit("inspect", inspect_video, self.executable, path)
            if self.dirty or self.style_dirty:
                await self._confirm("Replace unsaved captions?", "Export an SRT first to keep these captions.", begin)
            else:
                await begin()

        field.on_submit = load
        dialog = ft.AlertDialog(modal=True, title=ft.Text("Open a local video"),
                               content=ft.Column([
                                   ft.Text("In Finder, select the video and press Option–Command–C to copy its path. Paste it below."),
                                   field], tight=True),
                               actions=[ft.TextButton("Cancel", on_click=cancel),
                                        ft.TextButton("Open video", on_click=load)])
        self.page.open(dialog)

    async def _video_selected(self, event) -> None:
        if event.files and not self.busy:
            self._message("Reading video metadata and thumbnail…")
            self._submit("inspect", inspect_video, self.executable, Path(event.files[0].path))

    def _model_notice(self) -> None:
        checkpoint = model_path(self.model.value)
        if importlib.util.find_spec("whisper") is None:
            self.model_notice.value = "Transcription setup pending: Whisper is not installed. Manual captions and rendering are available."
            return
        self.model_notice.value = (f"Local {self.model.value} model found · CPU only" if checkpoint.is_file()
                                   else f"First-time setup: copy {checkpoint.name} into the models folder, then reselect this model. No automatic downloads.")

    async def _model_changed(self, _) -> None:
        self._model_notice()
        if self.model.value in {"medium", "medium.en", "large-v3-turbo", "large-v3"}:
            self.model_notice.value += " Larger models use more memory and can take much longer on CPU."
        self._refresh_controls()
        self.page.update()

    def _clip_range(self) -> tuple[int, int]:
        return self.clip_start_ms, (self.clip_end_ms if self.clip_end_ms is not None
                                   else getattr(self.video, "duration_ms", 0))

    def _range_matches(self) -> bool:
        return self.captions_range is None or self.captions_range == self._clip_range()

    async def _reset_range(self, _) -> None:
        if not self.video or self.busy:
            return
        self.clip_start.value = "00:00:00"
        self.clip_end.value = format_time(self.video.duration_ms)
        await self._range_changed(None)

    async def _range_changed(self, _) -> None:
        if not self.video or self.busy:
            return
        try:
            start, end = parse_time(self.clip_start.value), parse_time(self.clip_end.value)
            validate_clip_range(start / 1000, end / 1000, self.video.duration_ms / 1000)
        except ValueError as exc:
            self.range_valid = False
            self.clip_end.error_text = str(exc)
            self.clip_length.value = "Enter a valid clip range"
            self._preview_request_id += 1
            self._preview_pending = self._preview_key = None
            self.preview_hint.value = "Correct the clip range to update the preview."
        else:
            if self.drafts and self.captions_range is None:
                self.captions_range = self._clip_range()
            self.clip_start_ms, self.clip_end_ms = start, end
            self._transport_active = False
            self.playback_position_ms = 0
            self.range_valid = True
            self.clip_end.error_text = None
            self.clip_length.value = f"Clip length: {format_time(end - start)}"
            self.selected_draft = None
            if end - start < 500:
                self._message("Clip is shorter than 0.5 seconds. Use + Add caption for manual captions.")
            elif not self._range_matches():
                self._message("Clip range changed. Regenerate captions, or reset the range to reuse existing captions.", True)
            else:
                self._message("Clip range ready. Caption times are relative to the selected clip.")
            self.sync_preview(update=False)
        self._refresh_controls()
        self.page.update()

    async def _transcribe_clicked(self, _) -> None:
        if not self.video or self.busy or not self.range_valid:
            return
        async def begin():
            self._model_notice()
            if not self.video.has_audio or self._playback_duration() < 500:
                self._message("Transcription needs audio and at least 0.5 seconds. Use + Add caption.")
                self.page.update()
                return
            if not model_path(self.model.value).is_file() or importlib.util.find_spec("whisper") is None:
                self._message(self.model_notice.value, True)
                self._refresh_controls()
                self.page.update()
                return
            self._message("Preparing local transcription…")
            self._submit("transcribe", transcribe, self.video.path, self.model.value,
                         lambda message: self.events.put(("status", "transcribe", message)),
                         bool(self.reels_mode.value), int(self.words_per_line.value),
                         self._clip_range()[0] / 1000, self._clip_range()[1] / 1000, self.runtime.session_dir)
        if self.drafts:
            await self._confirm("Regenerate captions?", "This replaces the current caption rows. Export an SRT first to keep them.", begin)
        else:
            await begin()

    async def _reels_changed(self, event) -> None:
        if getattr(event, "control", None) is self.reels_mode:
            self.strip_punct.value = bool(self.reels_mode.value)
        self._refresh_controls()
        self.sync_preview()

    async def _split_reels_clicked(self, _) -> None:
        if self.busy or not self.reels_mode.value:
            return
        try:
            captions = self._captions()
            segments = [{"start": c.start_ms / 1000, "end": c.end_ms / 1000, "text": c.text,
                         "estimated_words": c.estimated_words,
                         "words": [{"word": w.text, "start": w.start_ms / 1000, "end": w.end_ms / 1000}
                                   for w in c.words] if has_word_timing(c) else []} for c in captions]
            result = captions_from_segments(chunk_transcript_for_reels(segments, int(self.words_per_line.value)))
            self._complete("transcribe", result)
            missing = sum(not has_word_timing(c) for c in result)
            self._message(f"Reels splitting applied: {len(result)} captions." +
                          (f" Word highlighting unavailable on {missing} untimed captions." if missing else ""))
            self._refresh_controls()
        except ValueError as exc:
            self._message(str(exc), True)
        self.page.update()

    def _draft_caption(self, draft: Draft) -> Caption:
        duration = self._playback_duration() if self.video else None
        start, end = caption_bounds(draft.start, draft.end, duration)
        caption = Caption(start, end, draft.text, draft.words, draft.estimated_words)
        if draft.edited and (draft.measured_range != (start, end) or not has_word_timing(caption)):
            return Caption(start, end, draft.text, distribute_words(start, end, draft.text), estimated_words=True)
        return caption

    def _timing_notice(self, draft: Draft) -> str:
        try:
            caption = self._draft_caption(draft)
            valid = has_word_timing(caption)
            if valid and caption.estimated_words:
                return "Estimated word timing · highlights spaced evenly across edited text."
        except ValueError:
            valid = False
        return ("Word timings ready · scrub the preview to inspect highlighting." if valid else
                "Word timing unavailable · this caption displays without word highlighting.")

    @property
    def active_style(self) -> dict:
        return {"font_size": round(self.font_size.value), "color": self.color.value,
                "outline": round(self.outline.value), "background": bool(self.box.value),
                "highlight_words": bool(self.reels_mode.value and self.highlight.value),
                "highlight_color": self.highlight_color.value,
                "casing": self.casing.value, "strip_trailing_punct": bool(self.strip_punct.value),
                "canvas_format": self.canvas_format.value, "pos_x": self.pos_x, "pos_y": self.pos_y}

    def _kit_menu(self):
        self.kit_select.options = [ft.dropdown.Option(name) for name in
                                   (*BUILTINS, *sorted(self.presets.kits, key=str.casefold))]
        self.kit_select.value = self.presets.active
        self.kit_delete.disabled = self.presets.active not in self.presets.kits

    def _apply_kit(self, name):
        values = (BUILTINS | self.presets.kits)[name]
        for key, control in self._kit_controls.items():
            control.value = str(values[key]) if key == "words_per_line" else values[key]
        self.pos_x, self.pos_y = values["pos_x"], values["pos_y"]
        self.kit_name.value = name if name in self.presets.kits else ""

    def _commit_kit(self, kits, active, *, save_name=None):
        try:
            self.presets.commit(kits, active, save_name=save_name)
        except (OSError, ValueError) as exc:
            self.kit_notice.value = f"Could not save brand kits: {exc}"
            self._kit_menu()
            self.page.update()
            return False
        self._kit_menu()
        return True

    async def _load_kit(self, _):
        name = self.kit_select.value
        if name and self._commit_kit(self.presets.kits, name):
            self._apply_kit(name)
            self.kit_notice.value = f"Loaded {name}."
            await self._style_changed(None)

    async def _save_kit(self, _):
        name = (self.kit_name.value or "").strip()
        if not name:
            return
        if name.casefold() in {n.casefold() for n in BUILTINS}:
            self.kit_notice.value = "Choose a name other than a built-in preset."
        else:
            name = next((n for n in self.presets.kits if n.casefold() == name.casefold()), name)
            values = {k:c.value for k,c in self._kit_controls.items()}
            values.update(font_size=round(self.font_size.value), outline_padding=round(self.outline.value),
                          words_per_line=int(self.words_per_line.value), pos_x=self.pos_x, pos_y=self.pos_y)
            if self._commit_kit(self.presets.kits | {name: values}, name, save_name=name):
                name = self.presets.active
                self.style_dirty = False
                self.kit_notice.value = f"Saved {name}."
                self.kit_name.value = name
        self.page.update()

    async def _delete_kit(self, _):
        name = self.kit_select.value
        if name in self.presets.kits and self._commit_kit({k:v for k,v in self.presets.kits.items() if k != name}, None):
            self.kit_notice.value = f"Deleted {name}."
            self.kit_name.value = ""
            self.page.update()

    def _preset_handler(self, name: str):
        async def apply(_):
            self.font_size.value = 28 if name == "reels" else 24
            self.color.value = "#FFFF00" if name == "reels" else "#FFFFFF"
            self.outline.value = 2
            self.box.value = name == "box"
            if name == "reels":
                self.highlight_color.value = "#FFFF00"
            await self._style_changed(None)
        return apply

    def _preview_geometry(self) -> None:
        width, height = canvas_dimensions(self.video, self.canvas_format.value)
        window_width = self.page.width or 1260
        available = max(1, (self.sidebar_width - 48) if window_width >= 1000 else window_width - 100)
        # Keep settings reachable when transport and timecode are visible.
        height_budget = max(180, (getattr(self.page, "height", None) or 900) - 450)
        self.monitor.height = min(self.preview_size.value, height_budget)
        height_limit = self.monitor.height - 2
        self.preview_width = max(1, int(min(available, height_limit * width / height)))
        self.preview_height = max(1, round(self.preview_width * height / width))
        self.thumbnail.width = self.preview_width + 2
        self.thumbnail.height = self.preview_height + 2
        # Only the empty studio sample uses Flutter text. Loaded-video text is
        # already scaled with its frame by the shared libass preview renderer.
        scale = self.preview_height / 720.0
        self.preview_text.size = max(12, round(self.font_size.value * scale))
        self.preview_overlay.left = self.pos_x * self.preview_width
        self.preview_overlay.top = self.pos_y * self.preview_height
        self.preview_overlay.width = max(1, self.preview_width * (0.88 - 2 * abs(self.pos_x - .5)))
        self.position_guide.left = self.preview_width * .5
        self.position_crossbar.left = self.pos_x * self.preview_width - 10
        self.position_crossbar.top = self.pos_y * self.preview_height
        self.position_marker.left = self.pos_x * self.preview_width - 6
        self.position_marker.top = self.pos_y * self.preview_height - 6
        self.position_marker.visible = self._dragging
        self.position_guide.visible = self.position_crossbar.visible = self._dragging and .48 <= self.pos_x <= .52
        self.position_readout.value = f"X {self.pos_x * 100:.1f}%  ·  Y {self.pos_y * 100:.1f}%"
        for slider, value in ((self.position_x, self.pos_x), (self.position_y, self.pos_y)):
            # Normal precision range is 10–90%; reflect drag/preset extremes
            # (8–92%) exactly instead of silently showing a different value.
            slider.min, slider.max = min(10, value * 100), max(90, value * 100)
            slider.value = value * 100

    def sync_preview(self, *, update: bool = True) -> None:
        """Update state immediately and queue one debounced, exact libass image."""
        style = self.active_style
        if self.drafts and self._last_style is not None and style != self._last_style:
            if any(style[key] != self._last_style[key] for key in ("casing", "strip_trailing_punct")):
                self.dirty = True
            if any(style[key] != self._last_style[key] for key in style if key not in ("casing", "strip_trailing_punct")):
                self.style_dirty = True
        self._last_style = style
        self._sync_transport()
        if not self._transport_active and not any(row is self.selected_draft for row in self.drafts):
            self.selected_draft = self.drafts[0] if self.drafts else None
        self.preview_text.value = (self.selected_draft.text if self.selected_draft
                                   else "Sample Caption Preview")
        self.preview_text.value = format_caption_text(self.preview_text.value, self.casing.value, self.strip_punct.value)
        self.preview_text.color = "#FFFFFF" if self.active_style["highlight_words"] else self.color.value
        self._preview_geometry()
        # The small Flutter sample is only used before a video is imported.
        # Loaded videos include real libass text in their PNG, with no 8px clamp,
        # two-line limit, ellipsis, or second text overlay to alter the output.
        self.preview_overlay.visible = self.video is None
        self.preview_placeholder.visible = self.video is None and not self.drafts
        self.preview_text.style = ft.TextStyle(shadow=[
            ft.BoxShadow(color="#000000", blur_radius=1, offset=ft.Offset(1, 1))
        ] if self.outline.value else [])
        self.preview_box.bgcolor = "#000000" if self.box.value else ft.Colors.TRANSPARENT
        for row, container in self._row_views:
            container.border = ft.border.all(1, ACCENT_COLOR if row is self.selected_draft else BORDER_COLOR)
            notice = container.content.controls[2]
            notice.visible = bool(row.timing_note or (self.reels_mode.value and self.highlight.value))
            notice.value = row.timing_note
            if self.reels_mode.value and self.highlight.value:
                notice.value = " ".join(filter(None, (row.timing_note, self._timing_notice(row))))
        self._schedule_selected_frame()
        if update:
            self.page.update()

    def _position_preset(self, y: float):
        async def apply(_):
            self.pos_x, self.pos_y = .5, y
            self.sync_preview()
        return apply

    async def _position_slider_changed(self, event) -> None:
        if event.control is self.position_x:
            self.pos_x = max(.08, min(.92, float(event.control.value) / 100))
        else:
            self.pos_y = max(.08, min(.92, float(event.control.value) / 100))
        self.sync_preview()

    async def _position_drag_start(self, _) -> None:
        self._dragging = True
        self._drag_x, self._drag_y = self.pos_x, self.pos_y
        self.sync_preview()

    async def _position_drag_update(self, event) -> None:
        if not self._dragging:
            await self._position_drag_start(None)
        self._drag_x = max(.08, min(.92, self._drag_x + (event.delta_x or 0) / self.preview_width))
        self._drag_y = max(.08, min(.92, self._drag_y + (event.delta_y or 0) / self.preview_height))
        self.pos_x = .5 if .48 <= self._drag_x <= .52 else self._drag_x
        self.pos_y = self._drag_y
        self.sync_preview()

    async def _position_drag_end(self, _) -> None:
        self._dragging = False
        self.sync_preview()

    async def _style_changed(self, _) -> None:
        self._refresh_controls()
        self.sync_preview()

    def _select_draft(self, row: Draft) -> None:
        self._pause_player()
        self.player.opacity = 0
        self._transport_active = False
        self.selected_draft = row
        self.sync_preview()

    async def _preview_scrubbed(self, event) -> None:
        self._preview_time_ms = round(float(event.control.value) * 1000)
        self.sync_preview()

    def _schedule_selected_frame(self) -> None:
        self.preview_scrubber.visible = False
        if self._following_player or self.is_playing:
            return
        if self._transport_active:
            self._schedule_preview(self.playback_position_ms / 1000)
            return
        self.preview_clock.visible = bool(
            self.video and self.selected_draft and self.reels_mode.value)
        if self.selected_draft is None or not self._range_matches():
            self._preview_time_owner = None
            self._schedule_preview(0.0)
            return
        try:
            caption = self._draft_caption(self.selected_draft)
            if caption.end_ms <= caption.start_ms:
                raise ValueError("Invalid caption range")
        except ValueError:
            self._preview_request_id += 1
            self._preview_pending = None
            self._preview_key = None
            self.preview_scrubber.disabled = True
            self.preview_hint.value = "Correct the start time and end time to update the preview."
            return
        if self._preview_time_owner is not self.selected_draft or not self.reels_mode.value:
            self._preview_time_ms = caption.start_ms
            if self.reels_mode.value and has_word_timing(caption):
                first = next((word for word in caption.words if word.end_ms > word.start_ms), caption.words[0])
                self._preview_time_ms = (first.start_ms + first.end_ms) // 2
            self._preview_time_owner = self.selected_draft
        self._preview_time_ms = max(caption.start_ms, min(self._preview_time_ms, caption.end_ms - 1))
        self.preview_scrubber.disabled = False
        self.preview_scrubber.min = caption.start_ms / 1000
        self.preview_scrubber.max = max((caption.start_ms + 1) / 1000, (caption.end_ms - 1) / 1000)
        self.preview_scrubber.value = self._preview_time_ms / 1000
        active = active_word_index(caption, self._preview_time_ms)
        spoken = caption.words[active].text if active is not None else "pause / no word timing"
        self.preview_clock.value = f"{format_time(self._preview_time_ms)} · {spoken}"
        self.playback_position_ms = self._preview_time_ms
        self._sync_transport()
        self._schedule_preview(self._preview_time_ms / 1000)

    def _schedule_preview(self, timestamp: float) -> None:
        if not self.video or not self.range_valid:
            return
        # Let an in-flight drag frame finish; the next event (or release) queues
        # the latest placement. This avoids starving the preview during a drag.
        if self._dragging and self._preview_running:
            return
        start, end = (ms / 1000 for ms in self._clip_range())
        timestamp = min(max(start, timestamp + start), max(start, end - .001))
        caption_time = timestamp - start
        if self.video.frame_pts_us:
            try:
                timestamp = self.video.preview_time(timestamp, start, end)
            except MediaError as exc:
                self._preview_request_id += 1
                self._preview_pending = self._preview_key = None
                self.preview_hint.value = str(exc)
                self.preview_image.visible = False
                return
        text = (self.selected_draft.text if self.selected_draft and self._range_matches()
                else "" if self._transport_active else "Sample Caption Preview")
        style = CaptionStyle.from_mapping(self.active_style)
        caption = self._draft_caption(self.selected_draft) if self.selected_draft and self._range_matches() else None
        key = (id(self.video), self.video.path, self._clip_range(), round(caption_time * 1000), text, style, self.preview_width, caption)
        if key == self._preview_key:
            return
        self._preview_key = key
        self._preview_request_id += 1
        with self._frame_lock:
            cached = self._frame_cache.get(key)
            if cached is not None:
                self._frame_cache.move_to_end(key)
        if cached is not None:
            self._preview_pending = None
            self._show_frame(cached, timestamp)
            return
        # Immutable snapshots keep edits made during the job out of its result.
        self._preview_caption_time = caption_time
        self._preview_pending = (self._preview_request_id, self.video, timestamp,
                                 text, style, self.preview_width, caption)
        self._preview_due = time.monotonic() + (0 if self._dragging else 0.2)
        self.preview_hint.value = "Updating preview…"

    def _start_preview_worker(self) -> None:
        request = self._preview_pending
        self._preview_pending = None
        self._preview_running = True
        request_id, video, timestamp, text, style, width, caption = request
        executable = self.executable
        key = self._preview_key
        clip_offset, clip_end = (ms / 1000 for ms in self._clip_range())
        caption_time = self._preview_caption_time

        def extract() -> None:
            data, error = None, None
            try:
                if executable is None:
                    raise RuntimeError("Video tools are still starting.")
                data = render_caption_preview(executable, video, text, style, timestamp, width, caption=caption, caption_time=caption_time, session_dir=self.runtime.session_dir,
                                              clip_start=clip_offset, clip_end=clip_end)
                if data:
                    with self._frame_lock:
                        if self.video is video and not self.closed:
                            self._frame_cache[key] = data
                        while len(self._frame_cache) > 24:
                            self._frame_cache.popitem(last=False)
            except Exception as exc:
                error = str(exc)
            self.events.put(("preview", request_id, (data, timestamp, error)))

        def run_if_open():
            with self._preview_work_lock:
                if not self.closed:
                    extract()

        try:
            self.page.run_thread(run_if_open)
        except Exception as exc:
            self._accept_preview(request_id, (None, timestamp, str(exc)))
            self.page.update()

    def _accept_preview(self, request_id: int, result: tuple) -> None:
        self._preview_running = False
        if self.closed or request_id != self._preview_request_id:
            return
        data, timestamp, error = result
        if data:
            self._show_frame(data, timestamp)
        else:
            self._preview_key = None  # allow retrying the same row
            self.preview_hint.value = "Preview unavailable · previous image may be out of date."
            self.preview_hint.tooltip = error

    def _show_frame(self, data, timestamp):
        self.preview_image.src_base64 = base64.b64encode(data).decode("ascii")
        self.preview_image.visible = True
        self.preview_placeholder.visible = False
        self.preview_hint.tooltip = None
        self.preview_hint.value = f"Export preview · scene {format_time(round(timestamp * 1000))}"

    def _commit_row_times(self, row: Draft) -> None:
        duration = self._playback_duration() if self.video else None
        bounds = caption_bounds(row.start, row.end, duration)
        original = parse_time(row.start, signed=True), parse_time(row.end, signed=True)
        changes = {row: bounds}
        if bounds != original:
            # Preserve adjacency if rounding a short edit would push another cue.
            # A partially typed or deliberately overlapping row stays available for editing.
            try:
                ranges = [(parse_time(r.start, signed=True), parse_time(r.end, signed=True)) for r in self.drafts]
            except ValueError:
                ranges = []
            if ranges and all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])):
                normalized = normalize_cue_ranges(ranges, duration)
                changes.update((r, after) for r, before, after in zip(self.drafts, ranges, normalized)
                               if before != after)
        views = dict(self._row_views)
        for draft, (start, end) in changes.items():
            adjusted = draft is not row or original != (start, end)
            draft.timing_note = "Timing adjusted to fit the clip and 50 ms minimum." if adjusted else ""
            draft.edited |= adjusted
            draft.start, draft.end = format_time(start), format_time(end)
            if draft in views:
                fields = views[draft].content.controls[0].controls[1:3]
                for control, value in zip(fields, (draft.start, draft.end)):
                    control.value, control.error_text = value, None

    def _rebuild_rows(self) -> None:
        self._row_generation += 1
        generation = self._row_generation
        self.count.value = f"{len(self.drafts)} captions · HH:MM:SS,mmm, MM:SS.ms or seconds"
        self.rows.controls.clear()
        self._row_views.clear()
        if not self.drafts:
            self.rows.controls.append(ft.Container(
                ft.Column([ft.Icon(ft.Icons.SUBTITLES_OUTLINED, size=45, color=TEXT_DARK),
                           ft.Text("Give your video a voice.", size=20, weight=ft.FontWeight.W_500),
                           ft.Text("Generate captions from speech, or add your first line.", color=TEXT_DARK,
                                   text_align=ft.TextAlign.CENTER)],
                          horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=14), padding=40))
        for index in range(self.page_index * PAGE_SIZE, min(len(self.drafts), (self.page_index + 1) * PAGE_SIZE)):
            draft = self.drafts[index]

            def change(field: str, row: Draft):
                async def changed(event):
                    if generation != self._row_generation or row not in self.drafts:
                        return
                    row.edited = True
                    if field != "text":
                        row.timing_note = ""
                        try:
                            parse_time(event.control.value, signed=True)
                            event.control.error_text = None
                        except ValueError as exc:
                            event.control.error_text = str(exc)
                    if field == "text":
                        row.words = rebind_word_text(row.words, event.control.value)
                    setattr(row, field, event.control.value)
                    self.dirty = True
                    self._select_draft(row)
                return changed

            def delete(row: Draft):
                async def clicked(_):
                    if generation != self._row_generation or row not in self.drafts:
                        return
                    row_index = self.drafts.index(row)
                    removed = self.drafts.pop(row_index)
                    if removed is self.selected_draft:
                        self.selected_draft = self.drafts[min(row_index, len(self.drafts) - 1)] if self.drafts else None
                    self._pause_player()
                    self._transport_active = False
                    self.dirty = True
                    self.page_index = min(self.page_index, max(0, (len(self.drafts) - 1) // PAGE_SIZE))
                    self._rebuild_rows()
                    self._refresh_controls()
                    self.page.update()
                return clicked

            def commit_times(row: Draft):
                async def finish(_):
                    if generation != self._row_generation or row not in self.drafts:
                        return
                    try:
                        self._commit_row_times(row)
                    except ValueError as exc:
                        row.timing_note = str(exc)
                    self.sync_preview()
                return finish

            def select(row: Draft):
                async def selected(_):
                    if generation == self._row_generation:
                        self._select_draft(row)
                return selected

            time_fields = ft.Row([
                ft.Text(f"{index + 1:02}", color=TEXT_DARK, width=26, size=12, font_family="JetBrainsMono"),
                self._field(value=draft.start, label="Start", expand=True, text_size=12, text_style=ft.TextStyle(font_family="JetBrainsMono"),
                             dense=True, on_focus=select(draft), on_change=change("start", draft), on_blur=commit_times(draft)),
                self._field(value=draft.end, label="End", expand=True, text_size=12, text_style=ft.TextStyle(font_family="JetBrainsMono"),
                             dense=True, on_focus=select(draft), on_change=change("end", draft), on_blur=commit_times(draft)),
                ft.IconButton(ft.Icons.DELETE_OUTLINE, tooltip=f"Delete caption {index + 1}",
                              icon_size=18, on_click=delete(draft)),
            ], spacing=8)
            row_view = ft.Container(ft.Column([
                time_fields,
                self._field(value=draft.text, multiline=True, min_lines=1, max_lines=4,
                             text_size=14, hint_text="Write a caption…", on_focus=select(draft),
                             on_change=change("text", draft)),
                ft.Text(self._timing_notice(draft), size=10, color=TEXT_DARK,
                        visible=bool(self.reels_mode.value and self.highlight.value)),
            ], spacing=8), padding=12, bgcolor=SURFACE_COLOR, border_radius=10,
                on_click=select(draft), key=draft.key)
            self.rows.controls.append(row_view)
            self._row_views.append((draft, row_view))
        total_pages = max(1, (len(self.drafts) + PAGE_SIZE - 1) // PAGE_SIZE)
        self.pagination.value = f"Page {self.page_index + 1} of {total_pages}"
        self.sync_preview(update=False)

    async def _add_caption(self, _) -> None:
        try:
            start = self._draft_caption(self.drafts[-1]).end_ms if self.drafts else 0
        except ValueError:
            self._message("Correct the last caption's end time before adding another row.", True)
            self.page.update()
            return
        if not self.drafts:
            self.captions_range = self._clip_range() if self.video else None
        end = min(start + 2000, self._playback_duration()) if self.video else start + 2000
        if end - start < 50:
            self._message("A caption needs 50 ms. Shorten the last caption or extend the clip.")
            self.page.update()
            return
        self._pause_player()
        self._transport_active = False
        self.drafts.append(Draft(format_time(start), format_time(end), ""))
        self.selected_draft = self.drafts[-1]
        self.page_index = (len(self.drafts) - 1) // PAGE_SIZE
        self.dirty = True
        self._rebuild_rows()
        self._refresh_controls()
        self.page.update()

    async def _previous(self, _) -> None:
        self.page_index = max(0, self.page_index - 1)
        self._rebuild_rows()
        self._refresh_controls()
        self.page.update()

    async def _next(self, _) -> None:
        self.page_index = min(max(0, (len(self.drafts) - 1) // PAGE_SIZE), self.page_index + 1)
        self._rebuild_rows()
        self._refresh_controls()
        self.page.update()

    def _captions(self) -> list[Caption]:
        if not self.range_valid:
            raise ValueError("Correct the clip range before exporting or splitting.")
        if not self._range_matches():
            raise ValueError("Regenerate captions for this clip range, or restore the previous range.")
        captions = []
        for index, draft in enumerate(self.drafts, 1):
            try:
                captions.append(self._draft_caption(draft))
            except ValueError as exc:
                raise ValueError(f"Caption {index}: {exc}") from exc
        validate_captions(captions, self._clip_range()[1] - self._clip_range()[0] if self.video else None)
        return captions

    async def _save_srt(self, _) -> None:
        await self._save_dialog("srt")

    async def _save_video(self, _) -> None:
        await self._save_dialog("render")

    async def _save_dialog(self, kind: str) -> None:
        if self.busy:
            return
        try:
            captions = self._captions()
            style = CaptionStyle.from_mapping(self.active_style)
            visible_captions(captions, style, "SRT" if kind == "srt" else "MP4 caption")
        except ValueError as exc:
            self._message(str(exc), True)
            self.page.update()
            return
        self.pending_save = kind, captions, style, self._clip_range()
        stem = self.video.path.stem if self.video else "captions"
        filename = f"{stem}.srt" if kind == "srt" else f"{stem}_captioned.mp4"
        folder = self.video.path.parent if self.video else Path(__file__).resolve().parent
        field = self._field(label="Save to (full file path)", value=str(folder / filename),
                             width=580, autofocus=True)

        async def cancel(_):
            self.page.close(dialog)
            await self._save_selected(SimpleNamespace(path=None))

        async def accept(_):
            raw = (field.value or "").strip()
            if len(raw) > 1 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
                raw = raw[1:-1]
            destination = Path(raw).expanduser()
            if not raw or not destination.is_absolute() or not destination.parent.is_dir() or destination.is_dir():
                field.error_text = "Enter a full file path inside an existing folder."
                self.page.update()
                return
            self.page.close(dialog)
            await self._save_selected(SimpleNamespace(path=str(destination)))

        field.on_submit = accept
        dialog = ft.AlertDialog(modal=True,
            title=ft.Text("Save captions" if kind == "srt" else "Save captioned video"),
            content=ft.Column([
                ft.Text("The output will be saved beside your source video. You can change the full path below."),
                field], tight=True),
            actions=[ft.TextButton("Cancel", on_click=cancel),
                     ft.ElevatedButton("Save" if kind == "srt" else "Render", on_click=accept)])
        self._message("Confirm the output path in the save dialog.")
        self.page.open(dialog)

    async def _save_selected(self, event) -> None:
        pending, self.pending_save = self.pending_save, None
        self.busy = False
        self._refresh_controls()
        if not pending or not event.path:
            self._message("Export cancelled. Your captions are still here.")
            self.page.update()
            return
        kind, captions, style, clip_range = pending
        destination = Path(event.path).expanduser().resolve()
        extension = ".srt" if kind == "srt" else ".mp4"
        if destination.suffix.lower() != extension:
            destination = destination.with_name(destination.name + extension)
        if self.video and destination == self.video.path:
            self._message("Choose a destination different from the original video.", True)
            self.page.update()
            return

        async def save():
            if kind == "srt":
                self._message("Saving captions…")
                self._submit("srt", export_srt, captions, destination, style)
            else:
                self._message("Rendering captions into the video…")
                self._submit("render", render_video, self.executable, self.video, captions,
                             style, destination,
                             lambda value: self.events.put(("progress", "render", value)),
                             clip_range[0] / 1000, clip_range[1] / 1000)
        if destination.exists():
            await self._confirm("Replace existing file?", str(destination), save)
        else:
            await save()

    async def _preview_size_changed(self, _):
        self.sync_preview()

    async def _resize_sidebar(self, event):
        if (self.page.width or 1260) >= 1000:
            self.sidebar_width = max(300, min(520, self.sidebar_width + (event.delta_x or 0)))
            self.left.width = self.sidebar_width
            self.sync_preview()

    async def _resize(self, _) -> None:
        narrow = (self.page.width or 1260) < 1000
        if narrow and isinstance(self.body.content, ft.Row):
            self.left.width = None
            self.left.height = max(360, (getattr(self.page, "height", None) or 900) - 190)
            self.right.height = 650
            self.right.expand = False
            self.body.content = ft.Column([self.left, self.right], scroll=ft.ScrollMode.HIDDEN,
                                           spacing=18, expand=True,
                                           horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        elif not narrow and isinstance(self.body.content, ft.Column):
            self.left.width, self.left.height = self.sidebar_width, None
            self.right.height, self.right.expand = None, True
            self.body.content = self.split
        if narrow:
            self.left.height = max(360, (getattr(self.page, "height", None) or 900) - 190)
        self.sync_preview(update=False)
        self.page.update()

    def close_workers(self):
        self.close_player()
        # A queued executor job sees closed; a running job releases this lock
        # only after its FFmpeg call and temporary directory have finished.
        with self._preview_work_lock:
            self._preview_pending = None

    async def _window_event(self, event) -> None:
        if event.data != "close":
            return
        if self.busy:
            self._message("Please wait for the current operation to finish before closing.")
            self.page.update()
            return
        async def close():
            self._pause_player()
            self._player_cancel.set()
            self.closed = True
            self.page.update()
            await self.audio_cache.close()
            await asyncio.to_thread(self.close_workers)
            self.page.window.destroy()
        if self.dirty or self.style_dirty:
            await self._confirm("Close with unsaved captions?", "Export an SRT to keep the captions. Save a Brand Kit to reuse the current styling.", close)
        else:
            await close()
