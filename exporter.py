"""SRT export and atomic MP4 rendering with a path-safe subtitle filter."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Callable

from media import MediaError, VideoInfo, process_options, run_ffmpeg, validate_clip_range, canvas_dimensions, inspect_video, video_timeline
from subtitles import Caption, active_word_index, ass_tick, has_word_timing, to_srt, validate_captions


def format_caption_text(text: str, casing: str = "original", strip_trailing_punct: bool = False) -> str:
    if casing == "upper":
        text = text.upper()
    elif casing == "lower":
        text = text.lower()
    elif casing == "title":
        text = re.sub(r"[^\W\d_]+(?:['’][^\W\d_]+)*", lambda m: m[0].capitalize(), text)
    elif casing != "original":
        raise ValueError("Unknown text casing.")
    return re.sub(r"[.,;:]+(?=[^\S\n]*$)", "", text, flags=re.MULTILINE) if strip_trailing_punct else text


def formatted_caption(caption, style):
    text = format_caption_text(caption.text, style.casing, style.strip_trailing_punct)
    words = ()
    if has_word_timing(caption):
        # Apply cleanup only at line ends, preserving each surviving word's time.
        spans = list(re.finditer(r"\S+", caption.text))
        timed = []
        for match, word in zip(spans, caption.words):
            last = re.match(r"[^\S\n]*(?:\n|$)", caption.text[match.end():])
            token = format_caption_text(word.text, style.casing, bool(last and style.strip_trailing_punct))
            if token:
                timed.append(replace(word, text=token))
        words = tuple(timed)
    return replace(caption, text=text, words=words)


@dataclass(frozen=True)
class CaptionStyle:
    font_size: int = 28
    color: str = "#FFFF00"
    outline: int = 2
    background: bool = False
    highlight_words: bool = False
    highlight_color: str = "#C5D86D"
    canvas_format: str = "original"
    casing: str = "original"
    strip_trailing_punct: bool = False
    pos_x: float = 0.50
    pos_y: float = 0.82

    @classmethod
    def from_mapping(cls, values: dict) -> "CaptionStyle":
        style = cls(**values)
        style.force_style()  # Validate before starting the rendering job.
        return style

    def force_style(self, video_width: int = 1280, video_height: int = 720) -> str:
        canvas_dimensions(None, self.canvas_format)  # Reject unknown format keys.
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in (self.pos_x, self.pos_y)):
            raise ValueError("Caption coordinates must be finite values from 0 to 1.")
        if not 12 <= self.font_size <= 72 or not 0 <= self.outline <= 8:
            raise ValueError("Font size must be 12–72 and outline width 0–8.")
        if not all(re.fullmatch(r"#[0-9A-Fa-f]{6}", color) for color in (self.color, self.highlight_color)):
            raise ValueError("Choose a valid caption color.")
        if not isinstance(video_width, int) or not isinstance(video_height, int) or min(video_width, video_height) <= 0:
            raise ValueError("Video dimensions must be positive pixel counts.")
        color = "#FFFFFF" if self.highlight_words else self.color
        scale = video_height / 720.0
        return ",".join([
            f"PlayResX={video_width}", f"PlayResY={video_height}", "WrapStyle=0",
            "ScaledBorderAndShadow=yes", "FontName=Inter 18pt",
            f"FontSize={self.font_size * scale:.6g}", f"PrimaryColour={ass_color(color, alpha=True)}",
            f"SecondaryColour={ass_color(self.highlight_color, alpha=True)}",
            "OutlineColour=&H00000000", "BackColour=&H00000000", "Bold=-1",
            # libass force_style uses multipliers here (ASS file styles use %).
            "Italic=0", "ScaleX=1", "ScaleY=1", "Spacing=0", "Angle=0",
            f"BorderStyle={3 if self.background else 1}", f"Outline={self.outline * scale:.6g}",
            "Shadow=0", "Alignment=5", f"MarginV={int(video_height * 0.06)}",
            # libass wraps within this width even with an explicit center pos.
            # Narrow the symmetric text box as its center approaches an edge.
            f"MarginL={self.wrap_margin(video_width)}", f"MarginR={self.wrap_margin(video_width)}",
        ])

    def wrap_margin(self, width: int) -> int:
        return min((width - 1) // 2, round(width * (0.06 + abs(self.pos_x - 0.5))))


def ass_color(color: str, *, alpha: bool = False) -> str:
    return f"&H{'00' if alpha else ''}{color[5:7]}{color[3:5]}{color[1:3]}&"


def _ass_escape(text: str) -> str:
    # Braces are literal glyphs; a zero-width word joiner prevents a user's
    # backslash from becoming a newline/formatting escape. SRT stays untouched.
    return "".join("\\\u2060" if c == "\\" else "\\" + c if c in "{}" else c for c in text)


def _highlight_text(caption: Caption, active: int | None, color: str) -> str:
    indices = count()

    def highlight(match):
        fill = color if next(indices) == active else "#FFFFFF"
        return "{\\1c" + ass_color(fill) + "}" + _ass_escape(match.group())

    return r"\N".join(re.sub(r"\S+", highlight, line) for line in caption.text.splitlines())


def _ass_time(tick: int) -> str:
    seconds, cs = divmod(tick, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}.{cs:02}"


def to_highlight_ass(captions: list[Caption], style: CaptionStyle, width: int,
                     height: int, freeze_at_ms: int | None = None) -> str:
    """Positioned ASS for both plain text and word highlighting.

    Highlighting uses one full-phrase event per word/gap; previous words return
    to white without moving the block. Plain captions use one event per cue.
    Source times remain milliseconds; ASS rounds to 10ms.
    """
    validate_captions(captions)
    style.force_style(width, height)
    header = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}",
              "WrapStyle: 0", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
              "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
              "Style: Default,Inter 18pt,28,&H00FFFFFF,&H006DD8C5,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,2,0,0,0,1",
              "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for raw in captions:
        caption = formatted_caption(raw, style)
        if not caption.text.strip():
            continue
        if freeze_at_ms is not None:
            intervals = [(0, 8_640_000, active_word_index(caption, freeze_at_ms))]
        else:
            start, end = ass_tick(caption.start_ms), ass_tick(caption.end_ms)
            boundaries = {start, end}
            if style.highlight_words and has_word_timing(caption):
                for word in caption.words:
                    boundaries.update((ass_tick(word.start_ms), ass_tick(word.end_ms)))
            points = sorted(boundaries)
            intervals = [(a, b, active_word_index(caption, a * 10)) for a, b in zip(points, points[1:]) if b > a]
        for start, end, active in intervals:
            text = (_highlight_text(caption, active, style.highlight_color) if style.highlight_words
                    else r"\N".join(_ass_escape(line) for line in caption.text.splitlines()))
            position = (r"{\an5\pos(" + str(round(style.pos_x * width)) + ","
                        + str(round(style.pos_y * height)) + ")}")
            text = position + text
            header.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{text}")
    return "\n".join(header) + "\n"


def subtitle_filter(work: Path, video: VideoInfo, captions: list[Caption],
                    style: CaptionStyle, freeze_at_ms: int | None = None) -> str:
    """One geometry/font/wrapping pipeline shared by preview and MP4 export."""
    width, height = canvas_dimensions(video, style.canvas_format)
    force_style = style.force_style(width, height)
    # Autorotation happens during decode. Normalize SAR before fitting the
    # whole source into the canvas; burn captions only AFTER center padding.
    filters = f"scale={video.square_width}:{video.height},setsar=1,"
    if style.canvas_format == "original":
        filters += "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=0x261C15,"
    else:
        filters += (f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
                    "force_divisible_by=2,setsar=1,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x261C15,")
    filters += "format=yuv420p"
    if not captions:
        return filters
    filename = "captions.ass"
    content = to_highlight_ass(captions, style, width, height, freeze_at_ms)
    (work / filename).write_text(content, encoding="utf-8")
    font_directory = work / "fonts"
    font_directory.mkdir(exist_ok=True)
    bundled_fonts = Path(__file__).resolve().parent / "assets" / "fonts"
    for weight in ("Regular", "SemiBold", "Bold"):
        font_filename = f"Inter-{weight}.ttf"
        shutil.copy2(bundled_fonts / font_filename, font_directory / font_filename)
    # Only fixed relative paths enter the filter, including on Windows.
    return (f"{filters},subtitles=filename={filename}:fontsdir=fonts:"
            f"force_style='{force_style}'")


def render_caption_preview(executable: Path, video: VideoInfo, text: str,
                           style: CaptionStyle, timestamp: float,
                           preview_width: int, *, caption: Caption | None = None,
                           caption_time: float | None = None, session_dir: Path | None = None,
                           clip_start: float = 0.0, clip_end: float | None = None) -> bytes:
    """Burn at export resolution, then reduce to a lossless PNG for the UI.

    Using libass here avoids Flutter/libass font metric and wrapping differences.
    The selected text is held on the requested scene independently of cue timing.
    """
    if not math.isfinite(timestamp) or timestamp < 0 or preview_width < 1:
        raise ValueError("Invalid preview time or dimensions.")
    if not video.frame_pts_us:
        video = inspect_video(executable, video.path)
    end = video.duration_ms / 1000 if clip_end is None else clip_end
    validate_clip_range(clip_start, end, video.duration_ms / 1000)
    frame_time = video.preview_time(timestamp, clip_start, end)
    # Round the seek down by one microsecond to avoid stepping past a fractional PTS.
    seek = max(0.0, frame_time - 0.000001)
    canvas_width, canvas_height = canvas_dimensions(video, style.canvas_format)
    preview_height = max(1, round(preview_width * canvas_height / canvas_width))
    captions = [Caption(0, 86_400_000, text)] if text.strip() else []
    if caption is not None and text.strip() and style.highlight_words:
        captions = [caption]
    with tempfile.TemporaryDirectory(prefix="clipsflow-preview-", dir=session_dir) as directory:
        work = Path(directory)
        filters = subtitle_filter(work, video, captions, style,
                                  round((timestamp if caption_time is None else caption_time) * 1000) if style.highlight_words else None)
        preview_filter = (f"trim=end={end - seek:.6f},setpts=PTS-STARTPTS,{filters},"
                          f"scale={preview_width}:{preview_height}:flags=lanczos,setsar=1")
        result = run_ffmpeg(executable, [
            "-hide_banner", "-v", "error", "-ss", f"{seek:.6f}",
            "-i", str(video.path.resolve()), "-map", "0:v:0", "-an", "-frames:v", "1",
            "-vf", preview_filter,
            "-f", "image2pipe", "-c:v", "png", "-threads", "1", "-",
        ], cwd=work, timeout=30)
        data = result.stdout
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise MediaError("FFmpeg did not return a preview frame. Try an earlier caption start time.")
    return data


def visible_captions(captions: list[Caption], style: CaptionStyle, output: str) -> list[Caption]:
    validate_captions(captions)
    formatted = [formatted_caption(c, style) for c in captions]
    visible = [c for c in formatted if c.text.strip()]
    if not visible:
        raise ValueError(f"No {output} entries remain after text formatting. Add caption text or turn off trailing punctuation cleanup.")
    return visible


def srt_content(captions: list[Caption], style: CaptionStyle) -> str:
    return to_srt(visible_captions(captions, style, "SRT"))


def export_srt(captions: list[Caption], destination: Path, style: CaptionStyle = CaptionStyle()) -> Path:
    content = srt_content(captions, style)
    destination = destination.expanduser().resolve()
    # Stage beside the destination so replace is atomic on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".clipsflow-", dir=destination.parent) as folder:
        staged = Path(folder) / "captions.srt"
        staged.write_text(content, encoding="utf-8")
        staged.replace(destination)
    return destination


def render_playback_preview(executable: Path, video: VideoInfo, captions: list[Caption],
                            style: CaptionStyle, destination: Path, start_time: float,
                            end_time: float, cancel: threading.Event) -> Path:
    """A local 20fps proxy with audio and identical libass layout, capped at 640px.

    Native playback of a single muxed file avoids separate audio/frame clocks.
    Source timestamps are rebased before subtitles, exactly as in MP4 export.
    """
    duration = validate_clip_range(start_time, end_time, video.duration_ms / 1000)
    if captions:
        validate_captions(captions, round(duration * 1000))
    width, height = canvas_dimensions(video, style.canvas_format)
    ratio = min(1.0, 640 / max(width, height))
    out_width = max(2, round(width * ratio / 2) * 2)
    out_height = max(2, round(height * ratio / 2) * 2)
    destination = destination.resolve()
    with tempfile.TemporaryDirectory(prefix="clipsflow-player-", dir=destination.parent) as folder:
        work = Path(folder)
        filters = subtitle_filter(work, video, captions, style)
        filters = f"fps=20,{filters},scale={out_width}:{out_height}:flags=lanczos,setsar=1"
        staged = work / "player.mp4"
        args = [str(executable), "-nostdin", "-hide_banner", "-v", "error", "-y",
                "-ss", str(start_time), "-t", str(duration), "-i", str(video.path.resolve()),
                "-map", "0:v:0", "-map", "0:a:0?", "-vf", filters,
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-g", "20",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-t", str(duration)]
        if video.has_audio:
            args += ["-af", f"aresample=async=1:first_pts=0,apad,atrim=duration={duration}"]
        args.append(str(staged))
        with (work / "error.log").open("w+b") as log:
            process = subprocess.Popen(args, cwd=work, stdout=subprocess.DEVNULL,
                                       stderr=log, **process_options())
            try:
                while process.poll() is None:
                    if cancel.wait(.05):
                        raise MediaError("Playback preparation cancelled.")
                if cancel.is_set():
                    raise MediaError("Playback preparation cancelled.")
                if process.returncode:
                    log.seek(max(0, log.tell() - 1800))
                    raise MediaError("Could not prepare playback: " + log.read().decode("utf-8", errors="replace"))
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
        if not staged.is_file() or staged.stat().st_size == 0:
            raise MediaError("FFmpeg did not create a playback preview.")
        staged.replace(destination)
    return destination


def render_video(executable: Path, video: VideoInfo, captions: list[Caption],
                 style: CaptionStyle, destination: Path,
                 progress: Callable[[float], None], start_time: float = 0.0,
                 end_time: float | None = None) -> Path:
    end_time = video.duration_ms / 1000 if end_time is None else end_time
    duration = validate_clip_range(start_time, end_time, video.duration_ms / 1000)
    validate_captions(captions, round(duration * 1000))
    visible_captions(captions, style, "MP4 caption")
    if video.frame_pts_us:
        video.preview_time(start_time, start_time, end_time)
    destination = destination.expanduser().resolve()
    if destination == video.path.resolve():
        raise ValueError("Choose a destination different from the source video.")
    filters = run_ffmpeg(executable, ["-hide_banner", "-filters"]).stdout.decode("utf-8", errors="replace")
    if not re.search(r"\bsubtitles\s", filters):
        raise MediaError("The bundled FFmpeg lacks the subtitles/libass filter. Install the platform wheel specified in requirements-ui.txt; no system FFmpeg is needed.")
    with tempfile.TemporaryDirectory(prefix=".clipsflow-", dir=destination.parent) as folder:
        work = Path(folder)
        staged = work / "render.mp4"
        video_filter = subtitle_filter(work, video, captions, style)
        # Accurate input seeking decodes/discards the GOP lead-in and rebases
        # both streams to the requested start BEFORE libass evaluates cue times.
        # Keep residual frame timestamps: separate STARTPTS resets would move
        # video relative to audio when the requested time is between frames.
        arguments = [str(executable), "-nostdin", "-hide_banner", "-v", "error", "-y",
                     "-ss", str(start_time), "-t", str(duration),
                     "-i", str(video.path.resolve()), "-map", "0:v:0", "-map", "0:a:0?",
                     "-vf", video_filter, "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                     "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                     "-t", str(duration), "-fps_mode", "vfr",
                     "-progress", "pipe:1", "-nostats", str(staged)]
        if video.has_audio:
            arguments[-1:-1] = ["-af", f"aresample=async=1:first_pts=0,apad,atrim=duration={duration}"]
        # Stderr goes to a file to avoid a pipe deadlock while reading progress.
        with (work / "ffmpeg.log").open("w+b") as error_log:
            try:
                process = subprocess.Popen(arguments, cwd=work, stdout=subprocess.PIPE,
                                           stderr=error_log, text=True, encoding="utf-8",
                                           errors="replace", **process_options())
            except OSError as exc:
                raise MediaError(f"Unable to start FFmpeg: {exc}") from exc
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    key, _, value = line.strip().partition("=")
                    if key == "out_time_us" and value.lstrip("-").isdigit():
                        progress(max(0.0, min(0.99, int(value) / (duration * 1000000))))
                code = process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                if process.stdout:
                    process.stdout.close()
            if code:
                error_log.seek(max(0, error_log.tell() - 2000))
                detail = error_log.read().decode("utf-8", errors="replace")
                raise MediaError(f"Rendering failed. Check free disk space and the video format.\n{detail}")
        if not staged.is_file() or staged.stat().st_size == 0:
            raise MediaError("FFmpeg did not produce a usable output file.")
        # Successful muxing can produce audio alone if the video stream ended early.
        video_timeline(executable, staged)
        staged.replace(destination)
        progress(1.0)
    return destination
