"""Self-contained FFmpeg setup, metadata, and still-frame extraction."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
import asyncio
import os
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


class MediaError(RuntimeError):
    pass


def extract_preview_frame(video_path: Path, output_path: Path,
                          timestamp_sec: float = 1.0) -> Path | None:
    """Extract one frame atomically; failure never exposes an old/partial frame.

    Call from a worker thread. The caller owns the output file's lifetime.
    """
    try:
        import imageio_ffmpeg

        if not math.isfinite(timestamp_sec) or timestamp_sec < 0:
            return None
        source = video_path.expanduser().resolve(strict=True)
        target = output_path.expanduser().resolve()
        if not source.is_file() or source == target:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="clipsflow-frame-", dir=target.parent) as folder:
            frame = Path(folder) / ("frame" + (target.suffix or ".jpg"))
            result = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-y", "-ss", str(timestamp_sec), "-i", str(source),
                 "-vframes", "1", "-q:v", "2", str(frame)],
                capture_output=True, timeout=30, **process_options(),
            )
            if result.returncode or not frame.is_file() or frame.stat().st_size == 0:
                return None
            frame.replace(target)
        return output_path
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None


def process_options() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def run_ffmpeg(executable: Path, arguments: list[str], *, cwd: Path | None = None,
               timeout: int | None = 60, check: bool = True) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            [str(executable), "-nostdin", *arguments], cwd=cwd, capture_output=True,
            timeout=timeout, **process_options(),
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("FFmpeg timed out. Try a smaller local video or check the file.") from exc
    except OSError as exc:
        raise MediaError(f"Unable to start bundled FFmpeg: {exc}") from exc
    if check and result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace")[-1800:]
        raise MediaError(f"FFmpeg could not process this file.\n{detail}")
    return result


class FFmpegRuntime:
    def __init__(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="clipsflow-session-", ignore_cleanup_errors=True)
        self.session_dir = Path(self._temporary.name)
        self._old_path = os.environ.get("PATH", "")
        self.executable: Path | None = None

    def start(self) -> Path:
        try:
            import imageio_ffmpeg
            self.executable = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve(strict=True)
        except (ImportError, RuntimeError, OSError) as exc:
            raise MediaError("Local FFmpeg is required for video. Restore the imageio-ffmpeg wheel in the ClipsFlow environment. Manual SRT editing is available.") from exc
        # imageio's bundled filename is normally ffmpeg-<platform>-<version>.
        # Whisper invokes literally "ffmpeg", so PATH alone is not sufficient.
        alias_dir = Path(self._temporary.name)
        alias = alias_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not alias.exists():
            try:
                alias.symlink_to(self.executable)
            except OSError:
                shutil.copy2(self.executable, alias)
        os.environ["PATH"] = os.pathsep.join(
            [str(alias_dir), str(self.executable.parent), self._old_path]
        )
        self.check_tools()
        run_ffmpeg(self.executable, ["-version"], timeout=15)
        return self.executable

    def check_tools(self, *, require_video: bool = True) -> str:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not self.executable or not os.access(self.executable, os.X_OK):
            if require_video:
                raise MediaError("Local FFmpeg is unavailable. Restore the imageio-ffmpeg wheel and reopen ClipsFlow.")
            return "Local FFmpeg is unavailable. Manual SRT editing is available."
        return "" if ffprobe else "ffprobe unavailable · using bundled FFmpeg for stream checks."

    def close(self) -> None:
        os.environ["PATH"] = self._old_path
        self._temporary.cleanup()


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration_ms: int
    width: int
    height: int
    has_audio: bool
    size_bytes: int
    thumbnail: bytes
    sar_num: int = 1
    sar_den: int = 1
    frame_pts_us: tuple[int, ...] = field(default=(), repr=False, compare=False)

    def preview_time(self, timestamp: float, start: float, end: float) -> float:
        first = bisect_left(self.frame_pts_us, round(start * 1_000_000))
        stop = bisect_left(self.frame_pts_us, round(end * 1_000_000))
        if first >= stop:
            raise MediaError("The selected clip contains no video frames. Extend the clip range.")
        current = bisect_right(self.frame_pts_us, round(timestamp * 1_000_000), first, stop) - 1
        return self.frame_pts_us[max(first, current)] / 1_000_000

    @property
    def square_width(self) -> int:
        """Decoded display width after normalizing non-square source pixels."""
        return max(1, round(self.width * self.sar_num / self.sar_den))

    @property
    def render_width(self) -> int:
        return (self.square_width + 1) // 2 * 2

    @property
    def render_height(self) -> int:
        return (self.height + 1) // 2 * 2


def canvas_dimensions(video: VideoInfo | None, canvas_format: str) -> tuple[int, int]:
    """Shared output geometry, after rotation and square-pixel normalization."""
    if canvas_format == "vertical":
        return 1080, 1920
    if canvas_format == "square":
        return 1080, 1080
    if canvas_format == "original":
        return (video.render_width, video.render_height) if video else (1280, 720)
    raise ValueError("Choose Vertical, Square, or Original canvas format.")


def video_timeline(executable: Path, path: Path) -> tuple[tuple[int, ...], int]:
    """Index decoded presentation timestamps and durations, including VFR and reordered frames."""
    result = run_ffmpeg(executable, [
        "-v", "error", "-copyts", "-start_at_zero", "-i", str(path), "-map", "0:v:0",
        "-fps_mode", "passthrough", "-enc_time_base", "1:1000000", "-c:v", "wrapped_avframe",
        "-f", "framecrc", "-",
    ], timeout=None)
    timestamps = []
    end_us = 0
    for line in result.stdout.splitlines():
        if line.startswith(b"0,"):
            _, _, pts, duration, _ = line.split(b",", 4)
            start = int(pts)
            timestamps.append(start)
            end_us = max(end_us, start + max(1, int(duration)))
    if not timestamps:
        raise MediaError("No decodable video frames were found.")
    return tuple(timestamps), max(1, math.ceil(end_us / 1000))


def inspect_video(executable: Path, path: Path) -> VideoInfo:
    path = path.expanduser().resolve(strict=True)
    if not path.is_file():
        raise MediaError("Choose a video file, not a folder.")
    stat = path.stat()
    return _inspect_video(executable, path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=4)
def _inspect_video(executable: Path, path: Path, modified_ns: int, size_bytes: int) -> VideoInfo:
    # ffprobe is not bundled. showinfo reports the first decoded frame after
    # FFmpeg autorotation, including its sample aspect ratio (phone videos).
    result = run_ffmpeg(executable, ["-hide_banner", "-i", str(path), "-map", "0:v:0",
                                    "-vf", "showinfo", "-frames:v", "1", "-an",
                                    "-f", "null", "-"], timeout=60)
    report = result.stderr.decode("utf-8", errors="replace")
    input_report = re.split(r"^Stream mapping:\s*$", report, maxsplit=1, flags=re.MULTILINE)[0]
    dimensions = re.search(r"^\[Parsed_showinfo_[^\n]*?\bsar:(\d+)/(\d+)\s+s:(\d+)x(\d+)\b", report, re.MULTILINE)
    if not dimensions:
        raise MediaError("Could not read the video dimensions. Try an MP4 or MOV file.")
    timestamps, duration_ms = video_timeline(executable, path)
    sar_num, sar_den, width, height = map(int, dimensions.groups())
    if not sar_num or not sar_den:
        sar_num = sar_den = 1
    if not width or not height:
        raise MediaError("This video has invalid frame dimensions.")
    square_width = max(1, round(width * sar_num / sar_den))
    thumbnail = run_ffmpeg(executable, [
        "-v", "error", "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
        "-vf", f"scale={square_width}:{height},setsar=1,scale=640:360:force_original_aspect_ratio=decrease",
        "-f", "image2pipe",
        "-c:v", "mjpeg", "-",
    ]).stdout
    return VideoInfo(path, duration_ms, width, height,
                     bool(re.search(r"^\s*Stream #\d+:\d+[^\n]*?: Audio:", input_report, re.MULTILINE)), size_bytes, thumbnail, sar_num, sar_den, timestamps)


def validate_clip_range(start_time: float, end_time: float, total_duration: float) -> float:
    if not all(math.isfinite(v) for v in (start_time, end_time, total_duration)):
        raise ValueError("Clip times must be finite.")
    if start_time < 0 or start_time >= end_time or end_time > total_duration:
        raise ValueError("Choose 0 ≤ Start < End ≤ video duration.")
    return end_time - start_time


def extract_clip_audio(executable: Path, video_path: Path, output_path: Path,
                       start_time: float, end_time: float | None) -> Path:
    """Decode a range to mono PCM; preserve silence and offsets relative to its start."""
    info = inspect_video(executable, video_path)
    end_time = info.duration_ms / 1000 if end_time is None else end_time
    duration = validate_clip_range(start_time, end_time, info.duration_ms / 1000)
    if not info.has_audio:
        raise MediaError("This video has no audio to transcribe. Add captions manually.")
    if output_path.resolve() == video_path.resolve():
        raise ValueError("Audio output must differ from the source video.")
    run_ffmpeg(executable, clip_audio_args(video_path, output_path, start_time, duration),
               timeout=max(60, int(duration * 2)))
    return output_path


def clip_audio_args(video_path: Path, output_path: Path, start_time: float, duration: float) -> list[str]:
    return ["-hide_banner", "-v", "error", "-y",
        "-ss", str(start_time), "-t", str(duration), "-i", str(video_path.resolve()),
        "-map", "0:a:0", "-vn", "-af",
        f"aresample=16000:async=1:first_pts=0,apad,atrim=duration={duration}",
        "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", "-t", str(duration),
        str(output_path.resolve())]


class PreviewAudioCache:
    """One cancellable PCM slice per session, shared across style edits and seeks."""
    def __init__(self, session_dir: Path | None = None):
        self.session_dir = session_dir
        self.closed = False
        self.lock = asyncio.Lock()
        self.key = None
        self.task = None
        self.directory = None
        self.path = None

    async def select(self, executable, video, bounds):
        key = (id(video), video.path, bounds) if video and video.has_audio and bounds and executable else None
        async with self.lock:
            if self.closed or key == self.key:
                return
            await self.clear()
            self.key = key
            if key:
                self.directory = tempfile.TemporaryDirectory(prefix="clipsflow-audio-", dir=self.session_dir, ignore_cleanup_errors=True)
                self.path = Path(self.directory.name) / "clip.wav"
                self.task = asyncio.create_task(self._extract(executable, video.path, *bounds))

    async def _extract(self, executable, source, start_ms, end_ms):
        await asyncio.sleep(.25)  # coalesce typing in either trim field
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(str(executable), "-nostdin",
                *clip_audio_args(source, self.path, start_ms / 1000, (end_ms-start_ms) / 1000),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, **process_options())
            code = await asyncio.wait_for(proc.wait(), max(60, (end_ms-start_ms)/500))
            return self.path if code == 0 else None
        except (OSError, TimeoutError):
            return None
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

    async def clear(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        self.key = None
        if self.directory:
            self.directory.cleanup()
            self.directory = self.path = None

    async def close(self):
        async with self.lock:
            self.closed = True
            await self.clear()
