"""Caption data and SRT serialization; no UI or third-party dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re


@dataclass(frozen=True)
class WordTiming:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class Caption:
    start_ms: int
    end_ms: int
    text: str
    words: tuple[WordTiming, ...] = ()
    estimated_words: bool = False


def has_word_timing(caption: Caption) -> bool:
    """Only highlight complete, ordered timing that still matches edited text."""
    if not caption.words or caption.text.split() != [word.text for word in caption.words]:
        return False
    previous_end = caption.start_ms
    for word in caption.words:
        if word.start_ms < previous_end or word.end_ms < word.start_ms or word.end_ms > caption.end_ms:
            return False
        previous_end = word.end_ms
    return True


def rebind_word_text(words: tuple[WordTiming, ...], text: str) -> tuple[WordTiming, ...]:
    """A one-for-one word correction retains timing; insertions/deletions do not."""
    tokens = text.split()
    if len(tokens) != len(words):
        return ()
    return tuple(WordTiming(word.start_ms, word.end_ms, token) for word, token in zip(words, tokens))


def ass_tick(milliseconds: int) -> int:
    """ASS events have centisecond resolution; use the same rounding everywhere."""
    return (milliseconds + 5) // 10


def active_word_index(caption: Caption, timestamp_ms: int) -> int | None:
    if not has_word_timing(caption):
        return None
    tick = ass_tick(timestamp_ms)
    if not ass_tick(caption.start_ms) <= tick < ass_tick(caption.end_ms):
        return None
    return next((index for index, word in enumerate(caption.words)
                 if ass_tick(word.start_ms) <= tick < ass_tick(word.end_ms)), None)


def parse_time(value: str, *, signed: bool = False) -> int:
    """Parse seconds, MM:SS or HH:MM:SS with millisecond precision."""
    value = value.strip().replace(",", ".")
    try:
        if len(value) > 30:
            raise ValueError("Timestamp is too long.")
        sign = -1 if signed and value.startswith("-") else 1
        if sign < 0:
            value = value[1:]
        if ":" in value:
            match = re.fullmatch(r"(?:(\d+):([0-5]\d)|(\d+)):([0-5]\d)(\.\d{1,3})?", value)
            if not match:
                raise ValueError("Use MM:SS.ms, HH:MM:SS,mmm or seconds.")
            hours, minutes, short_minutes, seconds, fraction = match.groups()
            total = Decimal(int(hours or 0) * 3600 + int(minutes or short_minutes) * 60 + int(seconds))
            total += Decimal(fraction or "0")
        elif re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", value):
            total = Decimal(value)
        else:
            raise ValueError("Enter a timestamp such as 01:02.450 or 62.45.")
        total *= sign
        return int((total * 1000).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except InvalidOperation as exc:
        raise ValueError("Enter a valid timestamp, for example 00:00:02,500.") from exc


MIN_CAPTION_MS = 50


def normalize_cue_ranges(ranges: list[tuple[int, int]], duration_ms: int | None) -> list[tuple[int, int]]:
    """Reserve space for later cues while moving each boundary as little as necessary."""
    if duration_ms is not None and duration_ms < len(ranges) * MIN_CAPTION_MS:
        raise ValueError("The clip is too short to fit every caption at 50 ms each. Choose a longer range or use fewer captions.")
    normalized = []
    previous_end = 0
    for index, (start, end) in enumerate(ranges):
        start = max(start, previous_end)
        if duration_ms is not None:
            latest_end = duration_ms - (len(ranges) - index - 1) * MIN_CAPTION_MS
            start = min(start, latest_end - MIN_CAPTION_MS)
            end = min(end, latest_end)
        previous_end = max(end, start + MIN_CAPTION_MS)
        normalized.append((start, previous_end))
    return normalized


def caption_bounds(start: str, end: str, duration_ms: int | None) -> tuple[int, int]:
    raw = parse_time(start, signed=True), parse_time(end, signed=True)
    return normalize_cue_ranges([raw], duration_ms)[0]


def distribute_words(start: int, end: int, text: str) -> tuple[WordTiming, ...]:
    tokens = text.split()
    return tuple(WordTiming(start + (end-start)*i//len(tokens),
                            start + (end-start)*(i+1)//len(tokens), token)
                 for i, token in enumerate(tokens))


def format_time(milliseconds: int) -> str:
    if milliseconds < 0:
        raise ValueError("Timestamps cannot be negative.")
    seconds, fraction = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"


def validate_captions(captions: list[Caption], duration_ms: int | None = None) -> None:
    if not captions:
        raise ValueError("Add a caption or transcribe a video first.")
    previous_end = 0
    for index, caption in enumerate(captions, 1):
        if caption.start_ms < 0 or caption.end_ms <= caption.start_ms:
            raise ValueError(f"Caption {index}: end time must be after start time.")
        if caption.end_ms - caption.start_ms < MIN_CAPTION_MS:
            raise ValueError(f"Caption {index}: allow at least 50 ms for this caption.")
        if caption.start_ms < previous_end:
            raise ValueError(f"Caption {index}: captions must be in order and must not overlap.")
        if not caption.text.strip():
            raise ValueError(f"Caption {index}: enter text or delete this row.")
        if "\x00" in caption.text:
            raise ValueError(f"Caption {index}: remove the null character from the text.")
        if duration_ms is not None and caption.end_ms > duration_ms:
            raise ValueError(f"Caption {index}: end time exceeds the video duration.")
        previous_end = caption.end_ms


def to_srt(captions: list[Caption]) -> str:
    validate_captions(captions)
    blocks = []
    for index, caption in enumerate(captions, 1):
        # Blank lines separate SRT blocks, so omit empty lines inside a caption.
        lines = [line.strip() for line in caption.text.splitlines() if line.strip()]
        text = "\n".join(lines)
        blocks.append(f"{index}\n{format_time(caption.start_ms)} --> {format_time(caption.end_ms)}\n{text}\n")
    return "\n".join(blocks)
