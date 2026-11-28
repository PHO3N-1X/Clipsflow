"""CPU-only Whisper transcription using verified local model files."""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
import wave
from pathlib import Path
import re
import unicodedata
from typing import Callable

from subtitles import Caption, WordTiming, MIN_CAPTION_MS, normalize_cue_ranges
from media import extract_clip_audio


from models_catalog import MODEL_HASHES

MODEL_DIRECTORY = Path(__file__).resolve().parent / "models"


class TranscriptionError(RuntimeError):
    pass


CONNECTORS = frozenset("a an the to and or but of in on at for with from by as into onto".split())
PHRASE_END = re.compile(r'''[,.;:!?…，。；：！？][\"'”’\)\]]*$''')
PAUSE_SECONDS = 0.35


def _connector(text: str) -> bool:
    return text.casefold().strip(".,;:!?\"'“”‘’()[]") in CONNECTORS


def balance_reels_lines(tokens: list[str], max_words_per_line: int = 3) -> str:
    """Choose two lines by visual width and word count, avoiding trailing articles."""
    if len(tokens) <= max_words_per_line:
        return " ".join(tokens)
    def width(items):
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
                   for c in " ".join(items) if not unicodedata.combining(c))
    candidates = range(max(1, len(tokens) - max_words_per_line), min(max_words_per_line, len(tokens) - 1) + 1)
    def score(index):
        return (abs(width(tokens[:index]) - width(tokens[index:]))
                + 5 * abs(index - (len(tokens) - index))
                + (25 if _connector(tokens[index - 1]) else 0)
                + (100 if min(index, len(tokens) - index) == 1 and len(tokens) > 3 else 0))
    split = min(candidates, key=score)
    return " ".join(tokens[:split]) + "\n" + " ".join(tokens[split:])


def _timed_words(segment: dict) -> list[dict]:
    """Validate all timing before splitting; never invent timing for missing words."""
    words = []
    prefix, prefix_start = "", 0.0
    try:
        cue_start, cue_end = float(segment["start"]), float(segment["end"])
        for item in segment.get("words", []):
            text = str(item["word"]).strip()
            start, end = float(item["start"]), float(item["end"])
            if not text:
                continue
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
                return []
            if round(start * 1000) < round(cue_start * 1000) or round(end * 1000) > round(cue_end * 1000):
                return []
            if words and start < words[-1]["end"] - 0.000001:
                return []
            if all(c in "“‘([{¿¡" for c in text):
                if not prefix:
                    prefix_start = start
                prefix += text
                continue
            if prefix:
                text, start = prefix + text, prefix_start
                prefix = ""
            if all(unicodedata.category(c).startswith("P") for c in text) and words:
                words[-1]["word"] += text
                words[-1]["end"] = end
            else:
                if len(text.split()) != 1:
                    return []
                words.append({"word": text, "start": start, "end": end})
        if prefix or "".join(str(segment.get("text", "")).split()) != "".join(word["word"] for word in words):
            return []
    except (KeyError, TypeError, ValueError):
        return []
    return words


def _phrase_cards(tokens: list[str], limit: int):
    """Yield token offsets and balanced text for cards of up to two lines."""
    offset = 0
    while offset < len(tokens):
        remaining = len(tokens) - offset
        count = min(2 * limit, remaining)
        if remaining == 2 * limit + 1:
            count = (remaining + 1) // 2
        while count > 1 and count < remaining and _connector(tokens[offset + count - 1]):
            count -= 1
        end = offset + count
        yield offset, end, balance_reels_lines(tokens[offset:end], limit)
        offset = end


def _untimed_cards(segment: dict, limit: int) -> list[dict]:
    tokens = segment["text"].split()
    if not tokens:
        return []
    cards = []
    first = 0
    for end, token in enumerate(tokens, 1):
        if end == len(tokens) or PHRASE_END.search(token):
            for _, stop, text in _phrase_cards(tokens[first:end], limit):
                cards.append((first + stop, text))
            first = end
    start, end = float(segment["start"]), float(segment["end"])
    start_ms = round(start * 1000)
    duration_ms = round(end * 1000) - start_ms
    if len(cards) == 1 or duration_ms < len(cards) * MIN_CAPTION_MS:
        # A dense cue can still wrap within its original interval.
        return [{**segment, "text": "\n".join(text for _, text in cards), "words": []}]
    # Estimate only card boundaries. Keep word timing explicitly unavailable.
    bounds = []
    previous = 0
    for stop, _ in cards:
        boundary = round(duration_ms * stop / len(tokens))
        bounds.append((previous, boundary))
        previous = boundary
    ranges = normalize_cue_ranges(bounds, duration_ms)
    chunks = []
    for (_, text), (first, last) in zip(cards, ranges):
        chunks.append({**segment, "start": (start_ms + first) / 1000, "end": (start_ms + last) / 1000,
                       "text": text, "words": []})
    chunks[0]["start"], chunks[-1]["end"] = start, end
    return chunks


def chunk_transcript_for_reels(segments: list[dict], max_words_per_line: int = 3) -> list[dict]:
    """Phrase-aware cards, at most two balanced lines, using original word times.

    Punctuation and pauses end phrases. Untimed cards get text layout only.
    The English connector heuristic is deliberately conservative and offline.
    """
    if not isinstance(max_words_per_line, int) or not 1 <= max_words_per_line <= 6:
        raise ValueError("Words per line must be between 1 and 6.")
    chunks, pending = [], []

    def emit_phrase(phrase):
        for first, last, text in _phrase_cards([word["word"] for word in phrase], max_words_per_line):
            group = phrase[first:last]
            card = {"start": group[0]["start"], "end": group[-1]["end"], "text": text, "words": group}
            if any(word.get("estimated") for word in group):
                card["estimated_words"] = True
            chunks.append(card)

    def flush():
        phrase = []
        for word in pending:
            if phrase and round((word["start"] - phrase[-1]["end"]) * 1000) >= round(PAUSE_SECONDS * 1000):
                emit_phrase(phrase)
                phrase = []
            phrase.append(word)
            if PHRASE_END.search(word["word"]):
                emit_phrase(phrase)
                phrase = []
        if phrase:
            emit_phrase(phrase)
        pending.clear()

    for segment in segments:
        words = _timed_words(segment)
        if not words or any(word["end"] <= word["start"] for word in words):
            flush()
            chunks.extend(_untimed_cards(segment, max_words_per_line))
        else:
            if segment.get("estimated_words"):
                for word in words:
                    word["estimated"] = True
            if pending and words[0]["start"] < pending[-1]["end"]:
                flush()
            pending.extend(words)
    flush()
    return chunks


def captions_from_segments(segments: list[dict]) -> list[Caption]:
    captions = []
    for segment in segments:
        text = str(segment["text"]).strip()
        start = max(0, round(float(segment["start"]) * 1000))
        end = round(float(segment["end"]) * 1000)
        words = tuple(WordTiming(round(word["start"] * 1000), round(word["end"] * 1000), word["word"])
                      for word in _timed_words(segment))
        if text and end > start:
            captions.append(Caption(start, end, text, words, bool(words and segment.get("estimated_words"))))
    return captions


def model_path(name: str) -> Path:
    if name not in MODEL_HASHES:
        raise TranscriptionError("Choose a supported Whisper model from the model menu.")
    return MODEL_DIRECTORY / f"{name}.pt"


def transcribe(path: Path, name: str, notify: Callable[[str], None],
               reels_mode: bool = False, max_words_per_line: int = 3,
               start_time: float = 0.0, end_time: float | None = None,
               session_dir: Path | None = None) -> list[Caption]:
    checkpoint = model_path(name)
    if not checkpoint.is_file():
        raise TranscriptionError(
            f"First-time setup: {name}.pt is missing. Provision the official model once "
            f"on a connected machine, then copy it to {checkpoint}. "
            "ClipsFlow never downloads models or sends your video online."
        )
    notify(f"Verifying local {name} model…")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODEL_HASHES[name]:
        raise TranscriptionError(f"{checkpoint.name} is incomplete or not the official model. Replace it with a verified copy.")
    try:
        import whisper
    except ImportError as exc:
        raise TranscriptionError(
            "Whisper or one of its dependencies is missing. See README.md for the "
            "wheel-only installation requirement. SRT editing and video rendering work independently."
        ) from exc
    try:
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory(prefix="clipsflow-transcribe-", dir=session_dir) as folder:
            notify("Checking the selected audio range locally…")
            audio_path = extract_clip_audio(Path(imageio_ffmpeg.get_ffmpeg_exe()), path,
                                            Path(folder) / "clip.wav", start_time, end_time)
            with wave.open(str(audio_path), "rb") as stream:
                if stream.getnframes() < stream.getframerate() / 2:
                    raise TranscriptionError("Clip is shorter than 0.5 seconds. Use + Add caption.")
                while samples := stream.readframes(16000):
                    if samples.strip(b"\x00"):
                        break
                else:
                    raise TranscriptionError("The selected audio is silent. Use + Add caption.")
            notify(f"Loading {name} on CPU…")
            whisper.torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) - 1)))
            model = whisper.load_model(str(checkpoint), device="cpu")
            notify("Transcribing locally on CPU…")
            result = model.transcribe(str(audio_path.resolve()), fp16=False, verbose=None,
                                      task="transcribe", condition_on_previous_text=False,
                                      word_timestamps=True)
        segments = result["segments"]
        if reels_mode:
            notify("Balancing Reels phrases using local word timings…")
            segments = chunk_transcript_for_reels(segments, max_words_per_line)
        captions = captions_from_segments(segments)
        if end_time is not None:
            limit = round((end_time - start_time) * 1000)
            captions = [Caption(c.start_ms, min(c.end_ms, limit), c.text,
                        tuple(WordTiming(w.start_ms, min(w.end_ms, limit), w.text)
                              for w in c.words if w.start_ms < limit))
                        for c in captions if c.start_ms < limit]
        if not captions:
            raise TranscriptionError("No speech was detected. Use + Add caption or choose a clip with speech.")
        return captions
    except TranscriptionError:
        raise
    except MemoryError as exc:
        raise TranscriptionError("Not enough memory. Choose tiny and close other applications.") from exc
    except Exception as exc:
        raise TranscriptionError(f"Local transcription failed: {exc}. Try tiny and check the video's audio.") from exc
