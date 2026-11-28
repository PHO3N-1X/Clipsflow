from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, render_caption_preview, render_video, to_highlight_ass
from media import FFmpegRuntime, VideoInfo, inspect_video, run_ffmpeg
from subtitles import Caption, WordTiming, active_word_index, has_word_timing, rebind_word_text, to_srt
from transcriber import captions_from_segments, chunk_transcript_for_reels


def segment(text, start=0.0):
    words = [{"word": w, "start": round(start + i * .3, 3), "end": round(start + i * .3 + .22, 3)}
             for i, w in enumerate(text.split())]
    return {"start": words[0]["start"], "end": words[-1]["end"], "text": text, "words": words}


def timed_caption():
    return Caption(0, 1200, "WE BUILD TODAY", (WordTiming(0, 300, "WE"),
                    WordTiming(450, 750, "BUILD"), WordTiming(800, 1100, "TODAY")))


class ReelsChunkTests(unittest.TestCase):
    def test_punctuation_and_exact_word_boundaries(self):
        source = segment('Hello, this works. Try it!')
        original = copy.deepcopy(source)
        chunks = chunk_transcript_for_reels([source])
        self.assertEqual([c['text'] for c in chunks], ['Hello,', 'this works.', 'Try it!'])
        self.assertEqual(chunks[1]['start'], source['words'][1]['start'])
        self.assertEqual(chunks[1]['end'], source['words'][2]['end'])
        self.assertEqual(source, original)
        self.assertTrue(all(has_word_timing(c) for c in captions_from_segments(chunks)))

    def test_pause_and_cross_segment_continuation(self):
        first = segment('make a')
        second = segment('good choice', .6)
        chunks = chunk_transcript_for_reels([first, second])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['text'].split(), ['make', 'a', 'good', 'choice'])
        second = segment('good choice', first['end'] + .35)
        chunks = chunk_transcript_for_reels([first, second])
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1]['start'], second['start'])

    def test_four_and_five_words_balance_without_orphan_line(self):
        for text in ('make every moment count', 'this is a great idea'):
            caption = chunk_transcript_for_reels([segment(text)])[0]
            counts = [len(line.split()) for line in caption['text'].splitlines()]
            self.assertEqual(len(counts), 2)
            self.assertLessEqual(max(counts), 3)
            self.assertGreaterEqual(min(counts), 2)
            self.assertFalse(caption['text'].splitlines()[0].endswith(' a'))

    def test_capacity_splits_keep_connectors_and_all_words(self):
        text = 'make a plan and follow the steps'
        chunks = chunk_transcript_for_reels([segment(text)])
        self.assertEqual([c['text'].split() for c in chunks], [['make', 'a', 'plan'], ['and', 'follow', 'the', 'steps']])
        for limit in (2, 3, 4):
            chunks = chunk_transcript_for_reels([segment('one two three four five six seven eight nine ten eleven twelve thirteen')], limit)
            self.assertEqual(sum(len(c['words']) for c in chunks), 13)
            self.assertTrue(all(len(line.split()) <= limit for c in chunks for line in c['text'].splitlines()))

    def test_standalone_punctuation_attaches_without_lost_text(self):
        data = segment('Yes , it works .')
        data['text'] = 'Yes, it works.'
        chunks = chunk_transcript_for_reels([data])
        self.assertEqual([c['text'] for c in chunks], ['Yes,', 'it works.'])
        self.assertEqual(chunks[0]['end'], data['words'][1]['end'])

    def test_missing_or_invalid_word_timing_never_gets_invented(self):
        cases = [dict(start=0, end=2, text='Keep every word'), segment('Keep every word'),
                 segment('Keep every word')]
        cases[1]['words'][1]['end'] = cases[1]['words'][1]['start']
        cases[2]['words'][-1]['end'] += 1
        for data in cases:
            chunks = chunk_transcript_for_reels([data])
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0]['text'], data['text'])
            self.assertEqual(chunks[0]['words'], [])
        with self.assertRaises(ValueError):
            chunk_transcript_for_reels([], 0)

    def test_opening_punctuation_stays_with_following_word(self):
        data = segment('Say “ hello ” now.')
        data['text'] = 'Say “hello” now.'
        chunks = chunk_transcript_for_reels([data])
        self.assertEqual(chunks[0]['text'], 'Say “hello” now.')
        self.assertEqual(chunks[0]['words'][1]['start'], data['words'][1]['start'])

    def test_untimed_cards_wrap_and_keep_segment_endpoints(self):
        text = "One two three four five six, then seven eight nine ten."
        for duration in (1.02, .08):
            data = dict(start=5.32, end=5.32 + duration, text=text, words=[])
            chunks = chunk_transcript_for_reels([data], 2)
            self.assertEqual(chunks[0]["start"], data["start"])
            self.assertEqual(chunks[-1]["end"], data["end"])
            self.assertEqual(" ".join(" ".join(c["text"].split()) for c in chunks), text)
            for chunk in chunks:
                self.assertFalse(chunk["words"])
                self.assertTrue(all(len(line.split()) <= 2 for line in chunk["text"].splitlines()))
                self.assertGreaterEqual(round(1000 * (chunk["end"] - chunk["start"])), 50)
            self.assertTrue(all(a["end"] == b["start"] for a, b in zip(chunks, chunks[1:])))
            if duration > 1:
                self.assertGreater(len(chunks), 1)
                self.assertTrue(all(len(c["text"].splitlines()) <= 2 for c in chunks))
            else:
                self.assertEqual(len(chunks), 1)


class HighlightTests(unittest.TestCase):
    def test_highlights_preserve_srt_spaces_tabs_and_newlines(self):
        from exporter import export_srt
        from subtitles import distribute_words
        import re
        text = "Creator  test,\nkeep\t three   spaces!"
        cue = Caption(0, 1000, text, distribute_words(0, 1000, text))
        style = CaptionStyle(highlight_words=True, casing="upper", strip_trailing_punct=True)
        with tempfile.TemporaryDirectory() as folder:
            srt = export_srt([cue], Path(folder) / "spaces.srt", style)
            expected = "\n".join(srt.read_text().splitlines()[2:])
        self.assertEqual(expected, "CREATOR  TEST\nKEEP\t THREE   SPACES!")
        for event in to_highlight_ass([cue], style, 720, 720).splitlines():
            if event.startswith("Dialogue:"):
                payload = re.sub(r"\{[^}]*\}", "", event.split(",", 9)[9])
                self.assertEqual(payload.replace(r"\N", "\n"), expected)

    def test_word_changes_and_pauses_are_not_cumulative(self):
        c = timed_caption()
        self.assertEqual([active_word_index(c, t) for t in [100, 300, 600, 750, 950, 1100, 1200]],
                         [0, None, 1, None, 2, None, None])
        style = CaptionStyle(highlight_words=True)
        ass = to_highlight_ass([c], style, 1280, 720)
        events = [line for line in ass.splitlines() if line.startswith('Dialogue:')]
        self.assertEqual(len(events), 6)
        self.assertIn(r'{\1c&H6DD8C5&}WE {\1c&HFFFFFF&}BUILD', events[0])
        self.assertNotIn(r'\1c&H6DD8C5&', events[1])
        self.assertIn(r'{\1c&HFFFFFF&}WE {\1c&H6DD8C5&}BUILD', events[2])
        self.assertTrue(all(line.count(r'\1c&H6DD8C5&') <= 1 for line in events))
        self.assertIn('PrimaryColour=&H00FFFFFF&', style.force_style())
        self.assertIn('SecondaryColour=&H006DD8C5&', style.force_style())

    def test_editing_preserves_only_valid_word_alignment(self):
        c = timed_caption()
        corrected = Caption(0, 1200, 'WE SHIP TODAY', rebind_word_text(c.words, 'WE SHIP TODAY'))
        self.assertTrue(has_word_timing(corrected))
        self.assertEqual(corrected.words[1].start_ms, 450)
        self.assertEqual(rebind_word_text(c.words, 'WE SHIP IT TODAY'), ())
        self.assertFalse(has_word_timing(Caption(500, 1200, c.text, c.words)))
        ass = to_highlight_ass([Caption(0, 1200, 'Manual text')], CaptionStyle(highlight_words=True), 1280, 720)
        self.assertNotIn(r'\1c&H6DD8C5&', ass)

    def test_ass_escapes_literal_text_and_preserves_lines_and_srt(self):
        c = Caption(0, 1000, 'Literal {braces} and \\N\nnext line')
        ass = to_highlight_ass([c], CaptionStyle(highlight_words=True, highlight_color='#FFFF00'), 1280, 720)
        self.assertIn(r'\{braces\}', ass)
        self.assertIn('\\\u2060N', ass)
        self.assertIn(r'\N{\1c&HFFFFFF&}next', ass)
        self.assertIn(c.text, to_srt([c]))
        self.assertNotIn('Dialogue:', to_srt([c]))


class ReelsUITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from ui import ClipsFlowUI
        self.page = SimpleNamespace(window=SimpleNamespace(), overlay=[], width=1260,
                                    add=Mock(), update=Mock())
        self.runtime = FFmpegRuntime()
        self.ui = ClipsFlowUI(self.page, self.runtime, self.runtime.session_dir / "brand_presets.json")
        self.ui.video = VideoInfo(Path('fixture.mp4'), 3000, 640, 360, False, 0, b'')
        self.ui.reels_mode.value = True

    def tearDown(self):
        self.runtime.close()

    async def test_scrubber_changes_active_word_and_keeps_snapshot(self):
        self.ui._complete('transcribe', [timed_caption()])
        self.assertTrue(self.ui.transport.visible)
        self.ui.transport_slider.value = .6
        await self.ui.transport_slider.on_change(SimpleNamespace(control=self.ui.transport_slider))
        request = self.ui._preview_pending
        self.assertEqual(request[2], .6)
        self.assertTrue(request[4].highlight_words)
        self.assertEqual(active_word_index(request[-1], 600), 1)
        self.assertIn('BUILD', self.ui.preview_clock.value)

    async def test_editor_correction_and_word_insertion_fallback(self):
        self.ui._complete('transcribe', [timed_caption()])
        field = self.ui.rows.controls[0].content.controls[1]
        field.value = 'WE SHIP TODAY'
        await field.on_change(SimpleNamespace(control=field))
        self.assertTrue(has_word_timing(self.ui._captions()[0]))
        field.value = 'WE SHIP IT TODAY'
        await field.on_change(SimpleNamespace(control=field))
        self.assertTrue(has_word_timing(self.ui._captions()[0]))
        self.assertIn('evenly', self.ui.rows.controls[0].content.controls[2].value)
        self.assertEqual(self.ui._captions()[0].text, field.value)
        await self.ui._split_reels_clicked(None)
        self.assertTrue(all(cue.estimated_words for cue in self.ui._captions()))
        self.assertIn("Estimated", self.ui._timing_notice(self.ui.drafts[0]))

    async def test_reels_split_preserves_timings_and_balances_editor_lines(self):
        self.ui.video = None
        self.ui._complete('transcribe', captions_from_segments([segment('this is a great idea')]))
        await self.ui._split_reels_clicked(None)
        field = self.ui.rows.controls[0].content.controls[1]
        self.assertEqual(sorted(len(line.split()) for line in field.value.splitlines()), [2, 3])
        self.assertTrue(has_word_timing(self.ui._captions()[0]))
        self.assertEqual(self.ui.preview_text.value, field.value)

    async def test_split_without_word_timing_keeps_edits(self):
        self.ui._complete('transcribe', [Caption(0, 1200, 'Manual text stays on two lines')])
        await self.ui._split_reels_clicked(None)
        self.assertEqual(self.ui.drafts[0].text, 'Manual text stays\non two lines')
        self.assertIn('unavailable', self.ui.status.value)
        self.assertFalse(self.ui._captions()[0].words)

    async def test_leaving_edited_caption_preserves_raw_spacing(self):
        self.ui._complete('transcribe', captions_from_segments([segment('this is a great idea')]))
        field = self.ui.rows.controls[0].content.controls[1]
        field.value = 'this is  a great idea'
        await field.on_change(SimpleNamespace(control=field))
        self.assertIsNone(field.on_blur)
        self.assertEqual(self.ui._captions()[0].text, field.value)
        self.assertEqual(self.ui.preview_text.value, field.value)
        self.assertTrue(has_word_timing(self.ui._captions()[0]))


class HighlightPixelTests(unittest.TestCase):
    def test_preview_and_mp4_highlight_one_word_then_white_pause(self):
        runtime = FFmpegRuntime()
        exe = runtime.start()
        try:
            with tempfile.TemporaryDirectory(prefix="Reels's [é] ") as folder:
                work = Path(folder)
                source = work / 'source video.mp4'
                run_ffmpeg(exe, ['-v', 'error', '-f', 'lavfi', '-i',
                    'color=c=0x24364a:s=640x360:r=20:d=1.4', '-c:v', 'libx264', str(source)])
                info = inspect_video(exe, source)
                c = timed_caption()
                style = CaptionStyle(font_size=60, highlight_words=True)
                target = work / 'highlighted video.mp4'
                render_video(exe, info, [c], style, target, lambda _: None)
                centers = []
                for timestamp in (.1, .35, .6, .95):
                    png = work / 'preview.png'
                    png.write_bytes(render_caption_preview(exe, info, c.text, style, timestamp, 640, caption=c))
                    masks = []
                    for path, seek in ((target, timestamp), (png, 0)):
                        pixels = run_ffmpeg(exe, ['-v','error','-ss',str(seek),'-i',str(path),
                            '-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-']).stdout
                        lime = [(i % 640, i // 640) for i,(r,g,b) in enumerate(zip(pixels[0::3], pixels[1::3], pixels[2::3]))
                                if 140 < r < 230 and g > r + 5 and g > 170 and b < 150]
                        white = sum(r > 200 and g > 200 and b > 200 for r,g,b in zip(pixels[0::3],pixels[1::3],pixels[2::3]))
                        self.assertGreater(white, 60)
                        masks.append(lime)
                    if timestamp == .35:
                        self.assertEqual([len(m) for m in masks], [0, 0])
                    else:
                        self.assertTrue(all(masks))
                        for dimension in (0, 1):
                            for edge in (min, max):
                                self.assertLessEqual(abs(edge(p[dimension] for p in masks[0]) - edge(p[dimension] for p in masks[1])), 2)
                        centers.append(sum(x for x,y in masks[0]) / len(masks[0]))
                self.assertEqual(centers, sorted(centers))
                self.assertGreater(centers[-1] - centers[0], 70)
        finally:
            runtime.close()


if __name__ == '__main__':
    unittest.main()
