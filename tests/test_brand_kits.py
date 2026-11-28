from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exporter import CaptionStyle, export_srt, format_caption_text, formatted_caption, to_highlight_ass
from subtitles import Caption, WordTiming, has_word_timing
from presets import Presets
from ui import ClipsFlowUI


class BrandTests(unittest.IsolatedAsyncioTestCase):
    async def test_save_restore_update_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "brand_presets.json"
            def app():
                page = SimpleNamespace(window=SimpleNamespace(), overlay=[], width=1260, height=900, add=Mock(), update=Mock())
                return ClipsFlowUI(page, Mock(), path)
            ui = app()
            ui.kit_select.value = "Reels Yellow"
            await ui._load_kit(None)
            self.assertTrue(ui.strip_punct.value)
            ui.words_per_line.value = "4"
            ui.pos_x = .24
            ui.casing.value = "upper"
            ui.kit_name.value = " Studio "
            await ui._save_kit(None)
            restored = app()
            self.assertEqual(restored.active_style, ui.active_style)
            self.assertEqual(restored.words_per_line.value, "4")
            restored.kit_name.value = "studio"
            restored.canvas_format.value = "square"
            await restored._save_kit(None)
            self.assertEqual(list(restored.presets.kits), ["Studio"])
            self.assertEqual(app().canvas_format.value, "square")
            restored.kit_name.value = "clean white"
            await restored._save_kit(None)
            self.assertIn("built-in", restored.kit_notice.value)
            await restored._delete_kit(None)
            self.assertIsNone(Presets(path).active)
            path.write_text("{")
            self.assertTrue(app().kit_notice.value)

    def test_shared_transform_preserves_editor_and_highlights(self):
        raw = Caption(0,1000,"don't stop,\nre-edit; really?!", tuple(
            WordTiming(i*200,(i+1)*200,w) for i,w in enumerate(["don't","stop,","re-edit;","really?!"])))
        style = CaptionStyle(casing="title", strip_trailing_punct=True, highlight_words=True)
        expected = "Don't Stop\nRe-Edit; Really?!"
        self.assertEqual(formatted_caption(raw, style).text, expected)
        self.assertTrue(has_word_timing(formatted_caption(raw, style)))
        ass = to_highlight_ass([raw], style, 720, 720)
        self.assertIn("Re-Edit;", ass)
        self.assertNotIn("Stop,", ass)
        with tempfile.TemporaryDirectory() as folder:
            output = export_srt([raw], Path(folder)/"test.srt", style)
            self.assertIn(expected, output.read_text())
        self.assertIn("stop,", raw.text)
        self.assertEqual(format_caption_text("Hi...  \nOK!:","lower",True),"hi  \nok!")
