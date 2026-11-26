"""Offline alignment, ensemble parity, and Streamlit interaction checks."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, PreTrainedTokenizerFast, XLMRobertaConfig

from src.multiconer_ner.config import Config
from src.multiconer_ner.data import Sentence
from src.multiconer_ner.demo import A5Engine, conll_output, entity_spans, highlighted_html, tokenize_text
from src.multiconer_ner.ensemble import predict_split_ensemble
from src.multiconer_ner.model import MultilingualNER

ROOT = Path(__file__).resolve().parents[1]


class TextAlignmentTests(unittest.TestCase):
    def test_unicode_words_punctuation_and_original_offsets(self):
        for text, expected in [
            ("नरेंद्र मोदी ने नई दिल्ली में भाषण दिया ।", ["नरेंद्र", "मोदी", "ने", "नई", "दिल्ली", "में", "भाषण", "दिया", "।"]),
            ("姚明出生于上海。", list("姚明出生于上海。")),
            ("New  York,\nParis!", ["New", "York", ",", "Paris", "!"]),
        ]:
            tokens, offsets = tokenize_text(text)
            self.assertEqual(tokens, expected)
            self.assertEqual([text[a:b] for a, b in offsets], expected)

    def test_whitespace_mode_preserves_dataset_tokens(self):
        self.assertEqual(tokenize_text("New York, Paris!", "whitespace")[0], ["New", "York,", "Paris!"])

    def test_bio_repairs_and_span_boundaries_preserve_whitespace(self):
        text = "New  York Paris"
        _, offsets = tokenize_text(text)
        entities = entity_spans(text, offsets, ["I-LOC", "I-LOC", "B-LOC"])
        self.assertEqual([e["text"] for e in entities], ["New  York", "Paris"])
        self.assertEqual(entities[0]["end_token_exclusive"], 2)

    def test_highlights_escape_input_and_labels(self):
        text = '<script>alert("x")</script>'
        rendered = highlighted_html(text, [{"start_char": 0, "end_char_exclusive": len(text), "type": '<img src=x onerror="alert(1)">'}])
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;img", rendered)

    def test_empty_input_rejected_before_model_load(self):
        engine = A5Engine(ROOT)
        with patch.object(engine, "load", side_effect=AssertionError("must not load")):
            with self.assertRaisesRegex(ValueError, "Enter a sentence"):
                engine.predict("  \n", "EN-English", [], "cpu")


class DemoInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        vocab = {word: i for i, word in enumerate(["<s>", "<pad>", "</s>", "<unk>", "Ada", "works", "here", "."])}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>")
        backbone = cls.root / "backbone"
        AutoModel.from_config(XLMRobertaConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                             num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
                                             pad_token_id=1)).save_pretrained(backbone)
        labels = {"O": 0, "B-Artist": 1, "I-Artist": 2}
        model = MultilingualNER(str(backbone), 3, {v: k for k, v in labels.items()}, labels, use_crf=True,
                                use_gated_fusion=True, gated_fusion_hidden=8)
        cls.paths = []
        for i in range(3):
            path = cls.root / f"ens_seed{i + 1}" / "best_model"
            # Different emissions/CRF transitions exercise averaging as well as loading.
            with torch.no_grad():
                model.classifier.bias.add_(torch.tensor([0.1, -0.2, 0.3]))
                for parameter in model.crf.parameters():
                    parameter.add_(0.1)
            model.save(path, tokenizer)
            config = Config()
            config.data.max_length = 32
            config.save_json(path / "pipeline_config.json")
            cls.paths.append(str(path))
        cls.engine = A5Engine(cls.root)
        cls.engine.load(cls.paths, "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_live_predictions_match_existing_ensemble(self):
        result = self.engine.predict("Ada works here .", "EN-English", self.paths, "cpu", "whitespace")
        expected = predict_split_ensemble(self.engine.models, [Sentence(["Ada", "works", "here", "."], ["O"] * 4, "EN-English", "demo")],
                                          self.engine.tokenizer, self.engine.label2id, "cpu", max_length=32)[0][2]
        self.assertEqual(result["raw_predicted_bio"], expected)
        self.assertEqual(len(result["members"]), 3)
        self.assertEqual(len(conll_output(result).strip().splitlines()), 4)
        json.dumps(result, ensure_ascii=False)

    def test_long_input_rejected_without_partial_output(self):
        with self.assertRaisesRegex(ValueError, "Use a shorter passage"):
            self.engine.predict("Ada " * 50, "EN-English", self.paths, "cpu")

    def test_mismatched_configuration_rejected(self):
        path = Path(self.paths[1]) / "pipeline_config.json"
        original = path.read_text()
        config = json.loads(original)
        config["data"]["max_length"] = 16
        path.write_text(json.dumps(config))
        try:
            with self.assertRaisesRegex(ValueError, "Incompatible ensemble preprocessing"):
                A5Engine(self.root).load(self.paths, "cpu")
        finally:
            path.write_text(original)

    def test_app_runs_inference_and_offers_downloads(self):
        from streamlit.testing.v1 import AppTest
        import streamlit as st
        st.cache_resource.clear()
        profile = {"name": "tiny-test-a5", "paths": tuple(self.paths), "backbone": "tiny-xlm-r",
                   "languages": ("EN-English",), "label": "Test A5"}
        with patch("src.multiconer_ner.demo.discover_profiles", return_value=[profile]), \
                patch("src.multiconer_ner.demo.A5Engine", return_value=self.engine):
            app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            app.text_area[0].set_value("Ada works here .")
            next(b for b in app.button if b.label == "Run A5 inference").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["result"]["tokens"], ["Ada", "works", "here", "."])
            self.assertEqual(len(app.get("download_button")), 2)
            # A settings change must mark the existing result as belonging to the old input.
            app.radio[0].set_value("Whitespace tokens").run()
            self.assertTrue(any("previous input/settings" in info.value for info in app.info))
            app.text_area[0].set_value("   ")
            next(b for b in app.button if b.label == "Run A5 inference").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Enter a sentence" in e.value for e in app.error))
            self.assertEqual(len(app.get("download_button")), 0)
        st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
