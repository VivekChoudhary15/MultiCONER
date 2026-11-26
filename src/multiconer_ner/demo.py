"""Read-only, offline A5 inference for the Streamlit presentation app."""
from __future__ import annotations

import gc
from html import escape
import json
from pathlib import Path
import re
import threading
import time

import regex
import torch
from transformers import AutoTokenizer

from .config import Config
from .data import NERDataset, Sentence, repair_bio_tags
from .ensemble import ensemble_crf, load_models_from_dirs, normalized_weights
from .kb import KBIndex
from .retriever import Retriever


LANGUAGES = {
    "HI-Hindi": "Hindi", "EN-English": "English", "BN-Bangla": "Bangla",
    "DE-German": "German", "ES-Spanish": "Spanish", "FA-Farsi": "Farsi",
    "FR-French": "French", "IT-Italian": "Italian", "PT-Portuguese": "Portuguese",
    "SV-Swedish": "Swedish", "UK-Ukrainian": "Ukrainian", "ZH-Chinese": "Chinese",
}
EXAMPLES = {
    "HI-Hindi": "नरेंद्र मोदी ने नई दिल्ली में भाषण दिया ।",
    "EN-English": "Barack Obama visited New York and met Bill Gates.",
    "BN-Bangla": "সাকিব আল হাসান ঢাকায় ক্রিকেট খেলেন ।",
    "DE-German": "Angela Merkel besuchte Berlin.",
    "ES-Spanish": "Lionel Messi nació en Rosario.",
    "FA-Farsi": "علی دایی در تهران زندگی می‌کند .",
    "FR-French": "Emmanuel Macron a visité Paris.",
    "IT-Italian": "Leonardo da Vinci nacque in Italia.",
    "PT-Portuguese": "Cristiano Ronaldo nasceu em Portugal.",
    "SV-Swedish": "Zlatan Ibrahimović föddes i Malmö.",
    "UK-Ukrainian": "Володимир Зеленський відвідав Київ.",
    "ZH-Chinese": "姚明出生于上海。",
}
# Keep combining marks with their word; split Han into characters as in the data.
_WORD = r"(?:(?!\p{Script=Han})[\p{L}\p{M}\p{N}_\u200c\u200d])+"
_NATURAL = regex.compile(r"\p{Script=Han}|" + _WORD + r"(?:['’\-]" + _WORD + r")*|[^\s]")
PALETTE = ["#ddd6fe", "#bae6fd", "#bbf7d0", "#fde68a", "#fecdd3", "#fed7aa"]


def discover_profiles(root: Path) -> list[dict]:
    """Only offer complete three-member A5 ensembles already on disk."""
    groups = {}
    for directory in sorted((root / "models").glob("*seed*/best_model")):
        match = re.fullmatch(r"((?:a5.*|ens))_seed([123])", directory.parent.name)
        if match and (directory / "pipeline_config.json").is_file():
            groups.setdefault(match[1], {})[int(match[2])] = directory
    profiles = []
    for name, members in groups.items():
        if set(members) != {1, 2, 3}:
            continue
        paths = [members[i] for i in (1, 2, 3)]
        cfg = Config.load_json(paths[0] / "pipeline_config.json")
        multilingual = cfg.data.multilingual
        profiles.append({
            "name": name, "paths": tuple(str(p.resolve()) for p in paths),
            "backbone": cfg.model.model_name,
            "languages": tuple(LANGUAGES) if multilingual else (cfg.data.language,),
            "label": f"{'Multilingual' if multilingual else 'English'} · {cfg.model.model_name} · {name}",
        })
    return sorted(profiles, key=lambda p: (len(p["languages"]) > 1, "large" in p["backbone"], p["name"]), reverse=True)


def tokenize_text(text: str, mode: str = "natural") -> tuple[list[str], list[tuple[int, int]]]:
    if len(text) > 10000:
        raise ValueError("Please use a shorter passage (at most 10,000 characters).")
    if mode not in {"natural", "whitespace"}:
        raise ValueError("Unknown tokenization mode.")
    matches = list((_NATURAL if mode == "natural" else regex.compile(r"\S+")).finditer(text))
    if not matches:
        raise ValueError("Enter a sentence before running inference.")
    return [m.group() for m in matches], [m.span() for m in matches]


def entity_spans(text: str, offsets: list[tuple[int, int]], tags: list[str]) -> list[dict]:
    if len(offsets) != len(tags):
        raise ValueError("Prediction and input token counts differ.")
    entities = []
    for i, tag in enumerate(repair_bio_tags(tags)):
        if tag == "O":
            continue
        if tag.startswith("B-"):
            entities.append({"type": tag[2:], "start_token": i, "end_token_exclusive": i + 1,
                             "start_char": offsets[i][0], "end_char_exclusive": offsets[i][1]})
        else:
            entities[-1]["end_token_exclusive"] = i + 1
            entities[-1]["end_char_exclusive"] = offsets[i][1]
    for entity in entities:
        entity["text"] = text[entity["start_char"]:entity["end_char_exclusive"]]
    return entities


def highlighted_html(text: str, entities: list[dict]) -> str:
    """Escape all input before inserting our annotation markup."""
    types = sorted({e["type"] for e in entities})
    colors = {kind: PALETTE[i % len(PALETTE)] for i, kind in enumerate(types)}
    parts, end = [], 0
    for entity in entities:
        start, stop = entity["start_char"], entity["end_char_exclusive"]
        parts.append(escape(text[end:start]))
        parts.append(f'<mark style="background:{colors[entity["type"]]};color:#172033;'
                     'padding:0.25rem 0.4rem;border-radius:0.4rem;box-decoration-break:clone">'
                     f'{escape(text[start:stop])} <small style="font-size:0.8rem;font-weight:650">'
                     f'{escape(entity["type"])}</small></mark>')
        end = stop
    parts.append(escape(text[end:]))
    return '<div dir="auto" style="white-space:pre-wrap;line-height:2.7;font-size:1.15rem">' + "".join(parts) + "</div>"


def conll_output(result: dict) -> str:
    return "\n".join(f"{token}\t{tag}" for token, tag in zip(result["tokens"], result["predicted_bio"])) + "\n\n"


def _tokenizer_signature(tokenizer):
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    backend.pop("truncation", None)
    backend.pop("padding", None)
    return backend, tokenizer.special_tokens_map, tokenizer.padding_side, tokenizer.truncation_side


class A5Engine:
    """One cached ensemble, serialized across sessions, including tokenizer/KB use."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()
        self.key = None
        self.models = []
        self.retriever = None
        self.tokenizer = None
        self.decoder = None

    def is_loaded(self, paths, device):
        with self.lock:
            return self.key == (tuple(paths), device)

    def load(self, paths, device):
        with self.lock:
            key = (tuple(paths), device)
            if self.key == key:
                return
            if device not in {"cpu", "cuda"}:
                raise ValueError("Select CPU or CUDA.")
            if device == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable. Select CPU or Automatic.")
            if len(paths) != 3:
                raise ValueError("A5 requires three saved ensemble members.")
            configs = [Config.load_json(Path(p) / "pipeline_config.json") for p in paths]
            cfg = configs[0].data
            fields = ["max_length", "lowercase", "context_max_tokens", "use_retrieval", "multilingual", "language"]
            if cfg.use_retrieval:
                fields += ["kb_index_dir", "retrieval_top_k", "retrieval_min_score", "max_context_entries",
                           "skip_low_confidence", "context_filter_mode"]
            labels = json.loads((Path(paths[0]) / "label2id.json").read_text())
            tokenizer = AutoTokenizer.from_pretrained(paths[0], local_files_only=True)
            signature = _tokenizer_signature(tokenizer)
            for path, other in zip(paths[1:], configs[1:]):
                for field in fields:
                    if getattr(other.data, field) != getattr(cfg, field):
                        raise ValueError(f"Incompatible ensemble preprocessing: {field} in {path}")
                if json.loads((Path(path) / "label2id.json").read_text()) != labels:
                    raise ValueError(f"Incompatible ensemble labels: {path}")
                if _tokenizer_signature(AutoTokenizer.from_pretrained(path, local_files_only=True)) != signature:
                    raise ValueError(f"Incompatible ensemble tokenizer: {path}")
            if cfg.use_retrieval and cfg.context_filter_mode != "threshold":
                raise ValueError("This demo supports the saved A5 threshold context filter.")
            kb_path = self.root / cfg.kb_index_dir
            if cfg.use_retrieval and not (kb_path / "entries.json").is_file():
                raise FileNotFoundError(f"Saved retrieval index missing: {kb_path}")
            # Release the previous ensemble before loading a different track/device.
            self.key, self.models, self.decoder, self.retriever = None, [], None, None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # A small thread count avoids CPU oversubscription for short demo inputs.
            torch.set_num_threads(4)
            models = load_models_from_dirs(list(paths), device)
            weights = normalized_weights(None, len(models)).tolist()
            decoder = ensemble_crf(models, labels, weights)
            retriever = Retriever(KBIndex.load(kb_path)) if cfg.use_retrieval else None
            self.models, self.decoder, self.retriever = models, decoder, retriever
            self.tokenizer, self.config, self.label2id = tokenizer, cfg, labels
            self.weights = weights
            self.device, self.paths, self.key = device, list(paths), key

    def predict(self, text: str, language: str, paths, device: str, mode: str = "natural") -> dict:
        tokens, offsets = tokenize_text(text, mode)
        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            self.load(paths, device)
            cfg = self.config
            if language not in LANGUAGES or (not cfg.multilingual and language != cfg.language):
                raise ValueError("Choose a language supported by this training track.")
            words = [t.lower() if cfg.lowercase else t for t in tokens]
            full = self.tokenizer(words, is_split_into_words=True, truncation=False)
            if len(full["input_ids"]) > cfg.max_length:
                raise ValueError(f"This passage needs {len(full['input_ids'])} subwords; the saved model limit is "
                                 f"{cfg.max_length}. Use a shorter passage. No partial prediction was returned.")
            sentence = Sentence(tokens, ["O"] * len(tokens), language, "live-demo")
            hits = []
            if self.retriever is not None:
                retrieved = self.retriever.retrieve(" ".join(tokens), language=language, top_k=cfg.retrieval_top_k)
                selected = self.retriever.filter_by_score(retrieved, cfg.retrieval_min_score, cfg.max_context_entries)
                sentence = Sentence(tokens, sentence.tags, language, "live-demo", context=self.retriever.context_string(
                    selected, cfg.max_context_entries, cfg.context_max_tokens))
                hits = [{"title": e.title, "score": round(float(score), 4), "description": e.description,
                         "passed_filter": any(e is item for item in selected)} for e, score in retrieved]
            dataset = NERDataset([sentence], self.tokenizer, self.label2id, max_length=cfg.max_length,
                                 lowercase=cfg.lowercase, context_max_tokens=cfg.context_max_tokens)
            example = dataset.examples[0]
            positions = [i for i, label in enumerate(example["labels"]) if label != -100]
            if len(positions) != len(tokens):
                raise ValueError("The tokenizer could not align every word. Try the whitespace tokenization option.")
            inputs = {k: torch.tensor([example[k]], device=device) for k in ("input_ids", "attention_mask", "context_mask")}
            word_mask = torch.tensor([[label != -100 for label in example["labels"]]], device=device)
            avg_logits, members = None, []
            inference_started = time.perf_counter()
            for path, model, weight in zip(self.paths, self.models, self.weights):
                logits = model(**inputs)["logits"].float()
                tags = model.decode(logits, word_mask)[0]
                members.append({"checkpoint": path, "predicted_bio": tags})
                if avg_logits is None:
                    avg_logits = logits.mul(weight)
                else:
                    avg_logits.add_(logits, alpha=weight)
            primary = self.models[0]
            if self.decoder is None:
                raw_tags = primary.decode(avg_logits, word_mask)[0]
            else:
                emissions, mask, _ = primary._compact(avg_logits, word_mask)
                raw_tags = [primary.id2label[i] for i in self.decoder.decode(emissions, mask)[0]][:len(tokens)]
            inference_seconds = time.perf_counter() - inference_started
            tags = repair_bio_tags(raw_tags)
            # These are the actual retained context pieces, after the dataset's budget.
            context_ids = [piece for piece, is_context in zip(example["input_ids"], example["context_mask"]) if is_context]
            return {
                "text": text, "language": language, "tokenization": mode, "tokens": tokens,
                "token_offsets": offsets, "raw_predicted_bio": raw_tags, "predicted_bio": tags,
                "bio_repair_applied": tags != raw_tags, "entities": entity_spans(text, offsets, tags),
                "members": members, "weights": self.weights, "device": device,
                "retrieval_hits": hits, "formatted_context": sentence.context or "",
                "retained_context": self.tokenizer.decode(context_ids),
                "subword_count": len(example["input_ids"]), "context_subword_count": len(context_ids),
                "inference_seconds": round(inference_seconds, 3),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "input_config": {field: getattr(cfg, field) for field in fields_for_display()},
                "decoding": "Equal-weight mean emissions and CRF sequence scores, then Viterbi" if self.decoder else "Equal-weight mean emissions, then argmax",
            }


def fields_for_display():
    return ["max_length", "lowercase", "use_retrieval", "context_max_tokens", "retrieval_top_k",
            "retrieval_min_score", "max_context_entries", "skip_low_confidence", "use_gated_fusion"]
