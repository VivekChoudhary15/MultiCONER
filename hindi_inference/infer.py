"""Run a reproducible Hindi example through the saved three-member A5 ensemble.

From the repository root: .venv/bin/python hindi_inference/infer.py
Use --sentence '...' for another whitespace-tokenized Hindi sentence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer
from src.multiconer_ner.data import NERDataset, Sentence, repair_bio_tags
from src.multiconer_ner.ensemble import load_models_from_dirs, predict_split_ensemble
from src.multiconer_ner.kb import KBIndex
from src.multiconer_ner.retriever import Retriever

PREFIX = "a5_large_run_a5_large_20261118_235848"
# Authored inputs, chosen before inference. No prediction-based selection.
CANDIDATES = [
    "नरेंद्र मोदी ने नई दिल्ली में भाषण दिया ।",
    "विराट कोहली ने मुंबई में क्रिकेट खेला ।",
    "अमिताभ बच्चन ने मुंबई में फिल्म की शूटिंग की ।",
    "सचिन तेंदुलकर का जन्म मुंबई में हुआ था ।",
    "शाहरुख खान ने नई दिल्ली में पढ़ाई की ।",
]


def entities_from_bio(tokens, tags):
    """Group valid BIO spans; retain raw predicted tags separately in results."""
    entities = []
    for i, (token, tag) in enumerate(zip(tokens, tags)):
        if tag == "O":
            continue
        if tag.startswith("B-"):
            entities.append({"text": token, "type": tag[2:],
                             "start_token": i, "end_token_exclusive": i + 1})
        else:
            entities[-1]["text"] += " " + token
            entities[-1]["end_token_exclusive"] = i + 1
    return entities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentence", help="Whitespace-separated Hindi tokens; separate punctuation with spaces")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trace", action="store_true", help="Save actual KB, subword, encoder, gate and member outputs")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    text = args.sentence or random.Random(args.seed).choice(CANDIDATES)
    tokens = text.split()
    if not tokens:
        raise ValueError("Sentence must contain at least one token")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dirs = [ROOT / "models" / f"{PREFIX}_multi_seed{i}" / "best_model" for i in (1, 2, 3)]
    configs = [json.loads((d / "pipeline_config.json").read_text()) for d in dirs]
    data_cfg = configs[0]["data"]
    fields = ["max_length", "lowercase", "context_max_tokens", "use_retrieval",
              "kb_index_dir", "retrieval_top_k", "retrieval_min_score",
              "max_context_entries", "skip_low_confidence", "context_filter_mode"]
    for cfg in configs[1:]:
        for field in fields:
            if cfg["data"][field] != data_cfg[field]:
                raise ValueError(f"Incompatible ensemble input setting: {field}")
    tokenizer = AutoTokenizer.from_pretrained(dirs[0], local_files_only=True)
    def signature(tok):
        backend = json.loads(tok.backend_tokenizer.to_str())
        backend.pop("truncation", None)
        backend.pop("padding", None)
        return backend, tok.special_tokens_map, tok.padding_side, tok.truncation_side
    for directory in dirs[1:]:
        other = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        if signature(other) != signature(tokenizer):
            raise ValueError(f"Incompatible ensemble tokenizer: {directory}")
    # O tags only mark word positions for alignment; no gold labels are supplied.
    sentence = Sentence(tokens=tokens, tags=["O"] * len(tokens),
                        language="HI-Hindi", split="custom")
    retrieval_hits = []
    if data_cfg["use_retrieval"]:
        print("Loading frozen local Hindi retrieval index...", flush=True)
        retriever = Retriever(KBIndex.load(ROOT / data_cfg["kb_index_dir"]))
        hits = retriever.retrieve(text, language="HI-Hindi", top_k=data_cfg["retrieval_top_k"])
        retrieval_hits = [{"title": entry.title, "score": float(score),
                           "description": entry.description,
                           "selected_by_filter": score >= data_cfg["retrieval_min_score"]
                                                 and rank < data_cfg["max_context_entries"]}
                          for rank, (entry, score) in enumerate(hits)]
        sentence = retriever.attach_context(
            [sentence], language="HI-Hindi", top_k=data_cfg["retrieval_top_k"],
            min_score=data_cfg["retrieval_min_score"],
            max_entries=data_cfg["max_context_entries"],
            max_tokens=data_cfg["context_max_tokens"],
            skip_low_confidence=data_cfg["skip_low_confidence"],
        )[0]
        del retriever
    print(f"Input: {text}\nLoading three multilingual checkpoints on {device}...", flush=True)
    models = load_models_from_dirs(dirs, device)
    captures = [{} for _ in models]
    handles = []
    if args.trace:
        def capture_output(index):
            def hook(module, inputs, output):
                captures[index]["logits"] = output["logits"].detach().cpu()
            return hook
        def capture_backbone(index):
            def hook(module, inputs, output):
                captures[index]["encoder_shape"] = list(output.last_hidden_state.shape)
            return hook
        def capture_gate(index):
            def hook(module, inputs, output):
                captures[index]["gates"] = output.detach().sigmoid().cpu()
            return hook
        for index, model in enumerate(models):
            handles.append(model.register_forward_hook(capture_output(index)))
            handles.append(model.backbone.register_forward_hook(capture_backbone(index)))
            if model.gated_fusion is not None:
                handles.append(model.gated_fusion.gate_out.register_forward_hook(capture_gate(index)))
    predictions = predict_split_ensemble(
        models, [sentence], tokenizer, models[0].label2id, device,
        batch_size=1, max_length=data_cfg["max_length"],
        lowercase=data_cfg["lowercase"], amp=False,
        context_max_tokens=data_cfg["context_max_tokens"], weights=[1, 1, 1],
    )
    predicted_tokens, _, raw_tags = predictions[0]
    if predicted_tokens != tokens or len(raw_tags) != len(tokens):
        raise ValueError("Input was truncated or prediction alignment failed")
    tags = repair_bio_tags(raw_tags)
    trace = None
    if args.trace:
        for handle in handles:
            handle.remove()
        dataset = NERDataset([sentence], tokenizer, models[0].label2id,
                             max_length=data_cfg["max_length"], lowercase=data_cfg["lowercase"],
                             context_max_tokens=data_cfg["context_max_tokens"])
        example = dataset.examples[0]
        positions = [i for i, label in enumerate(example["labels"]) if label != -100]
        context_words = dataset._context_words(sentence.context) if sentence.context else []
        # Recover the exact retained word prefix by matching the actual encoded input.
        retained = None
        for count in range(len(context_words), -1, -1):
            encoding = dataset._tokenize(context_words[:count] + tokens, truncation=True)
            if encoding["input_ids"] == example["input_ids"]:
                retained = count
                break
        if retained is None:
            raise AssertionError("Cannot recover actual context/word alignment")
        word_ids = encoding.word_ids()
        pieces = tokenizer.convert_ids_to_tokens(example["input_ids"])
        alignment = [{"word": word, "subwords": [pieces[i] for i, word_id in enumerate(word_ids)
                                                if word_id == retained + wi],
                      "first_subword_position": positions[wi]}
                     for wi, word in enumerate(tokens)]
        member_outputs = []
        word_mask = torch.tensor([[label != -100 for label in example["labels"]]], device=device)
        for model, captured in zip(models, captures):
            logits = captured["logits"]
            member_tags = model.decode(logits.to(device), word_mask)[0]
            member = {"encoder_shape": captured["encoder_shape"],
                      "emissions_shape": list(logits.shape), "predicted_bio": member_tags,
                      "word_emissions": logits[0, positions].tolist()}
            if "gates" in captured:
                gates = captured["gates"][0, positions, 0]
                member["word_gates"] = gates.tolist()
                member["gate_mean"] = gates.mean().item()
                member["gate_min"] = gates.min().item()
                member["gate_max"] = gates.max().item()
            member_outputs.append(member)
        trace = {"stages": ["input words", "Hindi BM25 retrieval", "threshold and entry cap",
                             "context budget", "subword encoding and alignment", "XLM-R encoder",
                             "gated fusion", "67-label emissions", "equal-weight ensemble CRF", "BIO and entities"],
                 "retrieval": retrieval_hits,
                 "formatted_context": sentence.context,
                 "formatted_context_word_count": len(context_words),
                 "retained_context_word_count": retained,
                 "actual_context_sent_to_encoder": " ".join(context_words[:retained]),
                 "total_subwords_with_specials": len(example["input_ids"]),
                 "context_subword_count": sum(example["context_mask"]),
                 "sentence_word_count": len(tokens),
                 "input_ids": example["input_ids"], "subword_tokens": pieces,
                 "word_alignment": alignment, "members": member_outputs,
                 "label_order": [models[0].id2label[i] for i in range(models[0].num_labels)],
                 "ensemble_predicted_bio": raw_tags,
                 "training_only": "A3 noise augmentation and auxiliary losses are disabled during inference."}
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sentence": text, "language": "HI-Hindi", "tokens": tokens,
        "raw_predicted_bio": raw_tags, "predicted_bio": tags,
        "bio_repair_applied": raw_tags != tags,
        "entities": entities_from_bio(tokens, tags),
        "selection": {"method": "user sentence" if args.sentence else "uniform random from authored candidates, before inference",
                      "seed": args.seed, "candidates": None if args.sentence else CANDIDATES},
        "model": {"name": "A5 multilingual XLM-R-large, 3-member equal-weight ensemble",
                  "checkpoint_dirs": [str(d.relative_to(ROOT)) for d in dirs],
                  "weights": [1 / 3] * 3,
                  "decoding": "Average emissions and CRF start/transition/end scores, then Viterbi",
                  "device": device, "precision": "float32", "torch_version": torch.__version__},
        "input_config": {field: data_cfg[field] for field in fields},
        "retrieved_hits": retrieval_hits, "context": sentence.context,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "evaluation": "Custom inference only; no gold labels, accuracy, or F1 are claimed.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "prediction.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if trace is not None:
        (args.output_dir / "pipeline_trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
    conll = "\n".join(f"{token}\t{tag}" for token, tag in zip(tokens, tags)) + "\n\n"
    (args.output_dir / "prediction.conll").write_text(conll)
    print(conll, flush=True)
    print(json.dumps(result["entities"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved results to {args.output_dir}; {result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
