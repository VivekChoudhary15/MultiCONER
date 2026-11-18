"""Stage A5: Ensemble inference for MultiCoNER NER.

Loads multiple trained models and averages their logits to produce more robust
predictions. Supports ensembling across:
  * Different random seeds
  * Different backbones (xlm-roberta-base vs xlm-roberta-large)
  * Different configurations (with/without CRF, with/without gated fusion)

All models in the ensemble must share the same label space (same label2id).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .data import NERDataset, Sentence, make_collate_fn
from .model import MultilingualNER


def load_model_from_dir(model_dir: str | Path, device: str) -> MultilingualNER:
    """Load a trained MultilingualNER model from a directory."""
    model = MultilingualNER.load(model_dir)
    model.to(device)
    model.eval()
    return model


def load_models_from_dirs(model_dirs: List[str | Path], device: str) -> List[MultilingualNER]:
    """Load multiple models from directories for ensemble inference."""
    models = []
    for model_dir in model_dirs:
        model = load_model_from_dir(model_dir, device)
        models.append(model)
    return models


def predict_split_ensemble(
    models: List[MultilingualNER],
    sentences: List[Sentence],
    tokenizer,
    label2id: dict,
    device: str,
    batch_size: int = 32,
    max_length: int = 256,
    lowercase: bool = False,
    amp: bool = False,
    retriever=None,
    language: Optional[str] = None,
    context_max_tokens: int = 64,
) -> List[Tuple[List[str], List[str], List[str]]]:
    """Predict tags using an ensemble of models.

    Averages logits across all models, then decodes with the first model's
    CRF (if CRF is enabled). Returns a list of
    (tokens, true_tags, pred_tags) per sentence.

    Parameters
    ----------
    models : list of MultilingualNER
        Trained models to ensemble. All must share the same label space.
    sentences : list of Sentence
        Input sentences to predict on.
    tokenizer : transformers.PreTrainedTokenizer
        Tokenizer used for encoding.
    label2id : dict
        Mapping from label strings to integer IDs.
    device : str
        Device to run inference on ("cuda" or "cpu").
    batch_size : int, default 32
        Batch size for inference.
    max_length : int, default 256
        Maximum sequence length.
    lowercase : bool, default False
        Whether to lowercase tokens before tokenization.
    amp : bool, default False
        Use automatic mixed precision (bfloat16 on CUDA).
    retriever : Retriever, optional
        Retriever for attaching context (Stage A1+A2). If None, sentences are
        used as-is (context already attached during data loading).
    language : str, optional
        Language code for retrieval (if retriever is provided).
    context_max_tokens : int, default 64
        Maximum number of context tokens to prepend.
    """
    if not models:
        raise ValueError("At least one model is required for ensemble inference.")

    primary_model = models[0]
    primary_model.eval()
    use_amp = amp and str(device).startswith("cuda")

    # Attach retrieved context if retriever is provided
    if retriever is not None:
        sentences = retriever.attach_context(
            list(sentences),
            language=language,
            top_k=5,
            min_score=0.0,
            max_entries=3,
            max_tokens=context_max_tokens,
            skip_low_confidence=True,
        )

    dataset = NERDataset(
        sentences,
        tokenizer,
        label2id,
        max_length=max_length,
        lowercase=lowercase,
        context_max_tokens=context_max_tokens,
    )

    # Batch similar lengths together for efficiency
    order = sorted(range(len(dataset)), key=lambda i: -len(dataset.examples[i]["input_ids"]))
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=order,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )
    id2label = primary_model.id2label

    results: List[Optional[Tuple[List[str], List[str], List[str]]]] = [None] * len(dataset)
    pos = 0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            context_mask = batch["context_mask"].to(device)

            # Collect logits from all models
            all_logits = []
            for model in models:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        context_mask=context_mask,
                    )["logits"].float()
                all_logits.append(logits)

            # Average logits across all models
            avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)

            # Decode with the primary model's CRF (if enabled)
            preds = primary_model.decode(avg_logits, (labels != -100).to(device))

            for i in range(labels.shape[0]):
                lab = labels[i].tolist()
                true_seq = [id2label[l] for l in lab if l != -100]
                results[order[pos]] = (None, true_seq, preds[i])
                pos += 1

    assert len(results) == len(sentences)
    for idx, sentence in enumerate(sentences):
        _, true_seq, pred_seq = results[idx]
        results[idx] = (sentence.tokens[: len(pred_seq)], true_seq, pred_seq)

    return results