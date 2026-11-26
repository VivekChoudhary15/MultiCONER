"""Command-line entry point for the MultiCoNER multilingual NER pipeline."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import Config
from .pipeline import run_pipeline, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train / evaluate a multilingual NER model on MultiCoNER 2."
    )
    parser.add_argument(
        "--language", default="EN-English",
        help="Language folder to use (e.g. EN-English) or 'all'/'MULTI-Multilingual'.",
    )
    parser.add_argument(
        "--multilingual", action="store_true",
        help="Train on all language folders under data_root (multilingual track).",
    )
    parser.add_argument(
        "--model", default="xlm-roberta-base",
        help="HF model id (xlm-roberta-base, xlm-roberta-large, microsoft/mdeberta-v3-base, ...).",
    )
    parser.add_argument(
        "--data-root", default=None,
        help="Path to dataset/multiconer2023 (default: <repo>/dataset/multiconer2023).",
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Train batch size.",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-5, help="Learning rate.",
    )
    parser.add_argument(
        "--max-length", type=int, default=256, help="Max token length.",
    )
    parser.add_argument(
        "--experiment-name", default="multiconer_ner",
        help="Experiment name (used for runs/ and models/ subfolders).",
    )
    parser.add_argument(
        "--use-crf", action=argparse.BooleanOptionalAction, default=True,
        help="Linear-chain CRF head (A0 default: on). Use --no-use-crf to disable.",
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="bf16 mixed precision on GPU (faster, less memory; good for *-large models).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--fusion-lr-multiplier", type=float, default=1.0,
        help="Learning-rate multiplier for the newly initialized gated fusion module.",
    )
    parser.add_argument(
        "--resume-from", default=None,
        help="Checkpoint dir to resume from, e.g. models/<exp>/epoch3. "
             "--epochs is the TOTAL number of epochs (not extra epochs).",
    )
    parser.add_argument(
        "--init-from", default=None,
        help="Initialize from saved NER weights with a fresh optimizer/schedule. "
             "Architecture and label IDs must match; use a new experiment name.",
    )
    parser.add_argument(
        "--context-dropout", type=float, default=0.0,
        help="Training-only probability of removing the full retrieved prefix (0..1).",
    )
    parser.add_argument(
        "--save-optimizer-state", action=argparse.BooleanOptionalAction, default=True,
        help="Save optimizer/scheduler/RNG state in epoch checkpoints (for exact resume).",
    )
    parser.add_argument(
        "--eval-batch-size", type=int, default=32, help="Dev/test batch size.",
    )
    parser.add_argument(
        "--eval-every", type=int, default=500,
        help="Evaluate on dev every N steps (0 = only at end of each epoch).",
    )
    parser.add_argument(
        "--patience", type=int, default=3,
        help="Early-stopping patience (number of epochs without a new best dev F1).",
    )
    parser.add_argument(
        "--freeze-backbone", action="store_true",
        help="Freeze the transformer backbone (feature extraction).",
    )
    # --- Stage A1: Retrieval flags ---
    parser.add_argument(
        "--use-retrieval", action=argparse.BooleanOptionalAction, default=False,
        help="Enable Wikipedia/Wikidata retrieval (Stage A1). "
             "Retrains model with retrieved context injected into input.",
    )
    parser.add_argument(
        "--kb-index-dir", default="./kb_index",
        help="Directory to read/write the offline KB index (Stage A1).",
    )
    parser.add_argument(
        "--rebuild-kb", action="store_true",
        help="Force rebuild the KB index even if it exists (Stage A1).",
    )
    parser.add_argument(
        "--retrieval-top-k", type=int, default=5,
        help="Number of KB entries to retrieve per sentence (Stage A1).",
    )
    parser.add_argument(
        "--retrieval-threshold", type=float, default=0.0,
        help="Minimum BM25 score to keep a retrieved entry (Stage A1).",
    )
    parser.add_argument(
        "--context-max-tokens", type=int, default=64,
        help="Max tokens reserved for retrieved context (Stage A1).",
    )
    # --- Stage A2: Context filter flags ---
    parser.add_argument(
        "--retrieval-min-score", type=float, default=0.0,
        help="Minimum BM25 score to accept retrieved context (Stage A2). "
             "Sentences below this score get no context (pure A0).",
    )
    parser.add_argument(
        "--max-context-entries", type=int, default=3,
        help="Max KB entries injected per sentence (Stage A2).",
    )
    parser.add_argument(
        "--skip-low-confidence", action=argparse.BooleanOptionalAction, default=True,
        help="Skip context entirely when best BM25 score is below "
             "--retrieval-min-score (Stage A2).",
    )
    parser.add_argument(
        "--context-filter-mode", type=str, default="threshold",
        choices=["threshold", "adaptive", "none"],
        help="Context filtering mode (Stage A2).",
    )
    parser.add_argument(
        "--kb-train-folds", type=int, default=0,
        help="Leakage-free retrieval for TRAIN sentences: split train into K folds; " 
             "a sentence only retrieves KB entries of mentions seen in other folds " 
             "(0 = off, plain retrieval as in A1/A2). Dev/test always use the full KB.",
    )
    # --- Stage A3: Noise-robust training flags ---
    parser.add_argument(
        "--noise-training", action=argparse.BooleanOptionalAction, default=False,
        help="Enable Stage A3 noise-robust training (character-level corruption + "
             "KL divergence between clean and noisy predictions).",
    )
    parser.add_argument(
        "--noise-rate", type=float, default=0.3,
        help="Fraction of entity tokens to corrupt (Stage A3).",
    )
    parser.add_argument(
        "--noise-types", type=str, default="typo,swap,drop",
        help="Comma-separated noise types: typo,swap,drop (Stage A3).",
    )
    parser.add_argument(
        "--coarse-head", action=argparse.BooleanOptionalAction, default=False,
        help="Enable auxiliary coarse head (13 tags) for regularization (Stage A3).",
    )
    parser.add_argument(
        "--noise-lambda-coarse", type=float, default=0.5,
        help="Weight for coarse head loss (Stage A3).",
    )
    parser.add_argument(
        "--noise-lambda-context", type=float, default=0.3,
        help="Weight for extra sentence-token CE; retrieved context can still be present (Stage A3).",
    )
    parser.add_argument(
        "--noise-lambda-kl", type=float, default=1.0,
        help="Weight for KL divergence between clean and noisy predictions (Stage A3).",
    )
    # --- Stage A4: Gated fusion flags ---
    parser.add_argument(
        "--use-gated-fusion", action=argparse.BooleanOptionalAction, default=False,
        help="Enable Stage A4 gated fusion: learn to trust/ignore retrieved context "
             "per token (z = g*k + (1-g)*h).",
    )
    parser.add_argument(
        "--gated-fusion-hidden", type=int, default=256,
        help="Hidden size for the gated fusion MLP (Stage A4).",
    )
    # --- Stage A5: Ensemble flags ---
    parser.add_argument(
        "--ensemble-model-dirs", type=str, default=None,
        help="Comma-separated list of model directories to ensemble (Stage A5). "
             "Each dir must contain a saved MultilingualNER model.",
    )
    parser.add_argument(
        "--ensemble-method", type=str, default="average",
        choices=["average"],
        help="Ensemble aggregation method (Stage A5). Currently only 'average' "
             "(average logits across models) is supported.",
    )
    parser.add_argument(
        "--ensemble-weights", type=str, default=None,
        help="Comma-separated nonnegative member weights (default: equal).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    setup_logging()

    config = Config()
    if args.data_root:
        config.data.data_root = args.data_root
    config.data.language = args.language
    config.data.multilingual = args.multilingual
    config.model.model_name = args.model
    config.train.num_train_epochs = args.epochs
    config.train.train_batch_size = args.batch_size
    config.train.learning_rate = args.lr
    config.data.max_length = args.max_length
    config.log.experiment_name = args.experiment_name
    config.model.use_crf = args.use_crf
    config.model.freeze_backbone = args.freeze_backbone
    config.train.fp16 = args.amp
    config.train.seed = args.seed
    config.train.fusion_lr_multiplier = args.fusion_lr_multiplier
    config.train.resume_from = args.resume_from
    config.train.init_from = args.init_from
    config.data.context_dropout = args.context_dropout
    config.log.save_optimizer_state = args.save_optimizer_state
    config.train.val_batch_size = args.eval_batch_size
    config.train.eval_every = args.eval_every
    config.train.early_stopping_patience = args.patience

    # --- Stage A1: Retrieval config ---
    config.data.use_retrieval = args.use_retrieval
    config.data.kb_index_dir = args.kb_index_dir
    config.data.rebuild_kb = args.rebuild_kb
    config.data.retrieval_top_k = args.retrieval_top_k
    config.data.retrieval_threshold = args.retrieval_threshold
    config.data.context_max_tokens = args.context_max_tokens

    # --- Stage A2: Context filter config ---
    config.data.retrieval_min_score = args.retrieval_min_score
    config.data.max_context_entries = args.max_context_entries
    config.data.skip_low_confidence = args.skip_low_confidence
    config.data.context_filter_mode = args.context_filter_mode
    config.data.kb_train_folds = args.kb_train_folds

    # --- Stage A3: Noise-robust training config ---
    config.data.noise_training = args.noise_training
    config.data.noise_rate = args.noise_rate
    config.data.noise_types = args.noise_types
    config.data.coarse_head = args.coarse_head
    config.data.noise_lambda_coarse = args.noise_lambda_coarse
    config.data.noise_lambda_context = args.noise_lambda_context
    config.data.noise_lambda_kl = args.noise_lambda_kl

    # --- Stage A4: Gated fusion config ---
    config.data.use_gated_fusion = args.use_gated_fusion
    config.data.gated_fusion_hidden = args.gated_fusion_hidden

    # --- Stage A5: Ensemble config ---
    config.data.ensemble_model_dirs = (
        [p.strip() for p in args.ensemble_model_dirs.split(",") if p.strip()]
        if args.ensemble_model_dirs else []
    )
    if args.ensemble_model_dirs is not None and not config.data.ensemble_model_dirs:
        raise ValueError("--ensemble-model-dirs must contain at least one directory")
    config.data.ensemble_method = args.ensemble_method
    config.data.ensemble_weights = (
        [float(w) for w in args.ensemble_weights.split(",")]
        if args.ensemble_weights else None
    )

    run_pipeline(config)


if __name__ == "__main__":
    main()
