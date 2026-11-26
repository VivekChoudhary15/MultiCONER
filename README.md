# MultiCoNER Multilingual NER Pipeline

A clean, modular, observable training pipeline for fine-grained multilingual Named
Entity Recognition on the **MultiCoNER 2** dataset (SemEval 2023 Task 2). Built on
HuggingFace Transformers (XLM-RoBERTa / mDeBERTa) with PyTorch.

## A5 live inference demo

Run the Streamlit presentation app from the repository root:

```bash
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. The default is the saved three-member multilingual
XLM-R-large A5 ensemble. Select a language, edit an example or enter your own
sentence, and click **Run A5 inference**. **Load A5 model** can warm the ensemble
before a presentation. CPU works; Automatic selects CUDA when available.

The app shows entity highlights, fine-grained types, token-level BIO tags, the
retained retrieval context, all three members' independent predictions, and
JSON/CoNLL downloads. Natural text mode separates punctuation and Chinese
characters; Whitespace tokens mode preserves dataset-style tokens exactly.
Inputs exceeding the checkpoint's subword limit are rejected with a message.
Displayed latency separates inference from end-to-end loading/retrieval time.

Only saved local assets are used. Keep all three `models/<ensemble>_seed{1,2,3}/best_model/`
directories, including tokenizer files, `pipeline_config.json`, label maps,
backbone and head weights, plus `kb_index/entries.json`. Compatible complete
ensembles with `a5*` or `ens` prefixes are discovered automatically. Checkpoints
and the retrieval index are cached in one serialized resource across reruns;
switching track/device releases the previous ensemble. The first load needs
several GB of RAM. GPU inference requires a working CUDA driver. Custom input
has no gold annotations, so the demo reports predictions rather than F1.

Verify alignment, saved-head loading, parity with the existing A5 predictor,
and Streamlit interactions without loading large checkpoints:

```bash
.venv/bin/python -B -m unittest discover -s tests
```

## Implemented stages

| Stage | Name | Status | Description |
|-------|------|--------|-------------|
| **A0** | Baseline | ✅ Done | BIO repair, XLM-R + CRF, language-balanced sampling, checkpoints, TensorBoard, per-language + pooled eval |
| **A1** | Retrieval | ✅ Done | Offline Wikipedia/Wikidata BM25 index; retrieved context injected into model input; flag-gated (`--use-retrieval`) |
| **A2** | Context filter | ✅ Done | Relevance thresholding; limits context entries; skips low-confidence retrieval; flag-gated (A2 flags) |
| **A3** | Noise-robust training | ✅ Done | Character-level noise augmentation; KL divergence (clean vs noisy); auxiliary coarse head; flag-gated (`--noise-training`) |
| **A4** | Gated fusion | ✅ Done | Learnable per-token gate `z = g*k_context + (1-g)*h_sentence` (inspired by DAMO-NLP U-RaNER infusion + PAI entity-aware attention); flag-gated (`--use-gated-fusion`) |
| **A5** | Ensemble | ✅ Done | Logits averaging across multiple trained models (different seeds/backbones/configs); flag-gated (`--ensemble-model-dirs`) |

All six stages (A0–A5) are now implemented.

## Repository layout

```
MultiCoNER/
├── dataset/multiconer2023/   # CoNLL files (your existing data)
├── scripts/
│   └── build_kb.py           # Build offline KB index (Stage A1)
├── src/multiconer_ner/       # pipeline package
│   ├── config.py             # all hyperparameters / paths (A0 + A1 + A2 + A3 config)
│   ├── data.py               # CoNLL parser, BIO repair, label alignment, DataLoaders, context support, NoiseAugmenter
│   ├── model.py              # MultilingualNER (XLM-R + CRF head, coarse head, gated fusion, save/load)
│   ├── trainer.py            # train/val loop, TensorBoard, checkpoints, early stopping on dev F1, A3 dual-pass training, A4 gated fusion forward
│   ├── evaluate.py           # seqeval P/R/F1 overall & per entity type
│   ├── inference.py          # prediction + CoNLL/JSON output (context-aware)
│   ├── kb.py                 # KBIndex: offline BM25 index (Stage A1)
│   ├── retriever.py          # Retriever: context formatting + A2 relevance filter + A2 k-fold
│   ├── ensemble.py           # Stage A5: ensemble prediction (logit averaging across models)
│   ├── pipeline.py           # orchestrate train -> evaluate -> predict -> save (A0 + A1 + A2 + A3) + A5 ensemble inference
│   └── main.py               # CLI entry point (A0 + A1 + A2 + A3 + A4 + A5 flags)
├── models/                   # saved models (created at runtime)
├── runs/                     # TensorBoard event files (created at runtime)
├── outputs/                  # test predictions & metrics (created at runtime)
├── kb_index/                 # offline KB index (created by build_kb.py, Stage A1)
├── requirements.txt
├── README.md
└── multiconer2023_data_analytics.ipynb   # your existing notebook (untouched)
```

## Quick start (Linux GPU)

### 1. Activate the virtual environment

```bash
cd /path/to/MultiCoNER
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train A0 baseline (no retrieval) — current default behavior

```bash
# Single language
python -m src.multiconer_ner.main --language EN-English --epochs 5 --batch-size 16

# Multilingual (all 12 languages pooled, language-balanced sampling)
python -m src.multiconer_ner.main --multilingual --epochs 5 --batch-size 16
```

### 4. Stage A1: Retrieval-augmented NER

**Step 1 — Build the offline KB index (run once):**

```bash
# Build for specific languages
python scripts/build_kb.py --languages en bn hi de es fr it pt sv uk fa zh \
    --data-root dataset/multiconer2023 \
    --output ./kb_index

# Force rebuild if Wikipedia data changes
python scripts/build_kb.py --languages all --data-root dataset/multiconer2023 \
    --output ./kb_index --rebuild
```

**Step 2 — Train with retrieval (retrains model with context injected):**

```bash
# Single language with retrieval
python -m src.multiconer_ner.main \
    --language EN-English \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-top-k 5 \
    --epochs 5 \
    --batch-size 16

# Multilingual with retrieval
python -m src.multiconer_ner.main \
    --multilingual \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-top-k 3 \
    --epochs 5 \
    --batch-size 16
```

**Step 3 — Evaluate / infer with retrieval (uses saved KB index):**

```bash
# Inference automatically uses retrieval if --use-retrieval is set
# (the saved best_model already contains the retrieval-trained weights)
python -m src.multiconer_ner.main \
    --language EN-English \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --epochs 1  # evaluation only, uses checkpoint
```

### 5. Stage A2: Context filter (relevance gating)

A2 adds relevance filtering so that retrieved context is only injected when it
is actually useful. This directly addresses the problem where irrelevant BM25
matches poison the model input.

```bash
# Train with retrieval + context filter (skip low-confidence matches)
python -m src.multiconer_ner.main \
    --language EN-English \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-min-score 1.0 \
    --max-context-entries 3 \
    --skip-low-confidence \
    --epochs 5 \
    --batch-size 16

# Multilingual with retrieval + filter
python -m src.multiconer_ner.main \
    --multilingual \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-min-score 1.0 \
    --max-context-entries 3 \
    --skip-low-confidence \
    --epochs 5 \
    --batch-size 16
```

### 6. Stage A3: Noise-robust training

A3 adds noise augmentation and multi-component loss to make the model robust
to keyboard-layout noise (~30% of test instances are corrupted). Trains on both
clean and noisy versions of each sentence with KL divergence between their
predictions.

```bash
# Train with noise-robust training (clean + noisy dual pass)
python -m src.multiconer_ner.main \
    --language EN-English \
    --noise-training \
    --noise-rate 0.3 \
    --noise-types typo,swap,drop \
    --coarse-head \
    --epochs 5 \
    --batch-size 16

# Multilingual with noise-robust training
python -m src.multiconer_ner.main \
    --multilingual \
    --noise-training \
    --noise-rate 0.3 \
    --coarse-head \
    --epochs 5 \
    --batch-size 16

# Combine A1+A2+A3: retrieval + context filter + noise training
python -m src.multiconer_ner.main \
    --language EN-English \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-min-score 1.0 \
    --max-context-entries 3 \
    --skip-low-confidence \
    --noise-training \
    --noise-rate 0.3 \
    --coarse-head \
    --epochs 5 \
    --batch-size 16
```

### 7. Stage A4: Gated fusion

A4 adds a learnable per-token gate that decides how much to trust retrieved context vs. sentence-only representations (inspired by DAMO-NLP U-RaNER infusion + PAI entity-aware attention):

```bash
# Train with gated fusion
python -m src.multiconer_ner.main \
    --language EN-English \
    --use-retrieval \
    --kb-index-dir ./kb_index \
    --retrieval-min-score 1.0 \
    --max-context-entries 3 \
    --skip-low-confidence \
    --use-gated-fusion \
    --gated-fusion-hidden 256 \
    --epochs 5 \
    --batch-size 16

# Full pipeline: A1 + A2 + A3 + A4
python -m src.multiconer_ner.main --language EN-English \
    --use-retrieval --kb-index-dir ./kb_index --retrieval-min-score 1.0 \
    --max-context-entries 3 --skip-low-confidence \
    --noise-training --noise-rate 0.3 --coarse-head \
    --use-gated-fusion \
    --epochs 5 --batch-size 16 --amp
```

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--language` | `EN-English` | Language folder, or `all` for every folder. |
| `--multilingual` | off | Train on all language folders (pooled, language-balanced sampling). |
| `--model` | `xlm-roberta-base` | HF model id. |
| `--data-root` | `dataset/multiconer2023` | Path to the CoNLL dataset root. |
| `--epochs` | `5` | Training epochs. |
| `--batch-size` | `16` | Train batch size. |
| `--lr` | `3e-5` | Learning rate. |
| `--max-length` | `256` | Max sequence length (tokens). |
| `--experiment-name` | `multiconer_ner` | Subfolder under `runs/` and `models/`. |
| `--use-crf` | on | Linear-chain CRF head (default True). Use `--no-use-crf` to disable. |
| `--freeze-backbone` | off | Freeze the transformer backbone. |
| `--amp` | off | bf16 mixed precision on GPU. |
| `--use-retrieval` | off | **Stage A1:** Enable Wikipedia/Wikidata retrieval. |
| `--kb-index-dir` | `./kb_index` | **Stage A1:** KB index directory. |
| `--rebuild-kb` | off | **Stage A1:** Force rebuild KB index. |
| `--retrieval-top-k` | 5 | **Stage A1:** KB entries per sentence. |
| `--retrieval-threshold` | 0.0 | **Stage A1:** Min BM25 score to keep entry. |
| `--context-max-tokens` | 64 | **Stage A1:** Max tokens reserved for context. |
| `--retrieval-min-score` | 0.0 | **Stage A2:** Min BM25 score to accept context. |
| `--max-context-entries` | 3 | **Stage A2:** Max KB entries injected per sentence. |
| `--skip-low-confidence` | on | **Stage A2:** Skip context when best BM25 < `--retrieval-min-score`. |
| `--context-filter-mode` | threshold | **Stage A2:** `threshold` / `adaptive` / `none`. |
| `--kb-train-folds` | 0 | **Stage A2:** K-fold leakage-free retrieval for train (0 = off). |
| `--noise-training` | off | **Stage A3:** Enable noise-robust training. |
| `--noise-rate` | 0.3 | **Stage A3:** Fraction of entity tokens to corrupt. |
| `--noise-types` | typo,swap,drop | **Stage A3:** Comma-separated: typo,swap,drop. |
| `--coarse-head` | off | **Stage A3:** Auxiliary coarse head (13 tags). |
| `--noise-lambda-coarse` | 0.5 | **Stage A3:** Weight for coarse head loss. |
| `--noise-lambda-context` | 0.3 | **Stage A3:** Weight for extra sentence-token CE; retrieved context remains in the input. |
| `--noise-lambda-kl` | 1.0 | **Stage A3:** Weight for KL divergence (clean vs noisy). |
| `--use-gated-fusion` | off | **Stage A4:** Enable gated fusion to trust/ignore context per token. |
| `--gated-fusion-hidden` | 256 | **Stage A4:** Hidden size for gated fusion MLP. |
| `--fusion-lr-multiplier` | 1.0 | **Stage A4:** LR multiplier for fusion parameters only. |
| `--ensemble-model-dirs` | None | **Stage A5:** Comma-separated list of model directories to ensemble (e.g. `models/exp1/best_model,models/exp2/best_model`). |
| `--ensemble-method` | average | **Stage A5:** Ensemble aggregation method — currently `average` (average logits across models). |

## Design: flag-driven, retraining required

**Important:** Stages A1–A4 are **training-time changes**, not inference-only. The model
must be retrained with the relevant flags because they change the model input or training objective.
Without the flags, the pipeline runs exactly as A0 (no retrieval, no context, no noise, no gating).

Stage A5 (ensemble) is **inference-only** — no retraining needed. Train multiple models with
different seeds/configs, then ensemble them at inference time.

```bash
# A0 baseline (no retrieval, no noise, no gating) — identical to before A1 was added
python -m src.multiconer_ner.main --language EN-English --epochs 5

# A1 retrieval (retrains with context)
python -m src.multiconer_ner.main --language EN-English --use-retrieval --epochs 5

# A3 noise training (retrains with noisy copies + KL loss)
python -m src.multiconer_ner.main --language EN-English --noise-training --epochs 5

# A4 gated fusion (retrains with context gating)
python -m src.multiconer_ner.main --language EN-English --use-gated-fusion --epochs 5

# Full pipeline: A1 + A2 + A3 + A4
python -m src.multiconer_ner.main --language EN-English \
    --use-retrieval --kb-index-dir ./kb_index --retrieval-min-score 1.0 \
    --max-context-entries 3 --skip-low-confidence \
    --noise-training --noise-rate 0.3 --coarse-head \
    --use-gated-fusion \
    --epochs 5 --batch-size 16 --amp
```

### 8. Stage A5: Ensemble inference

Run the complete English sequence in the background:

```bash
RUNNER=run_a5.sh ./start_all_bg.sh
# Follow orchestration and each member's detailed output:
tail -f logs/run_a5_latest/master.log
tail -f logs/run_a5_latest/1_seed1.log
# Stop the runner and its current Python process:
kill -- -$(cat logs/run_a5.pid)
```

`run_a5.sh` trains three members sequentially, then evaluates the ensemble on dev
and test. Each member trains for five epochs with batch size 16 and bf16 AMP.
It uses five-fold training retrieval, score threshold 1.0, at most three context
entries, and typo/swap/drop/insert corruption. Checkpoints are selected by dev F1.

| Experiment | Seed | Backbone LR | Noise rate | Fusion LR multiplier |
|---|---:|---:|---:|---:|
| ens_seed1 | 42 | 3e-5 | 0.3 | 1 |
| ens_seed2 | 123 | 3e-5 | 0.3 | 5 |
| ens_seed3 | 2026 | 2e-5 | 0.2 | 5 |

The first member matches the A4 training settings; the others test whether faster
fusion learning and milder corruption help. Dev logs and TensorBoard report the
mean gate value and fraction below 0.01 on sentence words with context. Gains
are experimental: A4 previously scored 0.6435 English test F1 versus A3's 0.6409,
and 0.7201 pooled multilingual F1 versus A3's 0.7202. Closing the fusion gate does
not remove context already attended to inside the transformer backbone.

The launcher uses `setsid` and `nohup`, redirects stdin, and writes a master log,
per-step logs, and a PID file. It survives terminal/SSH disconnection while the
host remains running. Offline Hugging Face mode uses the cached backbone and
tokenizer. A failed step stops the sequence. Existing experiment directories are
protected; set `EXPERIMENT_PREFIX=ens_v2` for another complete run. `EPOCHS` and
`GPU` can also be set through the environment. Completed runs are not automatically
resumed after a host reboot or process termination.

To run only ensemble inference after training:

```bash
.venv/bin/python -m src.multiconer_ner.main --language EN-English \
    --ensemble-model-dirs models/ens_seed1/best_model,models/ens_seed2/best_model,models/ens_seed3/best_model \
    --eval-batch-size 32 --amp --experiment-name ens_a5
```

This path never trains or overwrites model checkpoints. It restores saved
retrieval and tokenization settings, averages emissions **and** CRF start,
transition and end scores, and writes `outputs/ens_a5_ensemble/`. Equal weights
are the default; `--ensemble-weights 1,1,1` specifies explicit weights. Members
must share label IDs, tokenizer behavior, input/retrieval settings, and CRF mode.
Incompatible members fail with an error rather than averaging misaligned tokens.
`--epochs` and the training `--batch-size` have no effect on inference; use
`--eval-batch-size` to control its batch size.

Offline regression checks:

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -v
bash -n run_a5.sh start_all_bg.sh
```

### Completed results and the next experiment (18 November 2026)

The English A5 run completed at 23:11 IST with exit status 0. All three
members and the ensemble used only EN-English. Its file named
`pooled_test_metrics.json` therefore contains English only. A5 does not require
English-only training; `run_a5.sh` simply did not include a multilingual step.

Reproduce the comparison from saved metric files:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/results_table.py
```

| Stage | EN-only training: EN F1 | Pooled training: EN F1 | Pooled training: 12-language F1 |
|---|---:|---:|---:|
| A0 baseline | 62.81 | 67.16 | 70.42 |
| A1 retrieval | 58.13 | 61.23 | 65.08 |
| A2 filtered + K-fold | 63.16 | 67.66 | 70.94 |
| A3 noise training | 64.09 | 68.77 | 72.02 |
| A4 gated fusion | 64.35 | 68.72 | 72.01 |
| A5 ensemble | 65.33 | pending | pending |

These are strict span micro F1 percentages. A1/A2 use the corrected pooled
files (`pooled_test_metrics_rescored.json`), not the older Chinese evaluation.
The separate English XLM-R-large baseline scored 68.14; it is not part of the
base-backbone ablation table.

The A5 members scored 64.42 / 62.73 / 62.90 on English test. Their best dev
scores were 64.87 / 64.06 / 63.75, versus ensemble dev 65.34 and test 65.33.
The increased fusion LR opened the gates, but did not improve dev F1. A closed
post-backbone gate cannot undo retrieved context already seen by self-attention.
The existing `noise_lambda_context` term is token CE on context-conditioned
logits, not a forward pass without context.

`run_a6.sh` tests weights-only transfer from the existing pooled A3 checkpoint,
with a fresh optimizer, LR 1e-5, two epochs, milder corruption (0.2), KL weight
0.5, and actual input context dropout (0.3). The whole retrieved prefix is
removed before encoding for 30% of training examples; both clean/noisy views
share that decision. Dev/test retain ordinary retrieval. The starting weights
are evaluated and saved at step 0, so adaptation must improve dev F1 to replace
them. The historical A3 checkpoint did not save its auxiliary coarse head;
transfer therefore keeps its saved backbone, fine classifier and CRF, and uses
no coarse head or fusion module. Starting-checkpoint retention protects only
the selected dev score, not an unseen test score.

```bash
RUNNER=run_a6.sh ./start_all_bg.sh
tail -f logs/run_a6_latest/master.log
```

Steps run sequentially: English adaptation (`a6_transfer_en`), explicit
12-language pooled adaptation (`a6_transfer_multi`), then pooled A5 inference
from the existing multilingual A2/A3/A4 checkpoints (`ens_a5_multi_ensemble`).
This pooled ensemble uses fixed equal weights and different members from the
English ensemble, so report its composition alongside its score. It needs no
new seed training. New experiment directories protect all earlier results.
The experiment is a hypothesis; improvement is not guaranteed.
Multilingual initialization followed by language-specific NER fine-tuning is
also supported by [Mueller et al., ACL 2020](https://arxiv.org/abs/2005.00847).
Input context dropout is an additional experiment here, not a claim from that paper.

Validation: offline regression tests cover context removal in both views,
unchanged dev encoding, exact transfer of saved weights, incompatible labels,
retention of the starting checkpoint, and the explicit pooled runner step.
`scripts/smoke_adaptation.py` checks two epochs on tiny EN/ZH splits, saving,
reloading, final scoring, and identical-member ensemble parity on the GPU.

## How A1/A2 work (data layer only)

No changes to `model.py` or `trainer.py` were needed for A1/A2. Retrieval and context filtering are handled
entirely at the data level:

1. **KB index** (`kb.py` + `scripts/build_kb.py`): BM25 index over Wikipedia/Wikidata
   entity entries (title + description). Built once, saved to disk, reused across runs.
2. **Context injection** (`data.py`): Retrieved context tokens are prepended to the
   sentence tokens. Context tokens get `-100` labels (ignored by loss); only sentence
   words are scored. Context is truncated to `context_max_tokens` to preserve the
   sentence within `max_length`.
3. **K-fold KB for training** (`retriever.py`): With `--kb-train-folds K`, train sentences
   only retrieve KB entries for mentions seen in *other* folds — prevents the model from
   looking up its own gold entities during training (leakage-free).
4. **CRF decoding** (`model.py`): The CRF decodes only word positions where labels
   are not `-100`, so context subwords are automatically excluded from the output tag
   sequence. No architecture changes needed.
5. **Inference** (`inference.py`): Same retrieval logic is applied at prediction time
   so the model sees context at test time exactly as it did during training.

**Stage A2 — Context filter (relevance gating):**

| A2 component | How it works |
|--------------|--------------|
| **Relevance threshold** (`--retrieval-min-score`) | Only inject context when the best BM25 score meets the threshold. Sentences below it get pure A0 (no context). |
| **Max context entries** (`--max-context-entries`) | Cap context at N entries (default 3) so irrelevant matches don't dominate the input. |
| **Skip low-confidence** (`--skip-low-confidence`) | When enabled and no entry clears the threshold, the sentence is left unchanged — effectively falling back to A0 for that instance. |
| **Per-language behavior** | Different languages have different Wikipedia coverage; tune `--retrieval-min-score` per language on dev F1. |

This directly addresses the finding that **unfiltered retrieval hurts performance** (irrelevant context confuses the model). PAI observed retrieval benefits only on clean subsets; A2 makes retrieval safe on noisy data by skipping low-confidence matches.

**Stage A3 — Noise-robust training (data + model + trainer):**

| A3 component | How it works |
|--------------|--------------|
| **Noise augmentation** (`--noise-training`) | Character-level typo/swap/drop noise applied to entity tokens during training. Matches the ~30% keyboard-layout noise in MultiCoNER 2 test sets. |
| **Dual forward pass** | Each training batch is passed through the model twice: once clean, once noisy. Loss is computed on both. |
| **KL divergence** (`--noise-lambda-kl`) | KL divergence between clean and noisy prediction distributions forces the model to produce similar outputs regardless of noise. |
| **Coarse head** (`--coarse-head`) | Auxiliary 13-way classification head (PER, LOC, ORG, PROD, EVT, MISC) provides regularization for fine-grained decisions. |
| **Auxiliary sentence-token CE** (`--noise-lambda-context`) | Adds token-level CE alongside CRF loss on the same context-conditioned logits. Use `--context-dropout` for actual training inputs without retrieved context. |

**Stage A4 — Gated fusion (model):**

| A4 component | How it works |
|--------------|--------------|
| **Gated fusion** (`--use-gated-fusion`) | Learns per-token gate `g = sigmoid(MLP([sentence_hidden; context_attended]))` to mix sentence representation `h` with retrieved context `k`: `z = g*k + (1-g)*h`. Inspired by DAMO-NLP U-RaNER infusion (post-infusion performed best) and PAI's entity-aware attention. |
| **Context pooling** | Each sentence token attends over the context to obtain its own vector; the gate is computed per sentence token using `[h_t; k_t]` as input. |
| **Context masking** | Context token positions are zeroed out after fusion — only sentence positions contribute to NER loss. |
| **Init bias** | Gate bias initialized to -3.0 so it starts mostly closed (`g ≈ 0.05`), opening only when context helps. |

This directly addresses the finding that **retrieval helps some languages but hurts others** (Bangla/Hindi improve; Chinese/English/Italian decline with naive retrieval). A4 lets the model learn per-token whether to trust context, rather than using a hard threshold.

**Stage A5 — Ensemble inference:**

| A5 component | How it works |
|--------------|--------------|
| **Logit averaging** (`--ensemble-model-dirs`) | Loads multiple trained model directories and averages their token-level logits before decoding. Each model is evaluated independently on the same test sentences, and their logits are averaged (weighted arithmetic mean) together with CRF transition scores before decoding. |
| **Model diversity** | Works best when ensemble members differ — different random seeds, different backbones (xlm-roberta-base vs xlm-roberta-large), or different compatible training configurations (gated fusion, noise settings, or learning rates). All members must share CRF mode and preprocessing. |
| **No retraining needed** | Unlike A1–A4, A5 is purely an inference-time ensemble. You train N separate models (each with its own experiment name) and then combine them at prediction time. No retraining is required. |
| **Per-language evaluation** | The ensemble is evaluated per language (same as single-model evaluation), then pooled for a final micro-averaged score across all languages. |

## Outputs

After a run you will find:

- `models/<experiment_name>/best_model/`
  - `pipeline_config.json` — full config used (includes all A1/A2/A3 flags)
  - `training_summary.json` — best dev F1, per-language + pooled test metrics
  - `label2id.json`, `id2label.json` — label mappings
  - `model_config.json` — backbone + num_labels + use_crf + coarse_head + use_gated_fusion
  - tokenizer files + model weights + `crf.bin` + `coarse_head.bin` (if enabled) + `gated_fusion.bin` (if A4 used)
- `runs/<experiment_name>/` — TensorBoard logs (`tensorboard --logdir runs`)
- `outputs/<experiment_name>/<language>/`
  - `test_predictions.conlt` — token<TAB>pred_tag CoNLL predictions
  - `test_predictions.json` — predictions + true tags
  - `test_metrics.json` — per-language precision/recall/F1 by entity type
- `outputs/<experiment_name>/pooled_test_metrics.json` — pooled micro metrics
- `kb_index/entries.json` — offline KB index entries (Stage A1)
- `outputs/<experiment_name>_ensemble/<language>/`
  - `test_predictions.conlt` — token<TAB>pred_tag CoNLL predictions (ensemble)
  - `test_predictions.json` — predictions + true tags (ensemble)
  - `test_metrics.json` — per-language precision/recall/F1 by entity type (ensemble)
- `outputs/<experiment_name>_ensemble/pooled_test_metrics.json` — pooled micro metrics (ensemble)

## Reload a saved model for inference

```python
from src.multiconer_ner.model import MultilingualNER

model = MultilingualNER.load("models/multiconer_ner/best_model")
model.eval()
tags = model.predict_tags(input_ids, attention_mask, word_mask)  # Viterbi-decoded via CRF
```

## Notes

- Your existing notebook `multiconer2023_data_analytics.ipynb` was **not modified**.
- The pipeline builds the BIO label set automatically from the tags in your
  training split (67 labels for the standard MultiCoNER 2 taxonomy).
- All sentences are **BIO-repaired** before training, so invalid `I-` tags
  (e.g. `O I-PER`, `B-LOC I-ORG`) are promoted to `B-` and the sequence stays valid.
- MultiCoNER 2 adds keyboard-layout noise to ~30% of test instances (EN, DE, IT,
  FR, ES, ZH, PT, SV). Stage A3 noise-robust training directly addresses this by
  training on synthetically corrupted data with KL divergence regularization.
- `pytorch-crf` is required for the CRF head; `rank_bm25` is required for Stage A1
  retrieval. Both are listed in `requirements.txt`.
- Stage A4 gated fusion adds `gated_fusion.bin` to saved model checkpoints when
  `--use-gated-fusion` is enabled; the gate is saved/restored automatically.

## Requirements

```
torch>=2.0.0
transformers>=4.40.0
seqeval>=1.2.0
tensorboard>=2.0.0
tqdm>=4.60.0
pyyaml>=6.0
sentencepiece>=0.2.0
pytorch-crf>=0.7.2
rank_bm25>=0.2.2
requests>=2.28.0
numpy
```
