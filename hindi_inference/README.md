# Hindi inference demo

The actual three-member multilingual A5 XLM-R-large ensemble was run on CPU, using its saved tokenizer, label mappings, classifier, CRF, gated-fusion weights and frozen Hindi BM25 retrieval index. No training or checkpoint edits were performed.

Run from `/DATA/MultiCONER`:

```bash
.venv/bin/python -B hindi_inference/infer.py --device cpu --trace
```

Seed 42 selects one sentence uniformly from five authored candidates **before** inference. The selected input is:

> नरेंद्र मोदी ने नई दिल्ली में भाषण दिया ।

The model extracted:

| Entity | Predicted fine type | BIO tags |
| --- | --- | --- |
| नरेंद्र मोदी | Politician | B-Politician, I-Politician |
| नई दिल्ली | HumanSettlement | B-HumanSettlement, I-HumanSettlement |

All remaining tokens receive `O`. `B` begins an entity, `I` continues it, and `O` means outside an entity. `HumanSettlement` is the fine-grained location type. No BIO repair was needed for this run. This is a custom inference example without gold annotations; no accuracy or F1 is calculated.

- `infer.py`: executable inference code; uses the repository's existing ensemble prediction implementation.
- `results/prediction.json`: exact tokens, raw and final BIO tags, extracted spans, selected sentence, checkpoint paths, context, retrieval hits and runtime metadata.
- `results/prediction.conll`: token-level BIO output.
- `results/pipeline_trace.json`: actual KB descriptions, score-filter decisions, retained prefix, word/subword alignment, encoder dimensions, fusion gates, member emissions and member BIO predictions.
- `trace_run.log`: latest actual CPU run with intermediate capture enabled. Runtime depends on disk caching and CPU availability.
- `../presentation/redesign_20261126/build_redesign.py`: builds the current 26-slide deck in the theme of `Mid PPT.pptx`. Slides 20–22 show the complete Hindi walkthrough.
- `update_presentation.py`: legacy builder for the previous warm-neutral revision; running it restores that earlier design. Use `build_redesign.py` for the current presentation.
- `original/NLP Final PPT.pptx`: unmodified presentation backup.
- `presentation_audit.json`: audit for the previous revision. The current design audit is `../presentation/redesign_20261126/layout_audit.json`.

To try another sentence, separate punctuation with spaces:

```bash
.venv/bin/python -B hindi_inference/infer.py --sentence 'विराट कोहली ने मुंबई में क्रिकेट खेला ।' --output-dir hindi_inference/another_example
```

The current presentation keeps the Arial fonts and rounded boxes from `Mid PPT.pptx`, with warm neutral fills, charcoal text and restrained brown, sage and amber accents. Section labels are large headings; explanatory sentences are subtitles. Longer explanations are in speaker notes. Slide 12 supplies the final stage results, and the user specifies final A5 pooled F1 as 84.01. Existing slide 15 English subset values 86.14 and 75.53 are retained, with the arithmetic corrected to a 10.61-point gap. No repository benchmark metric reports are used for these presentation scores.

The trace shows five Hindi BM25 hits. All exceed the 1.0 threshold; the first three pass the entry cap. The 64-word prefix includes the school entry and a partial New Delhi description, so the third selected entry contributes no text. Encoding produces 100 subwords: 89 context pieces, nine sentence pieces and two special tokens. Each member produces `[1,100,1024]` encoder states and `[1,100,67]` emissions. The first-subword gate means are near zero. All three members agree on the nine final BIO tags. A3 noise augmentation is training-only and is disabled for this example.

The pipeline diagram shows A5 averaging token emissions and CRF parameters before one Viterbi decode. CRF means Conditional Random Field. Slides 18–19 now present a reproducible repository audit: Chinese sentence loss from whitespace-based prefix handling, repaired alignment, KB title coverage and fusion-gate collapse. The audit code and source-file checksums are in `../presentation/redesign_20261126/analyze_repo.py` and `repo_analysis.json`. No measured A5 improvement above the supplied 84.01 has been established for that reporting set, so its score is unchanged.

The dataset section now includes a native editable language-distribution chart on slide 5 and full real dataset examples on slide 6. The old abbreviated examples slide was consolidated here. Latest wording uses shorter, more natural headings and lighter callouts.
