# MultiCoNER II NER: working notes for Claude

Fine-grained multilingual NER (12 languages, 33 types / 67 BIO tags) on MultiCoNER II.
Model: XLM-RoBERTa-base + CRF (`src/multiconer_ner/`). Stages are added as flags:
A0 baseline, A1 KB retrieval, A2 filtered + K-fold retrieval, A3 noise-robust
training, A4 gated fusion. Metric: seqeval strict IOB2 span F1 on the test split,
per language and pooled.

## Environment
- Python: `.venv/bin/python` (plain `python` is not on PATH).
- Run modules from the repo root: `.venv/bin/python -m src.multiconer_ner.main ...`
- One GPU (RTX A5000, 24 GB). Run one training job at a time.
- The KB is already built (`kb_index/entries.json`). Do not pass `--rebuild` to
  `scripts/build_kb.py`: it re-queries Wikipedia and can change the KB, which
  breaks comparability with earlier runs.

## When someone asks to train / run a stage
Always run in the background with nohup, with every terminal line logged:

1. Check that nothing else is training: `ps aux | grep multiconer_ner | grep -v grep`
   and `nvidia-smi`. `start_all_bg.sh` also refuses to start while a `logs/*.pid`
   process is alive.
2. Verify the code first. Read the new commits (`git log`, `git show`), then run a
   short smoke test on a tiny copy of the data (about 300 train / 60 dev / 60 test
   sentences each for EN and ZH, written to the scratchpad) with the exact flags,
   `--epochs 2`, and a throwaway `--experiment-name smoke_*`. Check that training,
   saving, **reloading** (`MultilingualNER.load`) and test scoring all work.
   Then delete `models/`, `outputs/` and `runs/` entries for `smoke_*`.
3. Write a runner `run_<stage>.sh` by copying the newest one (`run_a4.sh`). It
   defines the shared flag arrays (`COMMON`, `A2_ARGS`, `A3_ARGS`, ...) and calls
   `run_step <name> <command>` once per step. Each step writes
   `logs/<runner>_<timestamp>/<step>.log`, and a summary with per-language and
   pooled F1 goes to `master.log`.
4. Start it detached: `RUNNER=run_<stage>.sh ./start_all_bg.sh`. It prints:
   - progress: `tail -f logs/run_<stage>_latest/master.log`
   - stop: `kill -- -$(cat logs/run_<stage>.pid)` (kills the whole process group)
   - skip steps: `SKIP="1_x_en" RUNNER=... ./start_all_bg.sh`
5. Report the launch, then the results when the run finishes.

### Rules for training commands
- **Always pass a unique `--experiment-name`.** The default name is
  `multiconer_ner`, which is the A0 multilingual baseline; running without a name
  overwrites its checkpoints in `models/multiconer_ner/` and its results in
  `outputs/multiconer_ner/`. Naming: `a1a2a3a4_en`, `a1a2a3a4_multi`, and so on.
- Any run with `--use-retrieval` needs `--kb-train-folds 5`. Without it, training
  sentences see KB entries built from their own gold mentions (leakage; this is
  why A1 lost about 5 F1 points).
- Use `--amp --eval-batch-size 128`. The test phase runs over about 2.2M
  sentences; with bf16 and length-sorted batching it takes about 50 min.
- A3 noise: `--noise-types typo,swap,drop,insert` (about 33% of the real test
  noise is inserted characters).
- English-only first, then multilingual, whenever the code changed: the EN run
  takes about 25 min and catches bugs before the roughly 5 h multilingual run.

## Where things are
- Data: `dataset/multiconer2023/<LANG>/<xx>_{train,dev,test}.conll`. Test files
  carry `corrupt=True` headers on about 30% of sentences (EN ES FR IT PT SV DE ZH).
- Checkpoints: `models/<experiment>/best_model/` (gitignored, `*.safetensors` too).
- Results: `outputs/<experiment>/<LANG>/test_metrics.json`, and
  `outputs/<experiment>/pooled_test_metrics.json` (gitignored).
- TensorBoard: `runs/<experiment>/` (in git).
- Logs: `logs/run_<stage>_<timestamp>/`, with `logs/run_<stage>_latest` pointing at the newest.
- Re-score one language of a trained model: `scripts/rescore_language.py`.

## Known pitfalls (already fixed; keep them fixed)
- Context is prepended to the sentence, so a too-long input must drop context,
  never sentence words (`NERDataset._encode_one`). CJK context is split into
  characters. Before this fix, A1/A2 scored only about 3% of ZH test sentences.
- Every extra module (coarse head, gated fusion, ...) must be saved in
  `MultilingualNER.save` **and** loaded in `MultilingualNER.load`; otherwise test
  scoring silently runs with random weights (dev F1 fine, test F1 collapses).
- The noisy view in A3 has different padding and subword splits than the clean
  view; align clean and noisy by word (`Trainer._aligned_word_logits`).
- Early-stopping patience counts epochs without a new best dev F1. It used to
  count the 500-step dev evals, which stopped A4 v1 multilingual after 2 of 5 epochs.
- After training a gated model, check the learned gate values on dev (hook
  `model.gated_fusion.sigmoid`). A4 v1 (one mean-pooled context vector) let the
  gate collapse to ~0, which made A4 identical to A3.
- The GPU is shared with other projects on this account (e.g.
  `/DATA/DL_PM_Indic/...`). Check `nvidia-smi` before blaming the code for a slow
  run: with three jobs on the GPU, training and test take about 3x as long.

## Results so far (test F1, multilingual model, pooled)
A0 0.7042 · A1 0.6508 · A2 0.7094 · A3 0.7202. English-only: A0 0.6281 ·
A1 0.5813 · A2 0.6316 · A3 0.6409. (A1/A2 pooled include the corrected ZH scores.)
Update this line when a new stage finishes.
