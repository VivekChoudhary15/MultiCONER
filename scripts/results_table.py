"""Print comparable A0-A5 span F1, preferring corrected pooled metrics."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ('A0 baseline', 'a0_en_baseline', 'multiconer_ner'),
    ('A1 retrieval', 'a1_en_retrieval', 'a1_multi_retrieval'),
    ('A2 filtered + K-fold', 'a2_en_kfold', 'a2_multi_kfold'),
    ('A3 noise training', 'a1a2a3_en', 'a1a2a3_multi'),
    ('A4 gated fusion', 'a1a2a3a4_en', 'a1a2a3a4_multi'),
    ('A5 ensemble', 'ens_a5_ensemble', 'ens_a5_multi_ensemble'),
]


def score(experiment, language=None):
    folder = ROOT / 'outputs' / experiment
    if language:
        path = folder / language / 'test_metrics.json'
    else:
        corrected = folder / 'pooled_test_metrics_rescored.json'
        path = corrected if corrected.exists() else folder / 'pooled_test_metrics.json'
    if not path.exists():
        return '—'
    return f"{100 * json.loads(path.read_text())['overall_f1']:.2f}"


def main():
    print('| Stage | EN-only training: EN F1 | Pooled training: EN F1 | Pooled training: 12-language F1 |')
    print('|---|---:|---:|---:|')
    for stage, english, multi in STAGES:
        print(f'| {stage} | {score(english)} | {score(multi, "EN-English")} | {score(multi)} |')
    print('\nScores are strict span micro F1 (%), not token accuracy. Missing scores mean not completed.')
    print('A1/A2 pooled scores use the corrected Chinese evaluation. A5 multilingual is a separate')
    print('ensemble of the existing pooled A2/A3/A4 checkpoints, not a rerun of the English seeds.')


if __name__ == '__main__':
    main()
