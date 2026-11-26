"""GPU integration check of transfer, context dropout, reload and ensemble."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer
from src.multiconer_ner.config import Config
from src.multiconer_ner.data import load_split_sentences
from src.multiconer_ner.ensemble import predict_split_ensemble
from src.multiconer_ner.inference import predict_split
from src.multiconer_ner.model import MultilingualNER
from src.multiconer_ner.pipeline import run_pipeline


def main():
    assert torch.cuda.is_available(), 'GPU smoke test requires CUDA'
    with tempfile.TemporaryDirectory(prefix='multiconer_transfer_') as scratch:
        root = Path(scratch)
        for lang in ('EN-English', 'ZH-Chinese'):
            folder = root / 'data' / lang
            folder.mkdir(parents=True)
            for split, count in (('train', 300), ('dev', 60), ('test', 60)):
                sentences = load_split_sentences(ROOT / 'dataset/multiconer2023', lang, split)[:count]
                with (folder / f'smoke_{split}.conll').open('w') as output:
                    for sent in sentences:
                        output.write('\n'.join(f'{t} _ _ {tag}' for t, tag in zip(sent.tokens, sent.tags)) + '\n\n')
        cfg = Config()
        cfg.data.data_root = str(root / 'data')
        cfg.data.multilingual = True
        cfg.data.use_retrieval = True
        cfg.data.kb_train_folds = 5
        cfg.data.retrieval_min_score = 1
        cfg.data.context_dropout = 0.3
        cfg.data.noise_training = True
        cfg.data.noise_rate = 0.2
        cfg.data.noise_types = 'typo,swap,drop,insert'
        cfg.data.noise_lambda_context = 0
        cfg.data.noise_lambda_kl = 0.5
        cfg.train.init_from = str(ROOT / 'models/a1a2a3_multi/best_model')
        cfg.train.learning_rate = 1e-5
        cfg.train.num_train_epochs = 2
        cfg.train.fp16 = True
        cfg.train.val_batch_size = 128
        cfg.log.experiment_name = 'smoke_transfer'
        cfg.log.output_dir = str(root / 'models')
        cfg.log.predictions_dir = str(root / 'outputs')
        cfg.log.tb_dir = str(root / 'runs')
        cfg.log.save_optimizer_state = False
        run_pipeline(cfg)
        saved = Path(cfg.log.output_dir) / cfg.log.experiment_name / 'best_model'
        model = MultilingualNER.load(saved).to('cuda')
        tokenizer = AutoTokenizer.from_pretrained(saved, local_files_only=True)
        sentences = load_split_sentences(cfg.data.data_root, 'EN-English', 'test')
        single = predict_split(model, sentences, tokenizer, model.label2id, 'cuda', amp=True)
        ensemble = predict_split_ensemble([model, model], sentences, tokenizer, model.label2id, 'cuda', amp=True)
        assert single == ensemble, 'Identical-member ensemble changed predictions'
        assert all(len(tokens) == len(true) == len(pred) for tokens, true, pred in single)
        history = json.loads((saved.parent / 'training_history.json').read_text())
        assert len(history) == 2
        print('SMOKE PASSED: two epochs; EN/ZH pooled transfer; input context dropout; '
              'noise/KL; initial dev selection; save/reload; identical ensemble parity.')


if __name__ == '__main__':
    main()
