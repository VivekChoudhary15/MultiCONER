"""Offline regression tests for checkpoint fidelity and inference-only A5."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import AutoModel, PreTrainedTokenizerFast, XLMRobertaConfig

from src.multiconer_ner.config import Config
from src.multiconer_ner.data import Sentence, NERDataset, NoiseAugmenter, make_dataloaders
from src.multiconer_ner.ensemble import ensemble_crf, normalized_weights, predict_split_ensemble
from src.multiconer_ner.inference import predict_split
from src.multiconer_ner.model import MultilingualNER, _CRF, _GatedFusion
from src.multiconer_ner.pipeline import run_pipeline, initialize_model
from src.multiconer_ner.trainer import Trainer


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        vocab = {s: i for i, s in enumerate(['<s>', '<pad>', '</s>', '<unk>', 'Ada', 'works', 'here', '[KB]'])}
        backend = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(
            single='<s> $A </s>', special_tokens=[('<s>', 0), ('</s>', 2)])
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token='<unk>', pad_token='<pad>',
            bos_token='<s>', eos_token='</s>')
        backbone = self.root / 'backbone'
        AutoModel.from_config(XLMRobertaConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
            max_position_embeddings=64, pad_token_id=1,
        )).save_pretrained(backbone)
        self.labels = {'O': 0, 'B-Artist': 1, 'I-Artist': 2}
        self.id2label = {v: k for k, v in self.labels.items()}
        self.model = MultilingualNER(str(backbone), 3, self.id2label, self.labels,
                                    use_crf=True, coarse_head=True,
                                    use_gated_fusion=True, gated_fusion_hidden=8)
        self.sentences = [
            Sentence(['Ada', 'works', 'here'], ['B-Artist', 'O', 'O'], 'EN-English', 'test', context='Ada'),
            Sentence(['Ada'], ['B-Artist'], 'EN-English', 'test'),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def checkpoint(self, name):
        path = self.root / name
        self.model.save(path, self.tokenizer)
        cfg = Config()
        cfg.data.max_length = 32
        cfg.save_json(path / 'pipeline_config.json')
        return path

    def test_checkpoint_roundtrip_all_heads_and_logits(self):
        path = self.checkpoint('saved')
        restored = MultilingualNER.load(path)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)
        with torch.no_grad():
            self.model.coarse_head.weight.add_(1)
        self.model.load_weights(path)
        torch.testing.assert_close(self.model.coarse_head.weight, restored.coarse_head.weight)
        before = predict_split(self.model, self.sentences, self.tokenizer, self.labels, 'cpu', max_length=32)
        after = predict_split(restored, self.sentences, self.tokenizer, self.labels, 'cpu', max_length=32)
        self.assertEqual(before, after)

    def test_missing_classifier_fails_instead_of_random_predictions(self):
        path = self.checkpoint('broken')
        (path / 'classifier.bin').unlink()
        with self.assertRaises(FileNotFoundError):
            MultilingualNER.load(path)

    def test_identical_ensemble_matches_single_and_restores_order(self):
        single = predict_split(self.model, self.sentences, self.tokenizer, self.labels, 'cpu', max_length=32)
        ensemble = predict_split_ensemble([self.model, self.model], self.sentences,
                                         self.tokenizer, self.labels, 'cpu', max_length=32, batch_size=1)
        self.assertEqual(single, ensemble)
        self.assertEqual(ensemble[0][0], ['Ada', 'works', 'here'])

    def test_crf_averages_all_scores_without_mutating_members(self):
        other = MultilingualNER.load(self.checkpoint('member2'))
        original = {k: v.clone() for k, v in self.model.crf.state_dict().items()}
        with torch.no_grad():
            for p in other.crf.parameters():
                p.add_(2)
        averaged = ensemble_crf([self.model, other], self.labels, [0.25, 0.75])
        reversed_crf = ensemble_crf([other, self.model], self.labels, [0.75, 0.25])
        for key, value in averaged.state_dict().items():
            torch.testing.assert_close(value, original[key] + 1.5)
            torch.testing.assert_close(value, reversed_crf.state_dict()[key])
            torch.testing.assert_close(self.model.crf.state_dict()[key], original[key])

    def test_invalid_weights_and_label_mappings_rejected(self):
        for weights in ([0, 0], [-1, 1], [1], [float('nan'), 1], [float('inf'), 1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                normalized_weights(weights, 2)
        with self.assertRaises(ValueError):
            ensemble_crf([self.model], {'O': 1}, [1])
        with self.assertRaises(ValueError):
            predict_split_ensemble([], [], self.tokenizer, self.labels, 'cpu')
        torch.testing.assert_close(normalized_weights([1e308, 1e308], 2), torch.tensor([0.5, 0.5]))

    def test_fusion_lr_multiplier_does_not_change_backbone_lr(self):
        cfg = Config()
        cfg.train.fusion_lr_multiplier = 5
        cfg.log.tb_dir = str(self.root / 'tb')
        cfg.log.output_dir = str(self.root / 'models')
        trainer = Trainer(self.model, cfg, [None], [None], self.tokenizer, self.id2label, 'cpu')
        try:
            groups = trainer.optimizer.param_groups
            self.assertEqual(groups[0]['initial_lr'], cfg.train.learning_rate)
            self.assertEqual(groups[1]['initial_lr'], 5 * cfg.train.learning_rate)
            self.assertEqual({id(p) for p in groups[1]['params']},
                             {id(p) for p in self.model.gated_fusion.parameters()})
        finally:
            trainer.writer.close()

    def test_torchcrf_fallback_uses_negative_log_likelihood(self):
        from TorchCRF import CRF
        adapter = _CRF(3)
        adapter._kind = 'TorchCRF'
        adapter.backend = CRF(3, use_gpu=False)
        emissions = torch.randn(2, 4, 3, requires_grad=True)
        tags = torch.zeros(2, 4, dtype=torch.long)
        mask = torch.ones(2, 4, dtype=torch.bool)
        loss = adapter(emissions, tags, mask)
        self.assertGreaterEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(emissions.grad).all())

    def test_contextless_gating_is_identity_and_has_finite_gradients(self):
        gate = _GatedFusion(16, gate_hidden=8)
        states = torch.randn(2, 5, 16, requires_grad=True)
        context = torch.tensor([[False] * 5, [True, True, False, False, False]])
        output = gate(states, context)
        torch.testing.assert_close(output[0], states[0])
        output.sum().backward()
        self.assertTrue(torch.isfinite(states.grad).all())

    def test_ensemble_path_never_trains_or_reads_train_data(self):
        path = self.checkpoint('saved')
        data_dir = self.root / 'data/EN-English'
        data_dir.mkdir(parents=True)
        for split in ('dev', 'test'):
            (data_dir / f'en_{split}.conll').write_text('Ada _ _ B-Artist\nworks _ _ O\n\n')
        cfg = Config()
        cfg.data.data_root = str(data_dir.parent)
        cfg.data.ensemble_model_dirs = [str(path), str(path)]
        cfg.log.output_dir = str(self.root / 'forbidden_models')
        cfg.log.predictions_dir = str(self.root / 'outputs')
        with patch('src.multiconer_ner.pipeline.Trainer', side_effect=AssertionError('must not train')):
            summary = run_pipeline(cfg)
        self.assertIn('dev', summary['metrics'])
        self.assertIn('test', summary['metrics'])
        self.assertFalse(Path(cfg.log.output_dir).exists())
        self.assertTrue((self.root / 'outputs/multiconer_ner_ensemble/ensemble_summary.json').is_file())

    def test_mismatched_preprocessing_rejected_before_loading_models(self):
        first, second = self.checkpoint('first'), self.checkpoint('second')
        member = Config.load_json(second / 'pipeline_config.json')
        member.data.use_retrieval = True
        member.save_json(second / 'pipeline_config.json')
        cfg = Config()
        cfg.data.ensemble_model_dirs = [str(first), str(second)]
        with self.assertRaisesRegex(ValueError, 'preprocessing'):
            run_pipeline(cfg)

    def test_mismatched_tokenizer_rejected_before_loading_models(self):
        first, second = self.checkpoint('first'), self.checkpoint('second')
        tokenizer_path = second / 'tokenizer.json'
        data = json.loads(tokenizer_path.read_text())
        data['model']['vocab']['Ada'], data['model']['vocab']['works'] = (
            data['model']['vocab']['works'], data['model']['vocab']['Ada'])
        tokenizer_path.write_text(json.dumps(data))
        cfg = Config()
        cfg.data.ensemble_model_dirs = [str(first), str(second)]
        with self.assertRaisesRegex(ValueError, 'tokenizer'):
            run_pipeline(cfg)

    def test_runner_stops_after_failed_member(self):
        fake = self.root / 'python'
        fake.write_text('#!/bin/bash\nif [[ "$*" == *"-m src.multiconer_ner.main"* ]]; then\n'
                        '  echo "$*" >> "$FAKE_CALLS"\n'
                        '  [[ "$*" == *"--seed 123"* ]] && exit 7\nfi\nexit 0\n')
        fake.chmod(0o755)
        smi = self.root / 'nvidia-smi'
        smi.write_text('#!/bin/bash\nexit 0\n')
        smi.chmod(0o755)
        calls = self.root / 'calls'
        env = dict(os.environ, PY=str(fake), RUN_DIR=str(self.root / 'logs'),
                   EXPERIMENT_PREFIX='unit_test_runner', FAKE_CALLS=str(calls),
                   PATH=str(self.root) + ':' + os.environ['PATH'])
        result = subprocess.run(['bash', 'run_a5.sh'], env=env, capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertEqual(len(calls.read_text().splitlines()), 2)
        self.assertNotIn('--seed 2026', calls.read_text())

    def test_context_dropout_removes_prefix_in_both_views_without_mutation(self):
        ds = NERDataset(self.sentences, self.tokenizer, self.labels, max_length=32,
                        noise_augmenter=NoiseAugmenter(noise_rate=0), context_dropout=1)
        item = ds[0]
        self.assertFalse(any(item['context_mask']))
        self.assertFalse(any(item['noisy_context_mask']))
        self.assertEqual(item['input_ids'], item['noisy_input_ids'])
        self.assertEqual([x for x in item['labels'] if x != -100], [1, 0, 0])
        self.assertTrue(any(ds.examples[0]['context_mask']))
        self.assertEqual(self.sentences[0].context, 'Ada')
        self.assertEqual(ds[1]['input_ids'], ds.examples[1]['input_ids'])

    def test_context_dropout_never_applies_to_dev(self):
        cfg = Config()
        cfg.data.context_dropout = 1
        train, dev = make_dataloaders(
            train_sentences=self.sentences, val_sentences=self.sentences,
            tokenizer=self.tokenizer, label2id=self.labels, data_config=cfg.data,
            train_batch_size=2, val_batch_size=2)
        self.assertFalse(any(train.dataset[0]['context_mask']))
        self.assertTrue(any(dev.dataset[0]['context_mask']))
        for value in (-0.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                NERDataset(self.sentences, self.tokenizer, self.labels, context_dropout=value)

    def adaptation_config(self, source):
        cfg = Config()
        cfg.model.model_name = self.model.model_name
        cfg.data.coarse_head = True
        cfg.data.use_gated_fusion = True
        cfg.data.gated_fusion_hidden = 8
        cfg.train.init_from = str(source)
        cfg.log.output_dir = str(self.root / 'adapted')
        cfg.log.tb_dir = str(self.root / 'tb')
        return cfg

    def test_warm_start_keeps_all_weights_and_rejects_incompatible_labels(self):
        path = self.checkpoint('source')
        cfg = self.adaptation_config(path)
        loaded = initialize_model(cfg, self.labels, self.id2label)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'label IDs'):
            initialize_model(cfg, {'O': 2, 'B-Artist': 1, 'I-Artist': 0}, self.id2label)
        cfg.train.resume_from = str(path)
        with self.assertRaisesRegex(ValueError, 'only one'):
            initialize_model(cfg, self.labels, self.id2label)
        cfg.train.resume_from = None
        cfg.log.output_dir = str(self.root)
        cfg.log.experiment_name = 'source'
        with self.assertRaisesRegex(ValueError, 'different output'):
            initialize_model(cfg, self.labels, self.id2label)

    def test_initial_checkpoint_is_retained_when_adaptation_hurts_dev(self):
        cfg = self.adaptation_config(self.checkpoint('source'))
        cfg.train.num_train_epochs = 1
        cfg.log.save_every_epoch = False
        original = self.model.classifier.weight.detach().clone()
        trainer = Trainer(self.model, cfg, [None], [None], self.tokenizer, self.id2label, 'cpu')
        def worsen():
            with torch.no_grad():
                self.model.classifier.weight.add_(1)
            return 1.0
        with patch.object(trainer, 'evaluate', side_effect=[{'overall_f1': 0.8}, {'overall_f1': 0.7}]), \
             patch.object(trainer, '_train_epoch', side_effect=worsen):
            result = trainer.fit()
        self.assertEqual(result['best_dev_f1'], 0.8)
        self.assertEqual(result['best_dev_epoch'], 0)
        loaded = MultilingualNER.load(trainer.output_dir / 'best')
        torch.testing.assert_close(loaded.classifier.weight, original)

    def test_transfer_runner_includes_pooled_training_and_stops_on_failure(self):
        fake = self.root / 'python'
        fake.write_text('#!/bin/bash\nif [[ "$*" == *"-m src.multiconer_ner.main"* ]]; then\n'
                        '  echo "$*" >> "$FAKE_CALLS"\n'
                        '  [[ "$*" == *"--multilingual"* ]] && exit 7\nfi\nexit 0\n')
        fake.chmod(0o755)
        calls = self.root / 'calls'
        env = dict(os.environ, PY=str(fake), RUN_DIR=str(self.root / 'logs'),
                   EXPERIMENT_PREFIX='unit_test_transfer_runner', FAKE_CALLS=str(calls))
        result = subprocess.run(['bash', 'run_a6.sh'], env=env, capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        commands = calls.read_text().splitlines()
        self.assertEqual(len(commands), 2)
        self.assertIn('--language EN-English', commands[0])
        self.assertIn('--multilingual', commands[1])
        self.assertNotIn('--ensemble-model-dirs', calls.read_text())


if __name__ == '__main__':
    unittest.main()
