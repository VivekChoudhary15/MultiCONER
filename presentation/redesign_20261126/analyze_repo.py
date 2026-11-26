"""Measure repository failure modes without using final benchmark F1 scores."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')

from transformers import AutoTokenizer
from src.multiconer_ner.data import NERDataset, load_split_sentences
from src.multiconer_ner.kb import KBIndex
from src.multiconer_ner.retriever import Retriever

HERE = Path(__file__).resolve().parent
PREFIX = 'a5_large_run_a5_large_20261118_235848'


def main():
    evidence = {'scope':'Failure mechanisms, encoding coverage and model configuration. No final F1 scores are used.',
                'prediction_coverage':{}, 'source_files':[]}
    for experiment in ['a1_multi_retrieval','a2_multi_kfold']:
        evidence['prediction_coverage'][experiment]={}
        for suffix in ['', '_rescored']:
            path=ROOT/'outputs'/experiment/f'ZH-Chinese{suffix}'/'test_predictions.json'
            raw=path.read_bytes()
            data=json.loads(raw)
            count=sum(bool(row['true_tags']) for row in data)
            evidence['prediction_coverage'][experiment]['after' if suffix else 'before']={
                'total_sentences':len(data), 'nonempty_label_sentences':count,
                'coverage_percent':round(100*count/len(data),3),
                'scored_word_positions':sum(len(row['true_tags']) for row in data),
                'empty_sentence_count':sum(not row['true_tags'] for row in data),
                'source':str(path.relative_to(ROOT)), 'sha256':hashlib.sha256(raw).hexdigest()}
    gold=load_split_sentences(ROOT/'dataset/multiconer2023','ZH-Chinese','test')
    for experiment in evidence['prediction_coverage']:
        path=ROOT/'outputs'/experiment/'ZH-Chinese_rescored/test_predictions.json'
        rescored=json.loads(path.read_text())
        assert len(rescored)==len(gold)
        assert all(row['tokens']==sentence.tokens and row['true_tags']==sentence.tags
                   for row,sentence in zip(rescored,gold)),experiment
        evidence['prediction_coverage'][experiment]['after']['all_tokens_and_gold_labels_match_source']=True

    checkpoint=ROOT/'models'/f'{PREFIX}_multi_seed1'/'best_model'
    cfg=json.loads((checkpoint/'pipeline_config.json').read_text())['data']
    original=json.loads((ROOT/'outputs/a2_multi_kfold/ZH-Chinese/test_predictions.json').read_text())
    index=next(i for i,row in enumerate(original) if not row['true_tags'])
    retriever=Retriever(KBIndex.load(ROOT/'kb_index'))
    sentence=retriever.attach_context([gold[index]],language='ZH-Chinese',top_k=cfg['retrieval_top_k'],
        min_score=cfg['retrieval_min_score'],max_entries=cfg['max_context_entries'],
        max_tokens=cfg['context_max_tokens'],skip_low_confidence=cfg['skip_low_confidence'])[0]
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    old_prefix=sentence.context.split()[:cfg['context_max_tokens']]
    old_encoding=tokenizer(old_prefix+sentence.tokens,is_split_into_words=True,
                           truncation=True,max_length=cfg['max_length'])
    before=len({word for word in old_encoding.word_ids() if word is not None and word>=len(old_prefix)})
    ds=NERDataset([sentence],tokenizer,json.loads((checkpoint/'label2id.json').read_text()),
                  max_length=cfg['max_length'],context_max_tokens=cfg['context_max_tokens'])
    after=sum(label!=-100 for label in ds.examples[0]['labels'])
    evidence['chinese_reproduction']={
        'sentence_index':index,'original_tokens':sentence.tokens,
        'context':sentence.context,'legacy_whitespace_prefix_units':len(old_prefix),
        'legacy_sentence_word_positions_after_truncation':before,
        'fixed_sentence_word_positions_after_truncation':after,
        'original_sentence_words':len(sentence.tokens),
        'legacy_reproduction':'Whitespace prefix splitting followed by end truncation at 256 subwords.',
        'fix':'CJK character-aware context units plus trimming the prefix to reserve the sentence budget.',
        'source':'src/multiconer_ner/data.py:NERDataset._context_words and _encode_one'}
    assert before==0 and after==len(sentence.tokens)

    log=ROOT/'logs/run_a3_20261113_162418/4_a3_multi.log'
    # Read only the retrieval diagnostic preceding the training progress output.
    prefix=log.read_text(errors='replace')[:25000]
    match=re.search(r'ZH-Chinese/test: context attached to (\d+)/(\d+) sentences; context names an own gold entity in ([\d.]+)%',prefix)
    if not match:
        raise AssertionError('Chinese retrieval diagnostic not found')
    evidence['retrieval_diagnostic']={
        'with_context':int(match[1]),'total_sentences':int(match[2]),
        'exact_gold_mention_title_in_prefix_percent':float(match[3]),
        'caveat':'Exact title overlap is a coverage diagnostic, not a semantic relevance or accuracy score.',
        'source':str(log.relative_to(ROOT))}
    members=[]
    for i in range(1,4):
        folder=ROOT/'models'/f'{PREFIX}_multi_seed{i}'/'best_model'
        config=json.loads((folder/'pipeline_config.json').read_text())
        state=json.loads((folder/'training_state.json').read_text())
        history=[{'epoch':h['epoch']+1,'mean_gate':h['gate_mean'],
                  'fraction_below_0_01':h['gate_closed_fraction']}
                 for h in state['history'] if 'gate_mean' in h]
        members.append({'member':i,'seed':config['train']['seed'],
                        'learning_rate':config['train']['learning_rate'],
                        'fusion_lr_multiplier':config['train']['fusion_lr_multiplier'],
                        'noise_rate':config['data']['noise_rate'],'gate_history':history})
        assert history and all(h['fraction_below_0_01']==1.0 for h in history)
    evidence['member_configuration_and_gates']=members
    evidence['ensemble_implementation']={
        'source':'src/multiconer_ner/ensemble.py:ensemble_crf and predict_split_ensemble',
        'order':['three encoders + fusion + fine-label emissions',
                 'equal-weight mean of emissions and CRF start/transition/end parameters',
                 'one Viterbi decode with the ensemble CRF','word BIO labels and entity spans'],
        'not_performed':'Averaging three scalar F1 scores or voting on already decoded BIO tags.',
        'CRF':'Conditional Random Field: a trainable sequence scorer over neighboring word labels.'}
    (HERE/'repo_analysis.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:value for key,value in evidence.items()
                      if key in ['prediction_coverage','chinese_reproduction','retrieval_diagnostic']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
