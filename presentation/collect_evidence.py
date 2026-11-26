"""Read-only analysis of local data and saved predictions for the final talk."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'presentation'
LARGE = 'a5_large_run_a5_large_20261118_235848'
FINAL = LARGE + '_multi_a5_ensemble'

def records(path):
    tokens, tags, meta = [], [], ''
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                if tokens:
                    yield tokens, tags, meta
                    tokens, tags = [], []
                if line.startswith('#'): meta = line
                continue
            cols = line.split()
            if len(cols) >= 2:
                tokens.append(cols[0]); tags.append(cols[-1])
        if tokens: yield tokens, tags, meta

def spans(tags):
    result = set(); start = None; typ = None
    for i, tag in enumerate(list(tags) + ['O']):
        p, t = (tag.split('-', 1) if '-' in tag else ('O', ''))
        if start is not None and (p != 'I' or t != typ):
            result.add((start, i, typ)); start = None
        if p == 'B': start, typ = i, t
    return result

def json_items(path):
    decoder = json.JSONDecoder(); buf = ''; done = False
    with path.open() as f:
        while not done:
            buf += f.read(1 << 20)
            while True:
                buf = buf.lstrip(' \r\n\t[,')
                if buf.startswith(']'): return
                try: item, end = decoder.raw_decode(buf)
                except json.JSONDecodeError: break
                yield item; buf = buf[end:]
            if not buf and f.tell() == path.stat().st_size: return

def run():
    data = []; train_types = Counter(); train_tags = Counter(); repairs = 0
    sample = None
    for folder in sorted((ROOT/'dataset/multiconer2023').iterdir()):
        if not folder.is_dir() or folder.name.startswith('MULTI'): continue
        for split in ['train', 'dev', 'test']:
            path = next(folder.glob('*_'+split+'.conll'))
            n = ntok = corrupt = entities = 0
            for tokens, tags, meta in records(path):
                n += 1; ntok += len(tokens); corrupt += 'corrupt=True' in meta
                entities += sum(t.startswith('B-') for t in tags)
                if split == 'train':
                    train_tags.update(tags)
                    train_types.update(t[2:] for t in tags if t.startswith('B-'))
                    prev = 'O'
                    for tag in tags:
                        if tag.startswith('I-') and (prev == 'O' or prev[2:] != tag[2:]): repairs += 1
                        prev = tag
                if folder.name == 'EN-English' and split == 'test' and 'corrupt=True' in meta and sample is None:
                    sample = {'tokens':tokens,'tags':tags,'metadata':meta}
            data.append(dict(language=folder.name, split=split, sentences=n, tokens=ntok,
                             mean_length=ntok/n, corrupted=corrupt, entities=entities))
            print(folder.name, split, n, flush=True)
    scores = []
    for folder in sorted((ROOT/'outputs').iterdir()):
        pool = folder/'pooled_test_metrics_rescored.json'
        if not pool.exists(): pool = folder/'pooled_test_metrics.json'
        if not pool.exists(): continue
        for lang, p in [('POOLED', pool)] + [(p.parent.name,p) for p in sorted(folder.glob('*/test_metrics.json'))]:
            m = json.loads(p.read_text())
            scores.append(dict(experiment=folder.name, language=lang,
                               precision=m['overall_precision']*100, recall=m['overall_recall']*100,
                               f1=m['overall_f1']*100, source=str(p.relative_to(ROOT))))
    kb = json.loads((ROOT/'kb_index/entries.json').read_text())
    kb_stats = dict(entries=len(kb), by_language=dict(Counter(x['language'] for x in kb)),
                    descriptions=sum(bool(x['description']) for x in kb))
    del kb
    # Join by sentence order AND assert exact original tokens and repaired gold tags.
    # Strict spans count TP only when both boundaries and type agree.
    groups = {'clean':Counter(), 'corrupted':Counter()}; examples = {'correct':[], 'wrong_type':[], 'missed':[], 'boundary':[]}
    confusion = Counter(); count = 0
    file = ROOT/'outputs'/FINAL/'EN-English/test_predictions.json'
    raw = records(ROOT/'dataset/multiconer2023/EN-English/en_test.conll')
    for pred, (tokens, tags, meta) in zip(json_items(file), raw):
        assert pred['tokens'] == tokens, count
        # Use saved repaired gold labels, same as the evaluator.
        gold, guessed = spans(pred['true_tags']), spans(pred['pred_tags'])
        group = 'corrupted' if 'corrupt=True' in meta else 'clean'
        c = groups[group]; c['sentences'] += 1; c['tp'] += len(gold & guessed); c['gold'] += len(gold); c['predicted'] += len(guessed)
        for a,b,t in gold:
            for x,y,u in guessed:
                if a == x and b == y and t != u: confusion[(t,u)] += 1
        if 5 <= len(tokens) <= 22 and gold:
            cat = None
            if gold == guessed: cat = 'correct'
            elif any(a == x and b == y and t != u for a,b,t in gold for x,y,u in guessed): cat = 'wrong_type'
            elif not guessed: cat = 'missed'
            elif any(max(a,x)<min(b,y) and (a,b)!=(x,y) for a,b,t in gold for x,y,u in guessed): cat = 'boundary'
            if cat and len(examples[cat]) < 6:
                examples[cat].append(dict(index=count, tokens=tokens, gold=sorted(gold), predicted=sorted(guessed), metadata=meta))
        count += 1
    assert count == next(x['sentences'] for x in data if x['language']=='EN-English' and x['split']=='test')
    for c in groups.values():
        c['precision'] = 100*c['tp']/c['predicted']; c['recall'] = 100*c['tp']/c['gold']; c['f1'] = 200*c['tp']/(c['predicted']+c['gold'])
    all_tp=sum(c['tp'] for c in groups.values()); all_den=sum(c['predicted']+c['gold'] for c in groups.values())
    expected=json.loads((ROOT/'outputs'/FINAL/'EN-English/test_metrics.json').read_text())['overall_f1']
    assert abs(2*all_tp/all_den-expected)<1e-10, (2*all_tp/all_den,expected)
    evidence = dict(dataset=data, train_entity_counts=dict(train_types), train_tag_counts=dict(train_tags),
                    bio_repairs_train=repairs, sample=sample, kb=kb_stats, scores=scores,
                    english_final_subsets=groups, examples=examples,
                    english_type_confusions=[dict(gold=a,predicted=b,count=n) for (a,b),n in confusion.most_common(15)])
    (DEST/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False))
    for name, rows in [('dataset_statistics',data),('verified_results',scores)]:
        with (DEST/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('TOTALS', {s:sum(x['sentences'] for x in data if x['split']==s) for s in ['train','dev','test']})
    print('SUBSETS',groups); print('EXAMPLES',examples)

if __name__ == '__main__': run()
