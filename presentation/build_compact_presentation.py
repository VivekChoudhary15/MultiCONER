"""Build a 20-slide final talk, retaining the evidence and technical notes."""
import ast
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
original_source = (HERE/'build_presentation.py').read_text()
# Reuse verified evidence, charts, and layout functions without generating 47 slides.
exec(compile(original_source.split('# 1\n')[0], str(HERE/'build_presentation.py'), 'exec'))

archive = OUT/'archive_47_slides'
archive.mkdir(exist_ok=True)
for name in ['MultiCoNER_II_Final_Presentation.pptx','MultiCoNER_II_Final_Presentation.pdf','Presenter_Guide.txt']:
    if not (archive/name).exists(): shutil.copy2(OUT/name,archive/name)
old = Presentation(archive/'MultiCoNER_II_Final_Presentation.pptx')
def detail(*nums):
    return '\n\n'.join(old.slides[n-1].notes_slide.notes_text_frame.text for n in nums)
def literal(name):
    for node in ast.parse(original_source).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.literal_eval(node.value)
refs=literal('refs'); contributions=literal('contributions'); qa=literal('qa')

# 1 — scope and headline.
s=slide('Robust Fine-grained Multilingual NER','CS-685 NLP • final project presentation','MultiCoNER II / SemEval-2023 Task 2 • evidence snapshot: 25 November 2026',detail(1,2))
text(s,'MultiCoNER II',.7,1.94,11.9,.66,40,TEAL,True)
text(s,'Retrieval • Noise-aware learning • Gated fusion • Ensemble',.7,2.85,11.9,.6,25)
for x,value,label in [(.75,'12','languages'),(4.9,'33','fine entity types'),(9.05,'77.58','pooled test micro-F1 (%)')]:
    text(s,value,x,3.85,3.6,.8,44,NAVY,True); text(s,label,x,4.75,3.6,.53,18,MUTED)
text(s,'Vivek • Prakul • Lakshya • Arani • Ali • Suyash',.75,5.7,11.8,.55,23,NAVY,True)

# 2 — task, applications, motivation, prior-method limitations.
s=slide('Problem, motivation, and limits of existing methods','1 • problem statement & motivation','References: MultiCoNER II [R1,R2]; XLM-R [R3]; U-RaNER [R4]; PAI [R5]',detail(3,4,5))
text(s,'Given tokens X, predict BIO labels Y: exact entity boundaries + one of 33 types.',.75,1.86,11.85,.67,23,NAVY,True)
table(s,['Illustrative input','Required interpretation','Real-world use'],[['“dark 2017 cast”','Dark → VisualWork','Search and media indexing'],['“tesla model 3 range”','Model 3 → Vehicle','Catalog search / entity linking'],['“lionel messsi joined inter miami”','Names remain Athlete / SportsGRP','Noisy multilingual text extraction']],y=2.8,h=1.95,size=18,widths=[4.6,4.1,3.3])
for x,head,body in [(.75,'Why this is difficult','Short context, rare names, fine type distinctions, multiple scripts, and spelling errors.'),(6.75,'Limits of prior methods','Encoder + CRF lacks facts; raw retrieved text can introduce irrelevant or misleading evidence.')]:
    rect(s,x,4.98,5.75,1.13,WHITE,radius=True)
    text(s,head,x+.16,5.08,5.4,.31,19,TEAL,True)
    text(s,body,x+.16,5.48,5.4,.48,17)
takeaway(s,'Question: can external context improve NER while remaining robust to noise and wrong matches?')

# 3 — data source, taxonomy, counts and sample.
s=slide('Dataset: MultiCoNER II, 12 languages, 67 BIO labels','2 • dataset source, labels & examples','Sources: Fetahu et al. [R1,R2]; local dataset/multiconer2023; measured counts exclude derived MULTI folder',detail(6,7,8,10))
table(s,['Train sentences','Dev sentences','Test sentences'],[[f"{totals['train']:,}",f"{totals['dev']:,}",f"{totals['test']:,}"]],y=1.9,h=.93,size=22)
text(s,'Source: SemEval-2023 Task 2 release; CoNLL tokens, BIO labels, sentence metadata.',.75,3.06,11.8,.48,21)
text(s,'Languages: Bangla, German, English, Spanish, Farsi, French, Hindi, Italian,\nPortuguese, Swedish, Ukrainian, Chinese.',.75,3.64,11.8,.82,20)
text(s,'6 groups → 33 types: LOC (4), CW (5), GRP (7), PER (7), PROD (5), MED (5).\nFine tags: 1 + 2×33 = 67. Auxiliary coarse BIO tags: 1 + 2×6 = 13.',.75,4.65,11.8,.88,21,NAVY,True)
text(s,'Real noisy sample: sid / B-Artist   jjames / I-Artist\nMetadata: corrupt=True; jjames was changed from james.',.75,5.77,11.8,.76,20,TEAL,True)

# 4 — graph, distribution interpretation and class imbalance.
s=slide('Data distribution: small training splits, large tests','2 • dataset statistics & distribution','Sources: dataset_statistics.csv; evidence.json / train_entity_counts; original CoNLL corruption headers',detail(8,9,12))
picture(s,'distribution',x=.65,y=1.9,w=8.35)
text(s,'91.7% of sentences are test data.\n\nTraining per language:\n9,632–16,778 sentences.\n\nEight languages contain\ncorrupted test sentences\n(about 28–30%).',9.3,2.03,3.25,2.8,19)
most=max(E['train_entity_counts'].items(),key=lambda x:x[1]); least=min(E['train_entity_counts'].items(),key=lambda x:x[1])
text(s,f"Training type imbalance:\n{most[0]}: {most[1]:,}\n{least[0]}: {least[1]:,}",9.3,5.04,3.25,.95,17,NAVY,True)
takeaway(s,'Uniform language sampling during training; pooled micro-F1 follows test entity counts.')

# 5 — preprocessing.
s=slide('Preprocessing keeps supervision aligned to words','2 • preprocessing & data integrity','Source: data.py: CoNLL parsing, repair_bio_tags, NERDataset._encode_one, collator',detail(11))
flow(s,[('Parse & repair','Read sentence metadata\nRepair invalid I → B\nBuild train-only label map'),('Tokenize & align','XLM-R subwords\nFirst subword gets tag\nOther positions: −100'),('Preserve sentence','Context prefix first\nDrop excess context\nMaximum length 256'),('Batch & decode','Dynamic padding\nCompact word positions\nCRF predicts word tags')],y=2.0)
bullets(s,['Train only on train; choose checkpoints on dev; report final labeled test results.','Pool the 12 language directories; exclude MULTI-Multilingual to avoid double counting.','Clean and noisy views may tokenize differently; align them by original word order.'],y=4.57,gap=.5,size=19)
takeaway(s,'Context, padding, special tokens, and continuation subwords never receive NER supervision.')

# 6 — staged method and main architecture.
s=slide('Proposed architecture and experiment stages','3 • methodology • architecture diagram','Sources: pipeline.py, retriever.py, data.py, model.py, ensemble.py',detail(13,14))
flow(s,[('Input sentence','Language-specific query\nOriginal word sequence'),('A1–A2 retrieval','Wikipedia + BM25\nFilter / fold restriction\nBuild context prefix'),('A0 encoder','XLM-R on\n[prefix; sentence]\nContextual word states'),('A4 fusion','Token attends to context\nLearn scalar gate\nMix representations'),('Fine head + CRF','67 label emissions\nJoint Viterbi decoding\nExact entity spans')],y=2.0)
text(s,'A3 training: shared clean/noisy encoder passes + coarse supervision + consistency loss.',.8,4.7,11.7,.65,22,NAVY,True)
text(s,'A5 inference: three compatible models → average emissions and CRF scores → decode once.',.8,5.54,11.7,.65,22,TEAL,True)
text(s,'A0 baseline → A1 retrieval → A2 controls → A3 noise training → A4 fusion → A5 ensemble',.8,6.38,11.7,.34,16,MUTED)

# 7 — existing architecture, working principle and modifications, CRF math.
s=slide('Backbone and structured prediction: XLM-R + CRF','3–4 • model architecture & sequence formulation','Sources: saved backbone configs; model.py; XLM-R [R3]; CRF [R8]',detail(15,20))
table(s,['Backbone','Transformer layers','Hidden size','Attention heads'],[['XLM-R-base','12','768','12'],['XLM-R-large','24','1,024','16']],y=1.9,h=1.45,size=19,widths=[3,3.5,2.5,3])
text(s,'Masked-language pretraining across 100 languages; shared subwords and full fine-tuning.\nSelf-attention → residual + normalization → feed-forward layers.',.8,3.55,11.7,.74,20)
text(s,'Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V',.8,4.45,11.7,.49,24,NAVY,True)
text(s,'Task head: dropout(0.1) → 67-way linear classifier → word-level CRF.',.8,5.07,11.7,.47,21,TEAL,True)
text(s,'S(X,Y) = start + Σᵢ Eᵢ,yᵢ + Σᵢ₌₂ Aᵧᵢ₋₁,ᵧᵢ + end\nLCRF = −S(X,Ygold) + log ΣY′ exp S(X,Y′);   Ŷ = argmaxY S(X,Y)',.8,5.7,11.7,.92,20,NAVY,True)

# 8 — KB provenance, BM25 and A2.
s=slide('Retrieval: add knowledge, then control its quality','3–4 • A1–A2 mechanism & BM25 equation','Sources: build_kb.py, kb.py, retriever.py; BM25 [R7]; inspirations [R4,R5]',detail(12,16,17))
text(s,'168,139 cached Wikipedia entries built from training mentions.\n41,601 (24.7%) are title-only fallbacks; no full Wikidata graph or dense retrieval.',.8,1.9,11.7,.84,21)
text(s,'BM25(q,d) = Σₜ∈q IDF(t) · f(t,d)(k₁+1) /\n                         [f(t,d)+k₁(1−b+b|d|/avgdl)]',.8,3.04,11.7,.95,23,NAVY,True)
table(s,['Retrieval / filtering','Training self-lookup control'],[['Language-specific top 5; k₁=1.5, b=0.75','Assign training sentences to 5 random folds'],['Keep score ≥1.0; cap 3 entries; budget 64 tokens','Mention must occur outside the query’s fold'],['No accepted hit → omit the prefix','Dev/test use the frozen training-derived KB']],y=4.3,h=1.72,size=18,widths=[6,6])
takeaway(s,'A2 changes both filtering and fold restrictions; their individual effects are not isolated.')

# 9 — A3/A4 method equations.
s=slide('Noise-aware learning and gated knowledge fusion','3–4 • A3–A4 technical details','Sources: NoiseAugmenter in data.py; trainer.py word alignment; model.py:_GatedFusion',detail(18,19,35))
rect(s,.7,1.92,5.82,4.12,WHITE,radius=True); rect(s,6.76,1.92,5.82,4.12,WHITE,radius=True)
text(s,'A3 • shared clean / noisy views',.9,2.12,5.4,.62,22,TEAL,True)
text(s,'Entity-token corruption probability 0.3:\nkeyboard typo, swap, drop, insert.\n\nSame BIO gold labels in both views.\nAlign first-subword emissions by word.\nCoarse auxiliary head: 13 BIO labels.',.9,2.96,5.35,2.55,20)
text(s,'A4 • token-specific context gate',6.96,2.12,5.4,.62,22,TEAL,True)
text(s,'kₜ = MHA(hₜ, Hctx, Hctx)\ngₜ = σ(MLP([hₜ ; kₜ]))\nzₜ = gₜkₜ + (1−gₜ)hₜ',6.96,2.96,5.35,1.55,22,NAVY,True)
text(s,'8 fusion heads; MLP hidden size 256.\nGate bias −3 (initially mostly closed).\nhₜ already contains encoder context.',6.96,4.68,5.35,1.0,18)
takeaway(s,'Observed gates collapse near zero; a post-encoder gate cannot remove prior context influence.')

# 10 — all objective and optimization equations.
s=slide('Training objective and optimization','4 • mathematical formulation & hyperparameters','Sources: trainer.py:_a3_forward / _train_epoch; model.py loss terms; AdamW [R9]',detail(21,22))
text(s,'Lview(v) = LCRF(v) + 0.5 Lcoarse-CE(v) + 0.3 Ltoken-CE(v)',.8,1.95,11.7,.64,24,NAVY,True)
text(s,'L = Lview(clean) + Lview(noisy) + 1.0 LKL',.8,2.85,11.7,.58,27,TEAL,True)
text(s,'LKL = (1/M) Σᵢ Σₖ pᶜᵢₖ log(pᶜᵢₖ/pⁿᵢₖ)',.8,3.7,11.7,.58,25,NAVY,True)
text(s,'pᶜ is detached; pⁿ receives consistency gradients. M = aligned word count.\nKL compares 67-way emission softmaxes, not full CRF sequence distributions.',.8,4.42,11.7,.79,19)
text(s,'AdamW: θₜ₊₁ = θₜ − ηₜ[m̂ₜ/(√v̂ₜ+ε) + λwdθₜ]\nLR 3e−5 (member 3: 2e−5); decay 0.01; warmup 10%; linear decay; clip norm 1.',.8,5.4,11.7,.88,20)
text(s,'Extra token CE uses context-conditioned logits; it is not a context-free encoder pass.',.8,6.5,11.7,.3,15,MUTED)

# 11 — config, baseline, eval metric equations.
s=slide('Experimental setup and exact-span evaluation','5 • training configuration, baselines & metrics','Sources: saved pipeline_config.json; evaluate.py (seqeval strict IOB2); official task protocol [R6]',detail(23,24))
table(s,['Configuration','Base comparison','Large ensemble members'],[['Train / eval batch','16 / 32–128','4 / 16'],['Epochs / max length','5 / 256 subwords','5 / 256 subwords'],['Checkpoint choice','Best dev F1; patience 3 epochs','Same; bf16 AMP'],['Seeds / data','Usually 42; EN-only or 12-language pool','42, 123, 2026; same two tracks']],y=1.88,h=2.18,size=18,widths=[4,4,4])
text(s,'Hardware/software: RTX A5000 (24 GB), PyTorch, Transformers.\nBaseline: XLM-R-base + CRF (A0); staged A1–A5 comparisons; EN large A0 reference.',.8,4.28,11.7,.77,19)
text(s,'P = TP/(TP+FP)     R = TP/(TP+FN)     F1 = 2TP/(2TP+FP+FN)',.8,5.33,11.7,.58,23,NAVY,True)
text(s,'TP requires exact boundaries + type. Pooled = sum entity counts over languages.',.8,6.02,11.7,.4,18)
takeaway(s,'Project results are micro-F1; official leaderboard macro-F1 is not directly comparable.',y=6.5)

# 12 — base table and explanations.
s=slide('Base ablations: retrieval helps only with controls','6 • quantitative results & analysis','Source: verified_results.csv; corrected A1/A2 pooled metrics after Chinese rescoring',detail(25,26,37))
rows=[]
labels=['A0 • baseline','A1 • raw retrieval','A2 • filtered + folds','A3 • noise objective','A4 • gated fusion']
for label,(_,en,multi) in zip(labels,base):
    rows.append([label,f"{metric(en)['f1']:.2f}",f"{metric(multi,'EN-English')['f1']:.2f}",f"{metric(multi)['f1']:.2f}"])
rows.append(['A5 • base ensemble','65.33','—','—'])
table(s,['Base system','EN-only → EN','Pooled → EN','Pooled → all 12'],rows,y=1.89,h=3.15,size=18,widths=[4.1,2.6,2.6,2.7])
text(s,'A1 hurts (−5.34 pooled points vs A0); A2 recovers +5.86 points over A1.\nA3 adds +1.08 over A2; A4 is effectively flat (72.01 vs 72.02).',.8,5.28,11.7,.85,20)
takeaway(s,'A2 and A3 bundle changes; no confidence intervals or controlled seed repeats are recorded.')

# 13 — ensemble mathematical rule+results (base capacity reference).
s=slide('Large-model ensemble: strongest completed system','6 • ensemble mechanism & quantitative comparison','Sources: large member test metrics; ensemble_summary.json; ensemble.py',detail(27,28,29))
text(s,'Ē = Σₘ wₘEᵐ;     Ā = Σₘ wₘAᵐ;     wₘ = 1/3.',.8,1.91,11.7,.59,24,NAVY,True)
text(s,'Average emissions and CRF start/transition/end scores, then Viterbi(Ē, Ā).\nMembers share labels, tokenizer behavior, and retrieval settings.',.8,2.54,11.7,.61,18)
rows=[]
for i in [1,2,3]:
    rows.append([f'Large member {i}',f"{metric(PREFIX+f'_en_seed{i}')['f1']:.2f}",f"{metric(PREFIX+f'_multi_seed{i}')['f1']:.2f}"])
rows.append(['Equal-weight ensemble',f"{metric(ENFINAL)['f1']:.2f}",f"{metric(FINAL)['f1']:.2f}"])
table(s,['System','EN-only test F1','Pooled 12-language test F1'],rows,y=3.24,h=2.21,size=19,widths=[4,3.6,4.4])
text(s,'Ensemble gains: +2.00 EN and +1.75 pooled points over each track’s best member.\nEN-only large A0: 68.14. No standalone large pooled A0 is available.',.8,5.63,11.7,.73,19)
text(s,'Members vary in seeds, LR, noise rate, and fusion LR multiplier—not pure seed replications.',.8,6.53,11.7,.27,14,MUTED)

# 14 — per-language chart.
s=slide('Language analysis: a pooled score hides variation','6 • quantitative graph & interpretation','Sources: A0 pooled and final large pooled per-language test_metrics.json; chart uses exact saved scores',detail(27,30))
picture(s,'languages',x=.65,y=1.86,w=9.02)
text(s,'Final range:\nHindi: 83.68\nChinese: 69.79\n\nOn English test:\nEN-only ensemble 71.14\nPooled ensemble 74.74',9.9,2.0,2.7,2.75,18)
text(s,'Variation may reflect script,\ntraining data, KB coverage,\nand noise; causes are\nnot isolated.',9.9,5.02,2.7,1.05,17)
takeaway(s,'This chart changes capacity and ensemble as well as components; it is not a gating ablation.')

# 15 — type distribution and clean/noise measured slice.
s=slide('Remaining difficulty: fine types and noisy text','6 • subgroup analysis','Sources: final pooled by_type metrics; verified clean/corrupted English prediction-to-data join',detail(31,32,35))
picture(s,'types',x=.63,y=1.9,w=7.35)
text(s,'Final pooled model on English',8.25,1.99,4.2,.56,21,TEAL,True)
rows=[]
for key,label in [('clean','Clean'),('corrupted','Corrupted')]:
    c=E['english_final_subsets'][key]; rows.append([label,f"{c['sentences']:,}",f"{c['f1']:.2f}"])
table(s,['Subset','Sentences','F1'],rows,x=8.25,y=2.85,w=4.35,h=1.55,size=17,widths=[1.5,1.7,1.15])
text(s,'Clean–corrupted gap: 4.60 points.\n\nDifferent sentence populations;\nthis does not isolate A3’s effect.\n\nMicro-F1 gives rare classes less\nweight; inspect type support.',8.25,4.68,4.35,1.45,18)
takeaway(s,'Fine-type errors and noise-associated errors persist despite the higher overall F1.')

# 16 — success and two actual failures with gold and prediction.
def ent(ex,field):
    return '; '.join(' '.join(ex['tokens'][a:b])+' → '+t for a,b,t in ex[field]) or '(no entities)'
s=slide('Qualitative results: a success and two failures','6 • representative examples from saved predictions','Source: final large pooled ensemble / EN-English/test_predictions.json; zero-based sentence indexes in evidence.json',detail(33,34))
examples=[('Correct',E['examples']['correct'][0],TEAL),('Wrong fine type',E['examples']['wrong_type'][1],GOLD),('Missed noisy name',E['examples']['missed'][0],RED)]
for i,(label,ex,col) in enumerate(examples):
    y=1.85+i*1.56; rect(s,.72,y,11.9,1.39,WHITE,radius=True)
    text(s,label+f" • sentence {ex['index']}",.92,y+.1,11.4,.31,17,col,True)
    text(s,' '.join(ex['tokens']),.92,y+.49,11.4,.39,17,NAVY)
    text(s,'Gold: '+ent(ex,'gold')+'   |   Predicted: '+ent(ex,'predicted'),.92,y+.9,11.4,.43,14)
text(s,'A correct boundary with the wrong type creates both an FP and an FN. Examples are selected, not random.',.8,6.61,11.7,.26,14,MUTED)

# 17 — conclusion, gates, validity and future in one readable table.
s=slide('Conclusion, limitations, and next experiments','7 • key findings & future work','Sources: verified experiment outputs and gate histories; proposed next steps are not completed work',detail(35,37,38,39))
text(s,'Strongest result: 77.58 pooled micro-F1 (+7.16 vs base A0).\nNoise-aware base A3: 72.02 (+1.61 vs base A0).',.8,1.94,11.7,.86,25,NAVY,True)
table(s,['What the evidence shows','Limitation / next improvement'],[['Raw retrieval hurts; A2 + A3 recover gains','Separate filter, fold, KL, and coarse-head ablations'],['A4 has no clear pooled gain; gates approach zero','True separate context encoder; matched no-fusion run'],['Large ensemble improves best-member F1','Measure latency/memory; test distillation'],['Noise and fine-class weaknesses remain','Macro-F1, subgroup scores, repeated seeds + intervals']],y=3.09,h=2.66,size=19,widths=[5.9,6.1])
text(s,'Validity: bundled changes, no large pooled A0, no significance tests. Historical A3/A4\ncheckpoints omit coarse-head weights; exact auxiliary-state replay is incomplete.',.8,6.03,11.7,.66,17,MUTED)

# 18–19 — preserve equal detail for the six named members.
for block in range(2):
    s=slide(f'Individual contributions • {block+1}/2','8 • proposed allocation • confirm actual ownership before presenting','Names supplied by team; equal-detail draft responsibilities, not verified historical authorship',detail(40+block))
    for i,(name,focus,a,b,c) in enumerate(contributions[block*3:(block+1)*3]):
        card(s,name+' • '+focus,a+'\n'+b+'\n'+c,.65+i*4.1,1.95,3.84,4.25,size=17)
    takeaway(s,'Every member prepares the entire architecture, equations, evaluation, results, and limitations.')

# 20 — readable bibliography, references also live in each slide's notes.
s=slide('References','Dataset • architecture • methodology • optimization','Primary papers and official resources • full citations and URLs are also in the presenter guide',detail(43,44))
short={
 'R1':'Fetahu et al. (2023). SemEval-2023 Task 2: MultiCoNER 2.',
 'R2':'Fetahu et al. (2023). MultiCoNER v2 dataset. Findings EMNLP.',
 'R3':'Conneau et al. (2020). Cross-lingual Representation Learning at Scale.',
 'R4':'Tan et al. (2023). DAMO-NLP: Unified Retrieval-augmented NER.',
 'R5':'Ma et al. (2023). PAI: NER with External Entity Information.',
 'R6':'MultiCoNER II organizers. Official task and macro-F1 leaderboard.',
 'R7':'Robertson & Zaragoza (2009). BM25 and Beyond.',
 'R8':'Lafferty et al. (2001). Conditional Random Fields.',
 'R9':'Loshchilov & Hutter (2019). Decoupled Weight Decay (AdamW).',
}
for i,(rid,title,url) in enumerate(refs):
    col=0 if i<5 else 1; row=i if i<5 else i-5; x=.72+col*6.13; y=1.87+row*.94
    text(s,f'[{rid}] '+short[rid],x,y,5.87,.5,16,NAVY,True)
    box=text(s,url,x,y+.52,5.87,.32,11,TEAL)
    box.text_frame.paragraphs[0].runs[0].hyperlink.address=url

assert len(prs.slides)==20
prs.core_properties.title='MultiCoNER II — Final Presentation (20 Slides)'
prs.core_properties.author='Vivek, Prakul, Lakshya, Arani, Ali, Suyash'
prs.core_properties.subject='CS-685 NLP • all eight presentation requirements'
prs.save(OUT/'MultiCoNER_II_Final_Presentation.pptx')

coverage=[
 '1. Problem statement & motivation: slides 2–3.',
 '2. Datasets (sources, samples, counts, distribution, preprocessing): slides 3–5.',
 '3. Methodology (architecture, backbone and modifications): slides 6–9, 13.',
 '4. Mathematical formulation (CRF, BM25, gates, losses, AdamW): slides 7–11, 13.',
 '5. Experimental setup, baselines, metrics: slides 11–13.',
 '6. Quantitative/qualitative results, graphs, ablations and failures: slides 12–16.',
 '7. Conclusion, limitations and future work: slide 17.',
 '8. Individual contributions with equal detail: slides 18–19.',
 'References: slide 20; citations also included in slide footers and notes.',
]
guide=['MULTICONER II — 20-SLIDE PRESENTER GUIDE',
       'Exactly 20 slides, including title, references, and all contribution slides. No hidden appendix slides.',
       'Speaker notes retain technical depth without crowding the visible slides.',
       'Suggested timing: slide 1 (30s); 2–5 (4 min); 6–10 (6 min); 11–16 (6 min); 17–19 (3 min); 20 (reference).',
       'Contributions are a proposed equal-detail allocation; confirm actual historical ownership before presenting.',
       '', 'GUIDELINE COVERAGE',*coverage]
for i,(title,note) in enumerate(zip(titles,notes),1):
    guide+=['','='*76,f'SLIDE {i}: {title}','='*76,note]
guide+=['','TECHNICAL Q&A FOR EVERY MEMBER']
for q,a in qa: guide+=['',q,a]
guide+=['','FULL REFERENCES']+[f'[{rid}] {title}\n{url}' for rid,title,url in refs]
(OUT/'Presenter_Guide.txt').write_text('\n'.join(guide))
(OUT/'20_slide_coverage.txt').write_text('\n'.join(coverage))
print('Created exactly 20 slides with speaker notes; originals archived in',archive)
for i,title in enumerate(titles,1): print(i,title)
