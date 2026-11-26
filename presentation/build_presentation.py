"""Generate the editable final project talk from verified local evidence."""
import sys
sys.path.insert(0, '/tmp/multiconer_presentation_deps')
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'presentation'
ASSETS = OUT/'assets'
ASSETS.mkdir(exist_ok=True)
E = json.loads((OUT/'evidence.json').read_text())
PREFIX = 'a5_large_run_a5_large_20261118_235848'
FINAL = PREFIX+'_multi_a5_ensemble'
ENFINAL = PREFIX+'_en_a5_ensemble'
NAVY='14283F'; TEAL='087F8C'; GOLD='D89428'; RED='BE4C4C'; INK='23384D'; MUTED='526579'; BG='F5F7FA'; WHITE='FFFFFF'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#'+INK,'text.color':'#'+INK,'xtick.color':'#'+MUTED,'ytick.color':'#'+MUTED,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})

def metric(exp, language='POOLED'):
    return next(x for x in E['scores'] if x['experiment']==exp and x['language']==language)

def saved(exp, file='training_state.json'):
    return json.loads((ROOT/'models'/exp/'best_model'/file).read_text())

def chart(name, plot, size=(10,4.6)):
    fig, ax=plt.subplots(figsize=size); plot(fig,ax); fig.tight_layout(pad=1.6)
    path=ASSETS/(name+'.png'); fig.savefig(path,dpi=190); plt.close(fig); return path

langs=sorted({x['language'] for x in E['dataset']})
counts={lang:{s:next(x for x in E['dataset'] if x['language']==lang and x['split']==s) for s in ['train','dev','test']} for lang in langs}
totals={s:sum(counts[l][s]['sentences'] for l in langs) for s in ['train','dev','test']}

def distribution(fig,ax):
    x=np.arange(12); bottom=np.zeros(12)
    for split,c in [('train','#087F8C'),('dev','#D89428'),('test','#8AA8C7')]:
        vals=np.array([counts[l][split]['sentences'] for l in langs]); ax.bar(x,vals/1000,bottom=bottom/1000,label=split,color=c); bottom+=vals
    ax.set_xticks(x,[l[:2] for l in langs]); ax.set_ylabel('Sentences (thousands)'); ax.legend(ncol=3,frameon=False); ax.set_ylim(0,max(bottom)/1000*1.15)
chart('distribution',distribution)

base=[('A0','a0_en_baseline','multiconer_ner'),('A1','a1_en_retrieval','a1_multi_retrieval'),('A2','a2_en_kfold','a2_multi_kfold'),('A3','a1a2a3_en','a1a2a3_multi'),('A4','a1a2a3a4_en','a1a2a3a4_multi')]
def ablation(fig,ax):
    for idx,(track,col) in enumerate([('EN-only → EN','#087F8C'),('Pooled → 12 languages','#456B9A')]):
        vals=[metric(row[idx+1])['f1'] for row in base]; ax.plot([r[0] for r in base],vals,'o-',lw=2.5,color=col,label=track)
        for i,y in enumerate(vals): ax.annotate(f'{y:.2f}',(i,y),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10)
    ax.set_ylabel('Strict entity micro-F1 (%)'); ax.set_ylim(55,77); ax.legend(loc='lower right',frameon=False); ax.grid(axis='y',alpha=.15)
chart('ablation',ablation)

def language_results(fig,ax):
    x=np.arange(12); w=.36
    for off,exp,label,c in [(-w/2,'multiconer_ner','A0 base, pooled','#9CB2CB'),(w/2,FINAL,'Large A5, pooled','#087F8C')]:
        vals=[metric(exp,l)['f1'] for l in langs]; bars=ax.bar(x+off,vals,w,label=label,color=c)
        if exp==FINAL:
            for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+.5,f'{v:.1f}',ha='center',fontsize=8)
    ax.set_xticks(x,[l[:2] for l in langs]); ax.set_ylim(0,97); ax.set_ylabel('Strict entity micro-F1 (%)'); ax.legend(ncol=2,frameon=False,loc='upper left')
chart('languages',language_results)

def class_dist(fig,ax):
    pairs=sorted(E['train_entity_counts'].items(),key=lambda x:x[1],reverse=True)
    pairs=pairs[:8]+pairs[-6:]; names=[x[0] for x in pairs]; vals=[x[1] for x in pairs]
    ax.barh(names[::-1],vals[::-1],color=['#D89428']*6+['#087F8C']*8); ax.set_xscale('log'); ax.set_xlabel('Training entity spans (log scale)')
chart('class_distribution',class_dist,size=(10,5.5))

types=json.loads((ROOT/'outputs'/FINAL/'pooled_test_metrics.json').read_text())['by_type']
def type_results(fig,ax):
    pairs=sorted(types.items(),key=lambda x:x[1]['f1']); selected=pairs[:6]+pairs[-6:]
    ax.barh([x[0] for x in selected],[x[1]['f1']*100 for x in selected],color=['#D89428']*6+['#087F8C']*6)
    ax.set_xlim(0,105); ax.set_xlabel('Pooled test entity F1 (%)')
    for i,(_,d) in enumerate(selected): ax.text(d['f1']*100+.5,i,f"{d['f1']*100:.1f}",va='center',fontsize=9)
chart('types',type_results,size=(10,5.2))

def learning(fig,ax):
    for exp,label,col in [('a0_en_baseline','A0 base EN','#8AA8C7'),('a1a2a3_en','A3 base EN','#D89428'),(PREFIX+'_en_seed3','Large member 3 EN','#087F8C')]:
        d=saved(exp); h=d['history']; xs=[x['epoch']+1 for x in h]; ys=[100*x['dev_overall_f1'] for x in h]
        ax.plot(xs,ys,'o-',label=label,color=col,lw=2)
        ax.scatter([d['best_dev_epoch']],[100*d['best_dev_f1']],marker='*',s=140,color=col)
    ax.set_xticks([1,2,3,4,5]); ax.set_xlabel('Epoch'); ax.set_ylabel('Dev strict micro-F1 (%)'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.15)
chart('learning',learning)

prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
notes=[]; titles=[]
def rgb(h): return RGBColor.from_string(h)
def rect(s,x,y,w,h,fill,line=None,radius=False):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=rgb(fill); sh.line.fill.background() if not line else None
    if line: sh.line.color.rgb=rgb(line)
    return sh
def fit_font(txt,w,h,size,bold=False):
    path='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf'
    # Measure wrapping against the exact font used for the PDF rendering.
    while size>10:
        f=ImageFont.truetype(path,max(1,int(size*4)))
        nlines=0
        for para in str(txt).split('\n'):
            line=''; nlines+=1
            for word in para.split():
                candidate=(line+' '+word).strip()
                if f.getlength(candidate)>(w-.04)*72*4 and line:
                    nlines+=1; line=word
                else: line=candidate
        required=nlines*size*1.22+max(0,len(str(txt).split('\n'))-1)*4
        if required<=(h-.03)*72: break
        size-=.5
    return size

def text(s,txt,x,y,w,h,size=20,color=INK,bold=False,font='DejaVu Sans',align=None):
    size=fit_font(txt,w,h,size,bold)
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True; tf.margin_left=Inches(.02); tf.margin_right=Inches(.02); tf.margin_top=Inches(.02); tf.margin_bottom=0
    for i,line in enumerate(str(txt).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.text=line; p.font.name=font; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=rgb(color); p.space_after=Pt(4); p.line_spacing=1.1
        if align is not None: p.alignment=align
    return tb
def slide(title,section,source,note):
    s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(BG)
    rect(s,0,0,13.333,.12,TEAL); text(s,section.upper(),.52,.32,12,.3,11,TEAL,True)
    text(s,title,.52,.85,12.2,.86,30,NAVY,True)
    rect(s,.54,6.97,12.22,.012,'D5DFE9'); text(s,source,.55,7.06,11.6,.28,9,MUTED)
    text(s,f'{len(prs.slides):02}',12.35,7.05,.4,.25,10,TEAL,True)
    s.notes_slide.notes_text_frame.text=note+'\n\nEvidence / references: '+source
    notes.append(note); titles.append(title); return s
def bullets(s,items,x=.65,y=1.9,w=11.9,size=22,gap=.87):
    for i,item in enumerate(items):
        rect(s,x,y+i*gap+.12,.075,.075,TEAL)
        text(s,item,x+.22,y+i*gap,w-.25,gap-.07,size)
def card(s,title,body,x,y,w,h,color=TEAL,size=19):
    rect(s,x,y,w,h,WHITE,radius=True); rect(s,x,y,.065,h,color)
    text(s,title,x+.2,y+.17,w-.38,.58,21,color,True)
    text(s,body.replace('\n\n','\n'),x+.2,y+.87,w-.4,h-1.08,size)
def takeaway(s,txt,y=6.25):
    rect(s,.64,y,12.04,.49,NAVY,radius=True); text(s,txt,.82,y+.075,11.68,.35,16,WHITE,True)
def table(s,headers,rows,x=.65,y=1.95,w=12.02,h=3.9,widths=None,size=17):
    t=s.shapes.add_table(len(rows)+1,len(headers),Inches(x),Inches(y),Inches(w),Inches(h)).table
    if widths:
        for c,wt in zip(t.columns,widths): c.width=Inches(w*wt/sum(widths))
    for i,row in enumerate([headers]+rows):
        for j,val in enumerate(row):
            cell=t.cell(i,j); cell.text=str(val); cell.margin_left=Inches(.1); cell.margin_right=Inches(.08); cell.margin_top=Inches(.06); cell.margin_bottom=Inches(.04)
            cell.fill.solid(); cell.fill.fore_color.rgb=rgb(NAVY if i==0 else (WHITE if i%2 else 'EAF0F5'))
            for p in cell.text_frame.paragraphs:
                cell_size=fit_font(str(val),t.columns[j].width/914400-.18,h/(len(rows)+1)-.1,size,i==0)
                p.font.size=Pt(cell_size); p.font.name='DejaVu Sans'; p.font.color.rgb=rgb(WHITE if i==0 else INK); p.font.bold=(i==0); p.space_after=Pt(0); p.line_spacing=1.05
    return t
def picture(s,name,x=.6,y=1.85,w=8.2,h=None):
    kw={'width':Inches(w)}
    if h: kw['height']=Inches(h)
    s.shapes.add_picture(str(ASSETS/(name+'.png')),Inches(x),Inches(y),**kw)
def arrow(s,x1,y1,x2,y2):
    ln=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2)); ln.line.color.rgb=rgb(TEAL); ln.line.width=Pt(2)
    # Use an explicit arrowhead shape so the diagram survives PDF export.
    rectsh=s.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x2-.08), Inches(y2-.1), Inches(.17), Inches(.2)); rectsh.fill.solid(); rectsh.fill.fore_color.rgb=rgb(TEAL); rectsh.line.fill.background()
def flow(s,labels,y=2.2):
    n=len(labels); width=(12.0-(n-1)*.35)/n
    for i,(head,body) in enumerate(labels):
        x=.65+i*(width+.35); card(s,head,body,x,y,width,2.2,size=17)
        if i<n-1: arrow(s,x+width,y+1.1,x+width+.3,y+1.1)

# 1
s=slide('Robust Fine-grained Multilingual NER','Final project presentation • CS-685 NLP','MultiCoNER II / SemEval-2023 Task 2 • Evidence snapshot: 25 November 2026',
        'Open with the problem: deciding the exact boundaries and specific type of a name becomes difficult when text is short, multilingual, or misspelled. Our project evaluates a modular approach that adds external context, controls its quality, learns from corrupted names, and combines models. The strongest completed system uses three XLM-R-large members trained on the 12-language pool. Explain that this is a project evaluation, with micro-F1, rather than an official competition submission. Team names are taken from the user and earlier mid-project deck.')
text(s,'MultiCoNER II',.65,1.92,11,.65,39,TEAL,True)
text(s,'Retrieve context. Filter it. Learn under noise. Combine predictions.',.68,2.82,11.9,.6,25)
for x,v,label in [( .7,'12','languages'),(4.9,'33','entity types'),(9.1,'77.58','pooled test F1 (%)')]:
    text(s,v,x,3.85,3.5,.8,44,NAVY,True); text(s,label,x,4.72,3.7,.5,18,MUTED)
text(s,'Vivek • Prakul • Lakshya • Arani • Ali • Suyash',.7,5.65,11.8,.5,21,NAVY,True)

# 2
s=slide('What we tested—and what the evidence shows','Project story','Sources: saved outputs/*/pooled_test_metrics*.json; corrected files preferred',
        'Preview the argument rather than reading all the numbers. Simple retrieval made the baseline worse. Filtering and excluding self-derived training mentions recovered performance. Adding noise-aware training gave the strongest single-model base-backbone pooled result. Gated fusion was almost neutral at base size, and the logged gates for the large pooled members were near zero. The best completed system is the large pooled ensemble at 77.5752 F1. The English-only large ensemble scored 71.1448. The final system changes capacity, training configuration, and ensembling together, so it does not isolate a single invention.')
card(s,'Question','Can external knowledge improve fine-grained NER without making it fragile to noisy or misleading context?',.65,1.92,5.8,2.1)
card(s,'Evidence','Naive retrieval hurts; filtered retrieval and noise training recover gains. Large-model ensembling gives the highest recorded score.',6.65,1.92,6.03,2.1)
table(s,['System','Test scope','Micro-F1'],[['A0 base pooled','12-language pooled test','70.42'],['A3 base pooled','12-language pooled test','72.02'],['A5 large pooled ensemble','12-language pooled test','77.58']],y=4.35,h=1.65,size=18,widths=[5,5,2])
takeaway(s,'All project F1 scores use exact entity spans and types, with micro averaging.')

# 3
s=slide('The task: exact spans plus specific entity types','Problem statement','Sources: Fetahu et al. (2023) [R1, R2]; src/multiconer_ner/evaluate.py',
        'Define the input as a token sequence and the output as a BIO label at every word. A B tag begins an entity, I continues the same entity type, and O means no entity. There are 33 fine-grained types, leading to 67 BIO labels. For example Lionel Messi is an Athlete, not merely a Person. An exact match requires the correct start, end, and type. A wrong type on the right boundary creates a false positive and a false negative. The model operates on subwords internally, but the supervised and decoded positions are word aligned.')
text(s,'X = (x₁, …, xₙ)   →   Y = (y₁, …, yₙ),    yᵢ ∈ {O, B-t, I-t}',.7,1.92,11.9,.62,25,NAVY,True)
table(s,['Token','Lionel','Messi','joined','Inter','Miami'],[['Gold BIO','B-Athlete','I-Athlete','O','B-SportsGRP','I-SportsGRP']],y=3.0,h=1.3,size=17)
bullets(s,['Recognize the name, find its full boundary, and choose its fine-grained type.','Output space: 1 + 2 × 33 = 67 labels; partial matches receive no span credit.'],y=4.72,size=23,gap=.72)
text(s,'Illustrative example; it is not a saved model prediction.',.72,6.27,11.5,.35,15,MUTED)

# 4
s=slide('Why the problem matters in real applications','Motivation','Sources: MultiCoNER II task description [R1, R2]; examples below are illustrative',
        'Use these as deployment scenarios, not measured product outcomes. A search query such as dark 2017 needs a media interpretation of Dark; a catalog query must distinguish a vehicle name from a company; a noisy multilingual post can obscure a person or organization. The task matters for linking text to knowledge bases, search indexing, and downstream information extraction. Low context, uncommon names, uncased text, and spelling changes remove cues that standard NER often relies on. We evaluate these stresses through MultiCoNER II rather than claiming a deployed search or healthcare system.')
card(s,'Search & media','“dark 2017 cast”\nDark → VisualWork\nA common word can be a title.',.65,2.0,3.85,2.95)
card(s,'Catalog understanding','“tesla model 3 range”\nModel 3 → Vehicle\nBrand and product types differ.',4.74,2.0,3.85,2.95)
card(s,'Multilingual extraction','Names in short posts, multiple scripts, or typo-filled text must still resolve to the right category.',8.83,2.0,3.85,2.95)
takeaway(s,'Missing context, rare names, and spelling noise can break downstream entity linking.')

# 5
s=slide('Existing methods leave a trust problem','Related work & methodological choices','References: XLM-R [R3]; U-RaNER [R4]; PAI [R5]; BM25 [R7]',
        'XLM-R provides multilingual contextual representations learned by masked language modeling, but cannot always infer rare entity types from a short sentence. CRF adds sequence interactions, but supplies no new factual knowledge. U-RaNER and PAI motivate adding external entity information; we use a simpler cached Wikipedia/BM25 setup. Learned gating is our lightweight knowledge-fusion experiment. Our implementation is inspired by those systems, not a reproduction of their full retrieval pipelines. The design choices are tested using the project’s baseline sequence. We do not claim measured superiority over published systems because their macro-F1 metrics and resources differ.')
table(s,['Approach','Useful capability','Remaining limitation'],[['XLM-R token tagging','Shared multilingual semantics','Rare names and missing local context'],['Linear-chain CRF','Joint sequence scoring','No external facts; transitions are learned'],['Retrieval / concatenation','Additional entity descriptions','Wrong matches affect encoder states'],['Our staged approach','Filtering + noise consistency + ensemble','Coverage, cost, and weak gating remain']],h=3.55,size=19,widths=[3,4,5])
takeaway(s,'Research question: when does adding knowledge help, and how can we reduce its damage?')

# 6
s=slide('Dataset source, language coverage, and labels','Datasets','References: Fetahu et al. [R1, R2]; local dataset/multiconer2023; official task site [R6]',
        'The data is MultiCoNER II, released for SemEval-2023 Task 2 and described in the dataset paper. We use the supplied local train, dev, and labeled test files. Twelve language directories form our pooled setting. We explicitly exclude the MULTI-Multilingual directory because it is derived from the same monolingual data; including it would double count examples. Training uses train only, model selection uses dev, and the stored test labels allow local evaluation. The local dataset readme says 36 types in one paragraph, but the observed tag mapping, official taxonomy, and papers establish 33; we use the actual 67-label model mapping.')
card(s,'Source & format','MultiCoNER II • SemEval 2023 Task 2\nCoNLL token rows + BIO labels\nSentence metadata includes corruption information.',.65,1.95,5.8,2.4)
card(s,'12 languages','BN, DE, EN, ES, FA, FR, HI, IT, PT, SV, UK, ZH\nBangla to Chinese; Latin and non-Latin scripts.',6.65,1.95,6.03,2.4)
bullets(s,['33 fine types under 6 coarse groups; 67 fine BIO tags and 13 coarse BIO tags.','Use 12 monolingual directories; exclude the derived MULTI folder from pooling.'],y=4.8,size=22,gap=.78)

# 7
s=slide('The complete entity taxonomy','Dataset labels','Sources: official taxonomy [R1, R2, R6]; COARSE_GROUPS in model.py',
        'Walk through the six groups with one example each rather than reading every type. Location has four subtypes, creative work five, group seven, person seven, product five, and medical five: 33 total. The auxiliary head predicts coarse BIO tags, not independent six-way entity classes, so there are 13 outputs including O. The actual model code uses PublicCorp and PrivateCorp capitalization. Creative work and person subtypes can be hard to distinguish from context alone. The coarse head is auxiliary during training; the output remains the fine-grained sequence.')
taxonomy=[('LOC (4)','Facility, HumanSettlement, Station, OtherLOC'),('CW (5)','ArtWork, MusicalWork, Software, VisualWork, WrittenWork'),('GRP (7)','AerospaceManufacturer, CarManufacturer, MusicalGRP, ORG, PrivateCorp, PublicCorp, SportsGRP'),('PER (7)','Artist, Athlete, Cleric, Politician, Scientist, SportsManager, OtherPER'),('PROD (5)','Clothing, Drink, Food, Vehicle, OtherPROD'),('MED (5)','AnatomicalStructure, Disease, MedicalProcedure, Medication/Vaccine, Symptom')]
table(s,['Coarse group','Fine-grained types'],taxonomy,h=4.55,size=17,widths=[2,10])

# 8
s=slide('Measured split sizes from the local files','Dataset statistics','Source: presentation/dataset_statistics.csv; recomputed from non-empty token sequences',
        'These are measurements of the repository files, not rounded counts copied from the proposal. Explain the strong imbalance between the much smaller train/dev splits and the large test sets. Test size does not make a language rich in training examples; train counts are the relevant supervision resource. Do not mix the derived multilingual folder into these totals. Corrupted percentages are measured from sentence headers. The statistics script also counts tokens and training type spans for the companion evidence file.')
rows=[[l[3:],f"{counts[l]['train']['sentences']:,}",f"{counts[l]['dev']['sentences']:,}",f"{counts[l]['test']['sentences']:,}",f"{100*counts[l]['test']['corrupted']/counts[l]['test']['sentences']:.1f}%"] for l in langs]
rows.append(['TOTAL',f"{totals['train']:,}",f"{totals['dev']:,}",f"{totals['test']:,}",'8 languages noisy'])
table(s,['Language','Train','Dev','Test','Corrupted test'],rows,y=1.78,h=4.92,size=14,widths=[3,2,2,2.5,2.5])

# 9
s=slide('Data distribution shapes the evaluation','Dataset analysis','Source: local CoNLL counts; presentation/assets/distribution.png',
        'The chart shows sentence counts by language and split, excluding the derived MULTI directory. Most examples are test examples. The pooled micro metric aggregates entity counts and therefore gives more weight to languages with more test entities; it is neither the mean of language F1 values nor the official task’s macro-F1. Training uses equal-probability language sampling with replacement to balance representation, which is a separate choice from evaluation weighting. A small test set should not be described as a low-resource language without inspecting its train split.')
picture(s,'distribution',w=8.7)
testshare=100*totals['test']/sum(totals.values())
card(s,'Interpretation',f"{testshare:.1f}% of local examples are test data.\n\nTraining balances languages; pooled evaluation follows entity counts.\n\nPer-language scores remain necessary.",9.42,1.95,3.25,4.35,size=18)

# 10
sample=E['sample']
s=slide('A real noisy example from the supplied test set','Dataset example','Source: EN-English/en_test.conll; first corrupt=True example; quoted sample <25 tokens',
        'This is a real dataset record, not a generated demonstration or claimed model success. Read the corruption metadata to distinguish the observed corrupted surface form from the intended original. The BIO annotation remains attached to the token positions. Explain that the official noise can affect either context or entity tokens, while our augmentation targets entity tokens. The model still has to recover a fine-grained type and entity boundary despite the altered spelling. Full sentence and metadata are retained in evidence.json.')
# Display the dataset readme's documented example as a short excerpt if local record is long.
excerpt=' '.join(sample['tokens'])
text(s,excerpt if len(excerpt)<290 else excerpt[:285]+'…',.75,2.0,11.85,1.3,24,NAVY,True)
entity_pairs=[]
for tok,tag in zip(sample['tokens'],sample['tags']):
    if tag.startswith('B-'): entity_pairs.append([tok,tag[2:]])
    elif tag.startswith('I-') and entity_pairs: entity_pairs[-1][0]+=' '+tok
table(s,['Observed entity span','Gold fine type'],entity_pairs,y=3.55,h=2.35,size=18,widths=[5,7])
text(s,sample['metadata'][:210],.75,6.35,11.85,.42,12,MUTED)

# 11
s=slide('Preprocessing preserves word-level supervision','Data pipeline','Source: data.py: stream_conll, repair_bio_tags, NERDataset._encode_one, collator',
        'Parse sentence headers and token rows, then repair invalid I transitions to B at the beginning of an entity. Build the label map from training tags. Fast tokenizer word IDs align the first subword of each word with its gold tag; continuation subwords, special tokens, and all retrieved-context tokens use ignore index minus 100. Compact only the labeled word positions for CRF training and inference. Dynamic padding is done separately for clean and noisy views. If the maximum sequence length is exceeded, context is shortened first. A sentence that itself exceeds the budget can still be truncated; preserving context does not solve arbitrary long inputs.')
flow(s,[('Parse & repair','CoNLL → sentence\nInvalid I-type → B-type'),('Retrieve & tokenize','Context prefix + sentence\nSentence budget first'),('Align labels','First subword only\nOther positions: −100'),('Pad & compact','Dynamic batch padding\nWord positions → CRF')])
takeaway(s,f"Training data contains {E['bio_repairs_train']:,} I-tag transitions requiring BIO repair (measured).")

# 12
s=slide('Class imbalance and KB coverage constrain learning','Dataset & knowledge analysis','Sources: train BIO span counts; kb_index/entries.json; build_kb.py',
        'The chart uses B-tag counts from the training files as entity-span frequencies. It contrasts the eight most common types and six least common types, rather than displaying all 33 on an unreadable axis. There are 168139 KB entries; 41601 have description equal to title, a title-only fallback, so non-empty descriptions are not evidence of substantive information. Entries are created from training mentions and Wikipedia introductory text. The saved qids use wiki-prefixed identifiers, not a complete Wikidata graph. Coverage differs by language, and rare or unseen names may retrieve weak lexical matches.')
picture(s,'class_distribution',w=8.25)
card(s,'Measured KB',f"{E['kb']['entries']:,} cached entries\n\n41,601 title-only descriptions (24.7%).\n\nTraining-mention inventory; Wikipedia intro extracts.\n\nA full Wikidata graph is not implemented.",9.0,1.95,3.68,4.45,size=18)

# 13
s=slide('Experiments: add components in stages','Methodology overview','Sources: run_all.sh, run_a2.sh, run_a3.sh, run_a4.sh, run_a5.sh; saved configs',
        'Explain the experiment ladder and its limits. A0 is the shared encoder and CRF baseline. A1 prepends raw retrieved text. A2 changes both relevance filtering and training retrieval to exclude self-derived evidence, so its gain cannot be attributed to filtering alone. A3 bundles synthetic corruption, dual-view training, coarse supervision and extra token CE. A4 adds token-specific gated attention. A5 combines separately trained compatible models. The base runs supply the primary stage comparison. Large-model runs are a later capacity-and-ensemble extension; they should not be silently inserted into the same one-component ablation.')
table(s,['Stage','Added behavior','Why test it?'],[['A0','XLM-R + token classifier + CRF','Establish a multilingual baseline'],['A1','BM25 context prefix','Supply missing entity information'],['A2','Score filter + five-fold training retrieval','Reduce irrelevant / self-derived context'],['A3','Noisy view + KL + coarse head + token CE','Reduce spelling sensitivity'],['A4','Token attention + scalar fusion gate','Learn selective use of context'],['A5','Average emissions and CRF parameters','Combine diverse model errors']],h=4.4,size=18,widths=[1,6,5])

# 14
s=slide('Architecture: retrieval to structured predictions','Methodology • architecture diagram','Sources: pipeline.py, retriever.py, data.py, model.py, ensemble.py',
        'Follow the arrows. The sentence queries a language-specific BM25 index, which yields a filtered and length-limited prefix. Prefix and sentence enter the same XLM-R encoder. At A4, each sentence token attends over context positions and mixes the resulting knowledge vector with its encoder state. The fine classifier produces 67 emissions and the CRF decodes a word-level sequence. The coarse head exists for auxiliary supervision. In A3, a noisy copy is encoded with shared parameters and compared to the clean view. At A5, compatible members contribute emissions and CRF scores before one Viterbi decode. The gate acts after the encoder, so the sentence states already contain context influence.')
flow(s,[('Sentence','Original words\nLanguage identity'),('BM25 + A2','Cached Wikipedia\nFilter + fold exclusion'),('XLM-R','[KB prefix; sentence]\nShared self-attention'),('A4 fusion','Context attention\nPer-token scalar gate'),('Fine + CRF','67 emissions\nWord-level BIO spans')],y=2.02)
card(s,'Training branch','Clean view ↔ noisy view: shared weights, fine losses, coarse supervision, and detached-clean KL consistency.',.8,4.7,7.6,1.34,size=16)
card(s,'Ensemble branch','Average member emissions + CRF scores; decode once.',8.65,4.7,3.85,1.34,size=16)

# 15
s=slide('How XLM-R supplies multilingual representations','Model architecture','Reference: Conneau et al. (2020) [R3]; architecture values from saved config.json',
        'XLM-R is a bidirectional transformer pretrained with masked language modeling over 100 languages. Its shared subword vocabulary and parameters allow multilingual representations. Every layer uses multi-head self-attention, residual connections, layer normalization, and a feed-forward block. Attention weights are softmax of scaled query-key similarity; values are aggregated accordingly. Base uses 12 layers, hidden size 768 and 12 attention heads; large uses 24 layers, hidden size 1024 and 16 heads, confirmed in saved configs. The fusion attention is a separate eight-head module. We fine-tune the encoder rather than freezing it and replace the downstream task head with dropout, a 67-way classifier, and CRF.')
table(s,['Backbone','Layers','Hidden size','Self-attention heads','Saved vocabulary'],[['XLM-R-base','12','768','12','250,002'],['XLM-R-large','24','1,024','16','250,002']],h=1.55,size=20,widths=[3,1.5,2,3,2.5])
text(s,'Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V',.8,4.03,11.6,.6,29,NAVY,True)
bullets(s,['Shared multilingual subwords → contextual states → dropout(0.1) → 67 label emissions.','Full fine-tuning; auxiliary coarse head has 13 BIO outputs.'],y=5.02,gap=.7,size=22)

# 16
s=slide('A1 retrieval: a cached, lexical knowledge source','Retrieval formulation','Sources: scripts/build_kb.py; kb.py:_SparseBM25; Robertson & Zaragoza [R7]',
        'Build the inventory only from training entity mention strings, fetch Wikipedia intro extracts, and retain title fallback when no extract is available. The saved index has 168139 entries, and inference reuses it offline. Search is per language and based on lowercase whitespace tokens, including character-separated Chinese handling in the context/data preparation. BM25 rewards query-document token overlap with inverse document frequency, term-frequency saturation, and length normalization. The implementation uses k1 1.5 and b 0.75 and floors negative IDF values using epsilon times mean IDF. This is lexical retrieval, not dense search, fuzzy entity linking, or a cross-encoder reranker.')
text(s,'BM25(q,d) = Σₜ∈q IDF(t) · f(t,d)(k₁+1) /',.8,2.0,11.8,.6,27,NAVY,True)
text(s,'                           [f(t,d) + k₁(1−b+b·|d|/avgdl)]',.8,2.68,11.8,.55,25,NAVY,True)
table(s,['Parameter / step','Implemented value'],[['BM25 saturation / length normalization','k₁ = 1.5; b = 0.75'],['Candidate retrieval','Top 5 within the matching language'],['Context formatting','[KB] title: description; prefix before sentence'],['Budget','At most 3 accepted entries; context budget 64 tokens']],y=3.65,h=2.45,size=18,widths=[5,7])
text(s,'No dense retrieval, fuzzy matching, or full Wikidata graph is used in the completed implementation.',.8,6.35,11.7,.35,15,MUTED)

# 17
s=slide('A2: filter irrelevant hits and prevent self-lookup','Context control','Sources: retriever.py: attach_context_kfold, filter_by_score; data.py',
        'Because the KB inventory is created from labeled training mentions, ordinary training retrieval can return a sentence’s own answer. The code assigns sentences to five random folds and allows a title only if its mention also appears outside that sentence’s fold. A mention shared across folds remains allowed, so this controls direct self-lookup rather than guaranteeing all kinds of train-test independence. Dev and test query the full training-derived index. After retrieval, require BM25 score at least 1.0, keep at most three entries, and skip the prefix entirely if no candidate qualifies. A2 adds both the filter and this fold restriction; its improvement is a bundled comparison.')
flow(s,[('Assign folds','Training sentences\nRandom 5-fold IDs'),('Restrict inventory','For fold f: mentions\nseen outside f'),('Score & filter','BM25 ≥ 1.0\nAt most 3 entries'),('Inject or skip','Prefix up to budget\nNo good hit → sentence')],y=2.1)
bullets(s,['Dev/test use only the frozen, training-derived KB; no gold test mention lookup.','A2 combines two interventions; separate filter-only and fold-only runs are still needed.'],y=5.0,gap=.72,size=21)

# 18
s=slide('A3: learn consistent labels for clean and noisy names','Noise-aware training','Sources: data.py: NoiseAugmenter; trainer.py: _a3_forward and _aligned_word_logits',
        'For each entity token independently, corrupt it with probability 0.3 by replacing a character, swapping adjacent characters, dropping one, or inserting one. Latin substitutions use keyboard neighbors; non-Latin substitutions draw from characters of the same script seen in training. Chinese single-character tokens use substitution. The labels and word order remain unchanged. Clean and noisy views share model parameters but can have different subword lengths and padding. We align their first-subword emissions by word order before computing KL. The clean target distribution is detached from gradients, while both views also receive supervised losses. Synthetic corruption of entity tokens approximates only part of the test perturbations, which also affect context.')
card(s,'Clean input','“lionel messi joined inter miami”\nShared encoder + heads → pᶜ\nFine / coarse / token CE losses',.75,2.05,5.65,2.55)
card(s,'Noisy input','“lionel messsi joined inter miami”\nSame weights → pⁿ\nSame gold BIO supervision',6.68,2.05,5.88,2.55)
text(s,'Word-aligned consistency:   stop-gradient(pᶜ)  →  KL(pᶜ ∥ pⁿ)',.85,5.08,11.7,.65,25,NAVY,True)
takeaway(s,'Noise rate is per entity token; it does not mean 30% of training sentences are corrupted.')

# 19
s=slide('A4: token-specific attention with a learned gate','Gated fusion formulation','Source: model.py:_GatedFusion; eight-head attention; gate MLP hidden size 256',
        'Context-attended knowledge k_t is computed using a separate eight-head attention module: queries are encoder states, while keys and values are restricted to context positions. A small MLP receives the concatenation of the sentence state and knowledge state, applies ReLU and sigmoid, and outputs a scalar gate for each token. The gate combines the two vectors. Its output bias starts at minus three, corresponding roughly to sigmoid minus three, 0.047, before input-dependent activations. Without context, the original state is retained. The decisive limitation is architectural: h_t was already produced by self-attention over prefix and sentence. Closing the post-encoder gate cannot restore a context-free representation.')
text(s,'kₜ = MultiHeadAttention(hₜ, Hcontext, Hcontext)',.85,2.0,11.6,.65,27,NAVY,True)
text(s,'gₜ = σ(W₂ ReLU(W₁[hₜ ; kₜ] + b₁) + b₂)',.85,2.9,11.6,.65,27,NAVY,True)
text(s,'zₜ = gₜ kₜ + (1 − gₜ) hₜ',.85,3.8,11.6,.65,29,TEAL,True)
bullets(s,['gₜ is one scalar per token; fusion attention uses 8 heads.','Bias b₂ starts at −3.0; gate MLP hidden size = 256.'],y=4.85,gap=.64,size=21)
takeaway(s,'A closed gate still leaves context influence inside the XLM-R sentence representation.')

# 20
s=slide('Structured sequence prediction with a CRF','Mathematical formulation • fine labels','Sources: model.py:_CRF and _compact; Lafferty et al. [R8]',
        'The classifier produces an emission score E_i,k for label k at word i. The CRF adds transition scores between adjacent labels and start/end scores, obtaining a score for a complete tag path. Normalizing over every possible path gives the conditional probability. Training minimizes negative log likelihood; a forward dynamic program computes the log partition, and Viterbi finds the highest-scoring sequence at inference. The CRF sees only first-subword word positions, not prefix or padding positions. A learned transition model encourages plausible BIO sequences, but this implementation does not impose hard illegal-transition masks. Avoid claiming that any unconstrained CRF necessarily guarantees a valid BIO path.')
text(s,'S(X,Y) = Astart,y₁ + Σᵢ Eᵢ,yᵢ + Σᵢ₌₂ Aᵧᵢ₋₁,ᵧᵢ + Aᵧₙ,end',.75,1.95,11.9,.7,25,NAVY,True)
text(s,'p(Y|X) = exp S(X,Y) / ΣY′ exp S(X,Y′)',.75,3.0,11.9,.65,28,NAVY,True)
text(s,'Lfine = −log p(Ygold|X)       Ŷ = argmaxY S(X,Y)',.75,4.03,11.9,.65,27,TEAL,True)
bullets(s,['Forward algorithm for normalization; Viterbi for decoding; complexity O(nK²).','Learned transitions encourage consistency; hard BIO constraints are not implemented.'],y=5.18,gap=.65,size=20)

# 21
s=slide('The implemented multi-view training objective','Mathematical formulation • A3 loss','Source: trainer.py:_a3_forward, _train_epoch; model.py loss terms',
        'For each view, the loss is the fine CRF negative log likelihood plus 0.5 times coarse cross entropy and 0.3 times extra fine token cross entropy. Add the losses for the clean and noisy views, then add KL of detached clean softmax against noisy softmax, with weight 1.0. PyTorch log-target KL is called with noisy log probabilities as its input and detached clean log probabilities as the target, so the direction is clean to noisy. The distributions are 67-way emission distributions, not CRF sequence marginals. Batchmean divides by the number of aligned word positions because the logits have been flattened to word rows. The misleading historical loss name no_context actually means additional CE on sentence words; retrieved context remains in the encoder input.')
text(s,'Lview(v) = LCRF(v) + 0.5 Lcoarse-CE(v) + 0.3 Ltoken-CE(v)',.75,1.95,11.9,.65,24,NAVY,True)
text(s,'Ltotal = Lview(clean) + Lview(noisy) + 1.0 LKL',.75,2.95,11.9,.65,27,TEAL,True)
text(s,'LKL = (1/M) Σᵢ Σₖ pᶜᵢₖ log[pᶜᵢₖ / pⁿᵢₖ]',.75,3.95,11.9,.65,27,NAVY,True)
bullets(s,['pᶜ = softmax(clean emissions), detached; pⁿ = softmax(noisy emissions).','M = aligned sentence words; coarse BIO head = 13 classes; fine head = 67.'],y=4.98,gap=.68,size=20)
takeaway(s,'The extra token CE is context-conditioned; it is not a separate pass without context.')

# 22
s=slide('Optimization and training controls','Mathematical formulation • optimization','Sources: trainer.py optimizer/scheduler; saved pipeline_config.json; AdamW [R9]',
        'We fine-tune with AdamW, which uses adaptive first and second moments and decoupled weight decay. Explain that warmup reduces abrupt early updates to the pretrained encoder and the subsequent linear decay reduces the step size toward the end. The peak learning rate is 3e-5 for most runs and 2e-5 for member 3. Gradient norm clipping is 1.0, decay 0.01, warmup ratio 0.1. Fusion-only learning rate multipliers can be 1 or 5. Mixed precision is bf16 on CUDA even though the configuration field is named fp16. Checkpoint selection uses dev F1; patience counts epochs without improvement. These settings are empirical choices rather than demonstrated optimal values.')
text(s,'θₜ₊₁ = θₜ − ηₜ [m̂ₜ / (√v̂ₜ + ε) + λwd θₜ]',.75,1.95,11.9,.65,28,NAVY,True)
table(s,['Control','Setting','Purpose'],[['AdamW peak LR','3×10⁻⁵; member 3: 2×10⁻⁵','Fine-tune pretrained weights'],['Schedule','10% linear warmup, then linear decay','Control early and late updates'],['Regularization','Weight decay 0.01; dropout 0.1','Reduce overfitting'],['Stability / selection','Clip norm 1.0; dev F1; patience 3 epochs','Stable updates and checkpoint choice'],['Precision','bf16 AMP for most later runs','Lower GPU memory / compute cost']],y=3.05,h=3.05,size=17,widths=[3,4.5,4.5])

# 23
s=slide('Evaluation: exact entities, micro averaging','Experimental setup • metrics','Sources: evaluate.py; seqeval strict IOB2; official leaderboard [R6]',
        'Define TP as predicted spans with exactly correct boundary and type, FP as unmatched predicted spans, and FN as unmatched gold spans. Precision is TP divided by TP plus FP; recall is TP divided by TP plus FN; F1 is their harmonic mean. Pooling first sums counts over languages and entity types. It is not token accuracy, a simple average over languages, or official macro-F1. The official competition ranks systems with macro-F1 across types; therefore published leaderboard numbers cannot be directly compared with our micro-F1 results. The local saved reports contain per-type scores, allowing a separate macro computation in future, but a fair official-track comparison would also need the same evaluation subset and protocol.')
text(s,'Precision = TP/(TP+FP)       Recall = TP/(TP+FN)',.8,2.0,11.7,.6,28,NAVY,True)
text(s,'F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN)',.8,3.0,11.7,.6,29,TEAL,True)
card(s,'Project metric','seqeval strict IOB2\nExact boundaries + fine type\nMicro aggregation over entity counts',.75,4.1,5.72,1.86,size=18)
card(s,'Comparison rule','Compare like-for-like saved project runs.\nOfficial leaderboard macro-F1 requires a separate evaluation.',6.75,4.1,5.82,1.86,color=GOLD,size=18)

# 24
s=slide('Training configuration: base and large tracks','Experimental setup • reproducibility','Sources: saved pipeline_config.json; run_a5.sh; logs/run_a5_large_latest/resume_multi.sh',
        'The experiments run with PyTorch and Hugging Face Transformers, using a 24 GB RTX A5000 according to the launch logs and project notes. Base members use batch 16 and large members batch 4; large validation batches are 16. Five epochs and maximum sequence length 256 are common, and no gradient accumulation is configured. Retrieval settings are shared for compatible ensemble members. Multilingual language sampling selects a language uniformly then a sentence within it, with replacement. Every member is selected by its own dev F1; the ensemble uses equal weights. Different seeds are not the only diversity source: member 3 also changes LR and noise rate, and members 2/3 increase fusion LR.')
table(s,['Setting','Base stage comparison','Large ensemble members'],[['Encoder','XLM-R-base','XLM-R-large'],['Train / eval batch','16 / 32–128 (run-specific)','4 / 16'],['Epochs / sequence limit','5 / 256 subwords','5 / 256 subwords'],['Retrieval for A2+','Top 5, threshold 1.0, cap 3, 5 folds','Same settings'],['Noise / coarse / fusion','Stage-dependent; A4 adds fusion','All enabled; noise 0.3 / 0.3 / 0.2'],['Sampling / seed','Uniform language sampling; usually 42','Seeds 42, 123, 2026']],h=4.25,size=18,widths=[3.5,4.25,4.25])
text(s,'Platform: PyTorch + Transformers • RTX A5000 24 GB • logged configs, checkpoints, and predictions.',.75,6.45,11.9,.35,15,MUTED)

# 25
s=slide('Base-backbone results: retrieval needs control','Results • comparable stage table','Sources: verified_results.csv; A1/A2 pooled use *_rescored.json for corrected Chinese evaluation',
        'Read the trends rather than each cell. Naive retrieval drops English-only F1 from 62.81 to 58.13 and pooled F1 from 70.42 to 65.08. A2 brings English to 63.16 and pooled to 70.94. A3 reaches 64.09 and 72.02. A4 slightly improves English to 64.35 but yields 72.01 pooled, effectively flat or a tiny decrease. The base English ensemble reaches 65.33; a base pooled A5 metric file is absent. The pooled-trained English column isolates evaluation on English while retaining multilingual training. Corrected pooled A1/A2 files must be used because earlier Chinese evaluation was incomplete. These are observed differences without uncertainty estimates.')
rows=[]
for st,en,multi in base:
    rows.append([st,f"{metric(en)['f1']:.2f}",f"{metric(multi,'EN-English')['f1']:.2f}",f"{metric(multi)['f1']:.2f}"])
rows.append(['A5 base ensemble',f"{metric('ens_a5_ensemble')['f1']:.2f}",'Not available','Not available'])
table(s,['Stage','EN-only → EN','Pooled → EN','Pooled → 12 languages'],rows,h=3.75,size=19,widths=[3,3,3,3.8])
takeaway(s,'A3 beats A0 by +1.61 pooled F1 points; A4 adds −0.02 points after rounding.')

# 26
s=slide('Interpretation: filtering recovers a retrieval deficit','Results • analysis','Sources: base stage test metrics; implementation inspected in retriever.py and trainer.py',
        'The A1 drop is consistent with irrelevant context, training self-lookup, and train-test retrieval mismatch. The data do not establish which cause dominates. A2 changes filtering and folds together and recovers 5.86 pooled points over A1, finishing 0.52 above A0. A3 adds 1.08 pooled points over A2. A4 changes pooled performance by about minus 0.015 points, which rounds to minus 0.02. Do not present this as a significant decline or a successful fusion gain without replicated controlled runs. The chart compares two evaluation regimes; different test populations mean the vertical distance between the curves is not itself a multilingual-transfer estimate.')
picture(s,'ablation',w=8.6)
card(s,'What the chart supports','A1: retrieval can hurt.\n\nA2: bundled controls recover it.\n\nA3: noise-aware objective improves F1.\n\nA4: no material pooled gain.',9.3,1.95,3.38,4.35,size=18)

# 27
s=slide('Multilingual training helps English in this project','Results • transfer comparison','Sources: English test_metrics.json from EN-only and pooled runs',
        'Here the test set is held fixed: all entries are English test F1. This is the appropriate comparison for the multilingual-training effect within a stage. A0 rises from 62.81 with English-only training to 67.16 with pooled training. A3 rises from 64.09 to 68.77. The large English-only ensemble scores 71.14, while the pooled-trained large ensemble scores 74.74 on English, a gain of 3.59 points. The latter systems share a broad design but are separate training runs, so attribute the difference to the training regime as an observed association rather than a proof that every language transfers positively. Pooled models also train on a larger total corpus and perform more updates.')
rows=[]
for label,en,multi in [('A0 base','a0_en_baseline','multiconer_ner'),('A3 base','a1a2a3_en','a1a2a3_multi'),('A4 base','a1a2a3a4_en','a1a2a3a4_multi'),('A5 large ensemble',ENFINAL,FINAL)]:
    a=metric(en,'EN-English')['f1']; b=metric(multi,'EN-English')['f1']; rows.append([label,f'{a:.2f}',f'{b:.2f}',f'+{b-a:.2f}'])
table(s,['System','EN-only training','Pooled training','Δ English F1'],rows,h=3.1,size=20,widths=[4,3,3,2])
takeaway(s,'All cells use the same English test set; pooled training also supplies more total data and updates.')

# 28
s=slide('A5: combine emissions and structured scores','Ensemble formulation','Source: ensemble.py; ensemble_summary.json for completed large EN and pooled ensembles',
        'For member m, retain its emissions and all CRF start, transition, and end scores. Normalize member weights to sum to one, then average each score tensor. Decode once using the averaged CRF. This corresponds to averaging complete path scores, not voting over decoded tags or averaging normalized CRF sequence probabilities. The implementation checks label IDs, tokenizer behavior, retrieval and tokenization settings, and CRF mode to prevent misaligned averaging. Equal weights are used here. It is inference-only after the three members have been trained. Since members are separate full encoders, deployment costs more computation and storage than one model; no throughput benchmark is recorded.')
text(s,'Ēᵢₖ = Σₘ wₘ Eᵐᵢₖ       Ā = Σₘ wₘ Aᵐ       Σₘ wₘ = 1',.75,2.0,11.9,.65,26,NAVY,True)
text(s,'Ŷ = Viterbi(Ē, Āstart, Ātransition, Āend)',.75,3.0,11.9,.65,29,TEAL,True)
flow(s,[('Member 1','Seed 42\nLR 3e−5; noise 0.3'),('Member 2','Seed 123\nLR 3e−5; noise 0.3'),('Member 3','Seed 2026\nLR 2e−5; noise 0.2'),('Average & decode','Equal weights 1/3\nFusion LR ×1 / ×5 / ×5')],y=4.05)

# 29
s=slide('Large-model results: the ensemble improves both tracks','Results • capacity and ensemble extension','Sources: completed large member metrics, training_state.json, pooled_dev_metrics.json',
        'Separate the English-only and multilingual experiments. Each has three A4-style large members, but they are distinct checkpoints trained on different data scopes. The pooled ensemble is 77.58 test F1 and the English-only ensemble 71.14. The best pooled member is member 3 at 75.83, making the ensemble gain 1.75 points. The strongest English member is also member 3 at 69.14, with a 2.00-point ensemble gain. The ensemble dev scores are 78.98 pooled and 73.23 English. XLM-R-large A0 English scored 68.14, providing an additional within-capacity reference. There is no standalone large pooled A0 run, so we cannot isolate the pooled capacity effect.')
rows=[]
for i in [1,2,3]:
    rows.append([f'Member {i}',f"{100*saved(PREFIX+f'_en_seed{i}')['best_dev_f1']:.2f}",f"{metric(PREFIX+f'_en_seed{i}')['f1']:.2f}",f"{100*saved(PREFIX+f'_multi_seed{i}')['best_dev_f1']:.2f}",f"{metric(PREFIX+f'_multi_seed{i}')['f1']:.2f}"])
rows.append(['Ensemble','73.23',f"{metric(ENFINAL)['f1']:.2f}",'78.98',f"{metric(FINAL)['f1']:.2f}"])
table(s,['Large system','EN dev','EN test','Pooled dev','Pooled test'],rows,h=3.1,size=20,widths=[3.2,2.2,2.2,2.2,2.2])
takeaway(s,'Gain over best member: +2.00 English-only points; +1.75 pooled points. No large pooled A0 is saved.')

# 30
s=slide('Final multilingual system: uneven gains by language','Results • per-language test F1','Sources: final large pooled ensemble and A0 pooled per-language test_metrics.json',
        'This is a comparison between the base pooled A0 and the full large pooled ensemble, not an isolated component ablation. The strongest final languages are Hindi and Bangla, while Chinese and Farsi remain lowest in the final absolute scores. Report the exact values from the chart and distinguish absolute difficulty from improvement. Language differences could reflect supervision, lexical coverage, script and tokenization, and corruption, but these factors are not disentangled. A single pooled score hides these differences. The complete 12-language result table is supplied in verified_results.csv, and the per-language macro average is not used as the pooled result.')
picture(s,'languages',w=9.2)
best=sorted([(l,metric(FINAL,l)['f1']) for l in langs],key=lambda x:x[1])
card(s,'Range',f"Highest: {best[-1][0][3:]} {best[-1][1]:.2f}\nLowest: {best[0][0][3:]} {best[0][1]:.2f}\n\nPooled: 77.58\n\nCapacity + training + ensemble all change here.",9.9,1.95,2.78,4.35,size=17)

# 31
s=slide('Which fine-grained types remain difficult?','Results • entity-type analysis','Source: final large pooled ensemble / pooled_test_metrics.json / by_type',
        'This chart shows the six lowest and six highest final pooled type F1 values, selected directly from the saved report. Use the type names on the slide to explain the pattern without generalizing beyond the data. Some rare or semantically adjacent classes remain difficult even with a larger model. Type support varies, so a low-frequency class has less influence on pooled micro-F1 and may have greater variance. The complete per-type metrics and support counts are in the original saved metrics. A per-type ranking describes observed error concentration but does not establish why a class is difficult.')
picture(s,'types',w=8.75)
lo=sorted(types.items(),key=lambda x:x[1]['f1'])[:3]
body='Lowest-type support:\n'+'\n'.join(f"{name}: {d['support']:,}" for name,d in lo)+'\n\nMicro-F1 weights frequent entities more heavily.'
card(s,'Read F1 with support',body,9.45,1.95,3.23,4.35,size=17)

# 32
s=slide('Noise still creates a measurable English gap','Results • clean versus corrupted subset','Source: recomputed exact-span counts; final pooled model on EN test; corruption headers joined in order',
        'This new analysis joins each saved English prediction to the corresponding original test sentence and asserts exact token alignment. It computes strict span counts using the stored gold labels and verifies that combining the two subsets reproduces the saved English micro-F1 exactly. Corrupted means the sentence header says corrupt=True; it can involve entity tokens or context tokens. The subset comparison is observational: clean and corrupted examples are different sentence populations, not paired original-versus-noisy copies. Therefore the gap shows remaining noise-associated difficulty but not the causal benefit of A3. Isolating A3 robustness would require the same subset analysis on A2 and A3 under matched conditions.')
rows=[]
for key,label in [('clean','No corruption header'),('corrupted','corrupt=True')]:
    c=E['english_final_subsets'][key]; rows.append([label,f"{c['sentences']:,}",f"{c['precision']:.2f}",f"{c['recall']:.2f}",f"{c['f1']:.2f}"])
table(s,['English subset','Sentences','Precision','Recall','F1'],rows,h=2.05,size=20,widths=[4,2.3,2,2,1.7])
gap=E['english_final_subsets']['clean']['f1']-E['english_final_subsets']['corrupted']['f1']
card(s,'What we can conclude',f"Clean–corrupted F1 gap: {gap:.2f} points.\nSubsets recombine to the saved English F1 of {metric(FINAL,'EN-English')['f1']:.2f}.\nThis measures remaining difficulty, not an isolated augmentation effect.",.75,4.55,11.85,1.55,size=20)

def format_entities(ex,field):
    return '; '.join(' '.join(ex['tokens'][a:b])+' → '+t for a,b,t in ex[field]) or '(no entity predicted)'

# 33
s=slide('Qualitative result: a verified correct prediction','Results • representative example','Source: final large pooled ensemble / EN-English/test_predictions.json; example index in evidence.json',
        'This is a real saved model prediction selected for readability, with exact token alignment to the labeled test file. State the full sentence and explain which lexical or contextual cues might help the model, but do not claim that retrieval caused this success without an intervention. The gold entity list and predicted entity list match exactly. This is one representative success rather than a random-sample estimate of typical behavior. Its zero-based sentence index and metadata are recorded in evidence.json so the example can be checked.')
ex=E['examples']['correct'][0]
text(s,'“'+' '.join(ex['tokens'])+'”',.78,1.95,11.8,1.16,25,NAVY,True)
card(s,'Gold spans',format_entities(ex,'gold'),.75,3.45,5.7,1.8,size=20)
card(s,'Predicted spans',format_entities(ex,'predicted'),6.75,3.45,5.8,1.8,size=20)
takeaway(s,f"Exact match on all entity spans and types • English test sentence index {ex['index']} (zero-based).")

# 34
s=slide('Failure cases: right boundary, wrong type; missed name','Results • qualitative error analysis','Source: actual saved final large pooled English predictions; examples selected for readability',
        'The first case has at least one gold and predicted span with identical boundaries but different fine-grained labels. Explain why this is simultaneously an FP and FN in the strict entity metric. The second case has one or more gold entities but no predicted entity, showing a recall failure. Do not infer that the name was unseen in training without checking its inventory. These examples are actual saved outputs with indexes in evidence.json; explanations such as semantic ambiguity or insufficient context are hypotheses. The example selection is deliberate for clarity and is not a balanced or random error audit.')
for y,cat,head in [(1.92,'wrong_type','Type confusion'),(4.15,'missed','Missed entity')]:
    ex=E['examples'][cat][0]
    rect(s,.7,y,11.95,2.04,WHITE,radius=True)
    text(s,head+f" • sentence {ex['index']}",.9,y+.1,11.4,.36,18,RED,True)
    text(s,' '.join(ex['tokens']),.9,y+.53,11.4,.55,18,NAVY)
    text(s,'Gold: '+format_entities(ex,'gold')+'\nPredicted: '+format_entities(ex,'predicted'),.9,y+1.08,11.4,.86,16)

# 35
s=slide('Gate diagnostics challenge the intended mechanism','Analysis • what did not work','Sources: large pooled member training_state.json histories; A3/A4 base test metrics',
        'The architecture was intended to selectively trust context, but the logs do not support a strong learned-gating story. All three large pooled members log extremely small gate means and all observed gate-closed fractions equal one near the later recorded epochs. The base pooled A4 score is effectively equal to A3. We should therefore emphasize that performance gains came from the overall system and ensemble rather than asserting successful selective fusion. The precise causal contribution of the gate needs a controlled no-fusion large run. A gate near zero still leaves retrieved context in the encoder state, because the prefix was processed before gating. The earlier missing coarse-head checkpoint files are also a reproducibility limitation of the historical A3/A4 outputs, discussed later.')
rows=[]
for i in [1,2,3]:
    d=saved(PREFIX+f'_multi_seed{i}'); h=d['history'][-1]
    rows.append([f'Member {i}',f"{h['epoch']+1}",f"{h.get('gate_mean',0):.2e}",f"{100*h.get('gate_closed_fraction',0):.1f}%"])
table(s,['Large pooled model','Last logged history epoch','Mean gate','g < 0.01'],rows,h=2.4,size=20,widths=[3.2,3.5,2.8,2.5])
bullets(s,['A4 base pooled F1: 72.01 versus A3: 72.02; no demonstrated improvement.','Post-encoder gating cannot undo context already mixed through self-attention.'],y=4.9,gap=.7,size=22)

# 36
s=slide('Learning curves: checkpoint selection matters','Analysis • training dynamics','Source: saved per-epoch history + selected best_dev_f1; stars mark selected best checkpoint',
        'The chart uses historical epoch-end dev F1 for the English baseline, English A3, and large English member 3. Stars indicate each saved best dev checkpoint, which may come from an intra-epoch evaluation. Some best checkpoint state files were saved before the current epoch history entry was appended, so they contain only four completed epoch records despite selecting an epoch-five checkpoint. The star avoids inventing a missing epoch-end point. Compare the overall learning trends, but do not compare raw training losses across A0 and A3 because the composite objectives and reductions differ. Dev improvement guides selection; test F1 is reported afterward rather than used to choose a checkpoint.')
picture(s,'learning',w=8.7)
card(s,'Interpretation','Dev F1 generally improves across epochs.\n\nStars = saved best dev checkpoint.\n\nHistories can omit the final epoch-end record.\n\nRaw A0 and A3 losses have different meanings.',9.4,1.95,3.28,4.35,size=18)

# 37
s=slide('What our comparisons establish—and leave unresolved','Experimental validity & ablation limits','Sources: inspected configs, saved module files, corrected metric files, experiment inventory',
        'Be candid about the strength of the evidence. The base ladder is a useful staged comparison but not a clean factor-by-factor ablation: A2 bundles filters and folds, A3 bundles several loss and augmentation changes, and large runs change capacity, batch size and ensemble. Most baseline stages are single-seed, and the ensemble members also change hyperparameters, so they are not statistical replicates. Historical A3 and A4 checkpoints declare coarse supervision in the pipeline config but have no coarse_head.bin; the auxiliary module was not saved then. Since coarse outputs do not feed the fine decoder, the frozen fine prediction path is retained, but exact training continuation is not reproducible from those files alone. Chinese rescoring fixes an earlier evaluation issue and must be used consistently.')
bullets(s,['A2 bundles filtering + fold restriction; A3 bundles augmentation + multiple loss terms.','Large A5 also changes model size and batch size; no large pooled A0 exists.','No confidence intervals or controlled multiple-seed significance tests are recorded.','Historical A3/A4 lack saved coarse-head weights; old full-state replay is incomplete.','A1/A2 require corrected pooled files after Chinese evaluation was repaired.'],y=1.94,size=21,gap=.88)

# 38
s=slide('Conclusion: knowledge helps when its use is controlled','Conclusion','Sources: verified project results; all gains in absolute F1 percentage points',
        'Answer the research question with evidence. Naive retrieval is not reliably helpful: it loses more than five pooled F1 points. Filtering and self-lookup controls recover that deficit. Noise-aware training raises the base pooled result from 70.94 to 72.02 and gives a total 1.61-point gain over A0. Gated fusion adds no clear pooled benefit in the recorded comparison and its learned gates collapse. Scaling and ensembling achieve the strongest system result, 77.58 pooled micro-F1, 7.16 points above base pooled A0. That total gain belongs to the complete configuration, not to gating alone. The project demonstrates the importance of evaluation repair, reproducible artifacts, and analyzing failures rather than reporting only a headline score.')
card(s,'Finding 1','Unfiltered retrieval hurts.\nA1 pooled: 65.08 vs A0: 70.42.',.7,1.95,5.8,1.78,size=20)
card(s,'Finding 2','Filtered + noise-aware base model improves.\nA3 pooled: 72.02 (+1.61 vs A0).',6.75,1.95,5.8,1.78,size=20)
card(s,'Finding 3','Gating remains unresolved.\nA4 pooled: 72.01; gates near zero.',.7,4.0,5.8,1.78,color=GOLD,size=20)
card(s,'Strongest system','Large pooled ensemble: 77.58.\n+7.16 vs base pooled A0.',6.75,4.0,5.8,1.78,size=20)

# 39
s=slide('Limitations point to concrete next experiments','Limitations & future improvements','Source: implementation audit and observed errors; future work is proposed, not completed',
        'Prioritize experiments that resolve the main uncertainties. Add filter-only, fold-only, no-KL, no-coarse, and no-fusion comparisons on the same backbone with matched seeds. Evaluate official-style macro-F1 plus per-language and clean/noisy slices, and use paired sentence bootstrap intervals for matched system differences. For architecture, a separate context encoder or pre-encoder context dropout could give a true context-free fallback; late gating alone cannot do this. Retrieval could use noise-aware lexical matching or dense retrieval, but these are proposals, not completed features. Distill the ensemble only after measuring latency and memory to quantify the actual deployment tradeoff. Check corpus overlap before treating training-derived KB controls as complete leakage prevention.')
table(s,['Observed limitation','Next experiment'],[['Collapsed gate / pre-mixed context','Separate context encoder; matched no-fusion large run'],['Lexical retrieval; title-only fallback','Measure hit quality; test noise-aware or dense retrieval'],['Bundled ablations and single-seed stages','Controlled component removals + repeated seeds'],['Micro metric hides tail types / noise gaps','Macro-F1, subgroup metrics, paired bootstrap intervals'],['Three-model inference cost','Benchmark latency/memory, then test distillation']],h=3.75,size=19,widths=[5.1,6.9])
takeaway(s,'Prioritize controlled evidence and subgroup evaluation before adding more components.')

# 40–41: equally detailed contributions, clearly proposed rather than fabricated.
contributions=[
 ('Vivek','Problem framing & literature','Define the NER task, ambiguity/noise challenges, and application motivation.','Compare MultiCoNER II, XLM-R, U-RaNER and PAI; maintain source citations.','Explain research questions, baseline choices, and comparison limits.'),
 ('Prakul','Dataset & preprocessing','Audit split sizes, scripts, corruption headers, and type distributions.','Explain CoNLL parsing, BIO repair, subword alignment, masks, and sampling.','Prepare real data examples and verify train/dev/test separation.'),
 ('Lakshya','Baseline model & optimization','Explain XLM-R, the fine classifier, CRF scoring and Viterbi decoding.','Document learning rates, AdamW, warmup, clipping, precision and selection.','Review baseline configurations and demonstrate checkpoint loading.'),
 ('Arani','Knowledge retrieval & filtering','Explain training-mention KB construction, Wikipedia extraction and BM25.','Document relevance thresholds, context budget, five-fold restrictions.','Analyze retrieval failures and distinguish implemented versus planned features.'),
 ('Ali','Noise training & gated fusion','Explain corruption operations, word alignment, KL and coarse supervision.','Present attention/gate equations, initialization, and gate diagnostics.','Analyze objective semantics, collapsed gates, and checkpoint-module limits.'),
 ('Suyash','Ensembles & result analysis','Explain compatible-member checks and emission/CRF score averaging.','Audit final, per-language, type, and clean/corrupted metrics.','Prepare comparison figures, failure examples, and reproducibility evidence.'),
]
for block in range(2):
    s=slide(f'Individual contributions • {block+1}/2','Proposed equal-detail allocation • team confirmation required','Team names supplied by user; responsibilities below are a proposed allocation, not verified authorship',
            'The user requested equal detail for all six members. The repository does not establish reliable individual authorship, so these are explicitly proposed responsibilities for the team to confirm or correct before presenting. Do not claim these activities were actually completed by the named person without their confirmation. Each member receives a focus area and three comparably detailed responsibilities. Presentation ownership can follow this allocation, but every person must still understand the full problem, architecture, objective, metrics, results and limitations. If historical ownership differs, edit the assignments while preserving equal specificity.')
    for i,(name,focus,a,b,c) in enumerate(contributions[block*3:(block+1)*3]):
        x=.65+i*4.1
        card(s,name+' • '+focus,a+'\n\n'+b+'\n\n'+c,x,1.95,3.84,4.25,size=17)
    takeaway(s,'Shared responsibility: every member explains the entire model, loss, metrics, results, and limitations.')

# 42
s=slide('Prepare to defend the technical choices','Discussion • all team members','Source: implementation and results audit; detailed answers in Presenter_Guide.txt',
        'Use these as viva prompts. Why retrieval: short inputs lack entity-type facts. Why BM25: simple cached lexical baseline, with limited typo resilience. Why CRF: learn sequence transitions and decode jointly, while hard BIO validity is not enforced. Why KL: encourage stable local label distributions under spelling changes; it is not a CRF distribution KL. Why does A1 hurt: several plausible causes, but no isolated causal test. Did the gate work: not convincingly in the recorded evidence. Why ensemble: complementary score patterns help, but we have not measured deployment efficiency. Is 77.58 comparable with the official leaderboard: no, the project uses micro-F1 and a different pooling protocol. Every member should be able to answer these questions regardless of assigned presentation section.')
bullets(s,['Why can extra context make NER worse? How do filtering and folds address it?','What is the exact KL direction, and which branch receives its gradient?','Why does g ≈ 0 fail to create a context-free fallback?','Why average CRF parameters as well as token emissions?','Why is our 77.58 micro-F1 not comparable to leaderboard macro-F1?'],y=2.0,size=22,gap=.88)

refs=[
 ('R1','Fetahu et al. (2023). SemEval-2023 Task 2: Fine-grained Multilingual Named Entity Recognition (MultiCoNER 2).','https://aclanthology.org/2023.semeval-1.310/'),
 ('R2','Fetahu et al. (2023). MultiCoNER v2: a Large Multilingual Dataset for Fine-grained and Noisy Named Entity Recognition.','https://aclanthology.org/2023.findings-emnlp.134/'),
 ('R3','Conneau et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL.','https://aclanthology.org/2020.acl-main.747/'),
 ('R4','Tan et al. (2023). DAMO-NLP at SemEval-2023 Task 2: A Unified Retrieval-augmented System for Multilingual NER.','https://aclanthology.org/2023.semeval-1.277/'),
 ('R5','Ma et al. (2023). PAI at SemEval-2023 Task 2: A Universal System for NER with External Entity Information.','https://aclanthology.org/2023.semeval-1.102/'),
 ('R6','MultiCoNER II task organizers. Dataset, taxonomy, and official leaderboard (macro-F1).','https://multiconer.github.io/results'),
 ('R7','Robertson & Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.','https://doi.org/10.1561/1500000019'),
 ('R8','Lafferty, McCallum & Pereira (2001). Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data.','https://www.cs.cmu.edu/afs/cs/usr/lafferty/www/publications.html'),
 ('R9','Loshchilov & Hutter (2019). Decoupled Weight Decay Regularization. ICLR.','https://openreview.net/forum?id=Bkg6RiCqY7'),
]
for block in range(2):
    r=refs[:5] if block==0 else refs[5:]
    s=slide(f'References • {block+1}/2','Citations','Primary papers and official task resources; verified for this presentation',
            'The cited works provide the dataset, multilingual encoder, retrieval motivation, CRF formulation and optimizer. Our architecture and results are sourced from local code and saved artifacts. U-RaNER and PAI are methodological inspirations rather than reproduced external baselines. Avoid quoting their leaderboard F1 as directly comparable with the project. Every chart in the talk cites local evidence and every methodological attribution points to one of these references. Live URLs are attached to the reference links in this deck.')
    for i,(rid,title,url) in enumerate(r):
        y=1.85+i*.93
        text(s,'['+rid+'] '+title,.72,y,11.9,.49,16,NAVY,True)
        box=text(s,url,.74,y+.5,11.7,.3,12,TEAL)
        box.text_frame.paragraphs[0].runs[0].hyperlink.address=url

# 45
s=slide('Appendix: adaptation is a separate experiment','Additional recorded result • A6','Sources: outputs/a6_transfer_en; saved a6 pipeline_config.json; starting pooled A3 checkpoint',
        'A6 is not part of the A0–A5 main ladder. It starts from the pooled A3 weights, performs English adaptation with a fresh optimizer and lower learning rate 1e-5 for two epochs, uses noise rate 0.2 and KL weight 0.5, removes the retrieved prefix on 30 percent of training examples, and disables coarse and fusion heads. The context-dropout decision is shared between clean and noisy views. The starting checkpoint is evaluated and retained at step zero unless dev F1 improves. Its English test result is 68.9128, compared with 68.7666 for the starting pooled A3 model. This is a small observed gain and multiple settings change together. There is no completed A6 multilingual output directory, so do not report an A6 multilingual score.')
start=metric('a1a2a3_multi','EN-English')['f1']; end=metric('a6_transfer_en')['f1']
table(s,['English evaluation','Test F1'],[['Starting pooled A3',f'{start:.2f}'],['A6 English adaptation',f'{end:.2f}'],['Observed difference',f'+{end-start:.2f} points']],h=2.15,size=22,widths=[8,4])
bullets(s,['LR 1e−5; 2 epochs; noise 0.2; KL 0.5; actual context dropout 0.3.','No coarse / fusion module; fresh optimizer; starting dev checkpoint protected.'],y=4.65,gap=.77,size=22)

# 46
s=slide('Appendix: exact final per-language scores','Reproducibility • complete final result table','Source: final large pooled ensemble / <LANG>/test_metrics.json; percentages',
        'This table provides precise precision, recall and F1 for every language in the strongest pooled system. The final pooled row is computed from pooled entity counts and therefore is not the arithmetic mean of the language rows. Use the companion CSV for further comparisons with any saved experiment. The main talk uses a chart for scanning, while this appendix allows detailed technical questions. There is no language-specific fine-tuning in this pooled ensemble: all three members were trained on the 12-language pool.')
rows=[]
for l in langs:
    m=metric(FINAL,l); rows.append([l[3:],f"{m['precision']:.2f}",f"{m['recall']:.2f}",f"{m['f1']:.2f}"])
m=metric(FINAL); rows.append(['POOLED',f"{m['precision']:.2f}",f"{m['recall']:.2f}",f"{m['f1']:.2f}"])
table(s,['Language','Precision','Recall','F1'],rows,y=1.78,h=4.93,size=14,widths=[5,2.3,2.3,2.4])

# 47
s=slide('Appendix: where every claim can be checked','Reproducibility • evidence map','Sources: repository paths below; companion evidence.json, dataset_statistics.csv, verified_results.csv',
        'These paths let a reviewer trace implementation and results without rerunning training. The presentation scripts read data and saved predictions; they do not alter model weights or experiment artifacts. Rebuild the statistics using collect_evidence.py, then build the slides using build_presentation.py after installing python-pptx and matplotlib. The original experiment pipeline and all existing changes were preserved. The large multilingual ensemble has completed dev and test files and all 12 language directories; it is not the missing base multilingual ensemble described in older scripts. Distinguish the dated README from the saved final output evidence.')
table(s,['Claim','Repository evidence'],[['Dataset counts & noise groups','presentation/evidence.json; dataset_statistics.csv'],['Exact test scores & corrected pooling','presentation/verified_results.csv; outputs/*/*metrics*.json'],['Architecture & losses','src/multiconer_ner/model.py; trainer.py'],['Retrieval inventory & fold filtering','kb_index/entries.json; scripts/build_kb.py; retriever.py'],['Large members / final ensemble','models/<large member>/best_model; outputs/<large ensemble>/'],['Examples & subset checks','evidence.json: examples, english_final_subsets']],h=4.2,size=17,widths=[4.4,7.6])

# Output and a fully self-contained speaking guide.
prs.core_properties.title='MultiCoNER II — Robust Fine-grained Multilingual NER'
prs.core_properties.subject='CS-685 NLP final project presentation'
prs.core_properties.author='Vivek, Prakul, Lakshya, Arani, Ali, Suyash'
prs.core_properties.keywords='MultiCoNER II, XLM-R, CRF, BM25, multilingual NER, ensemble'
prs.save(OUT/'MultiCoNER_II_Final_Presentation.pptx')
guide=['MULTICONER II — FINAL PRESENTATION / PRESENTER GUIDE',
       'Evidence snapshot: 25 November 2026. All project F1 values are strict span micro-F1 percentages.',
       'All 47 slides include PowerPoint speaker notes. References and appendix slides can be skipped during the timed talk.',
       'Suggested 30–35 minute route: 1–6, 8–9, 11, 13–24, 25–35, 38–41; compress related formulations as needed.',
       'Suggested 20-minute route: 1, 3, 4, 6, 8, 11, 13–14, 17–21, 23–25, 28–30, 32–35, 38–41.',
       'Contribution assignments are proposed and must be confirmed by the team. They are not verified individual authorship.',
       'Each member should study all model, loss, metric, result, and limitation notes.']
for i,(title,note) in enumerate(zip(titles,notes),1): guide += ['','='*76,f'SLIDE {i}: {title}','='*76,note]
qa=[
 ('Why choose XLM-R?', 'It provides a shared multilingual transformer and subword vocabulary; the repository fine-tunes both base and large variants. We do not claim it outperforms mDeBERTa or mBERT here because those comparisons were not run.'),
 ('What is the benefit of the CRF?', 'It learns adjacent-label and sequence-boundary scores and jointly decodes a path. The code does not enforce hard BIO constraints; structured decoding encourages consistency rather than guaranteeing it.'),
 ('What is the correct KL direction?', 'KL(detached clean emission probabilities || noisy emission probabilities), averaged over aligned word rows. The consistency gradient enters the noisy branch; supervised losses train both branches.'),
 ('Is the consistency loss between CRF distributions?', 'No. It compares local softmax distributions over the 67 fine-label emissions, before CRF decoding.'),
 ('Does noise rate 0.3 mean 30% noisy sentences?', 'No. Each entity token is independently eligible for corruption with probability 0.3. Official corrupt=True refers to a sentence that contains a perturbation.'),
 ('Does the extra no-context loss remove context?', 'No. That historical variable names an extra CE over sentence positions on context-conditioned logits. Actual context removal is the A6 input-prefix dropout experiment.'),
 ('Why did A1 hurt?', 'Plausible causes include irrelevant lexical hits, self-derived training context, and train-test mismatch. A2 improves them jointly, so these results do not isolate each cause.'),
 ('How do the five folds work?', 'Random fold IDs are assigned to training sentences. A sentence can retrieve a mention title only if that title also occurs outside its fold. Dev/test use the full training-derived index. This is not five-fold cross-validation or a complete overlap audit.'),
 ('Is the KB Wikidata?', 'The completed builder fetches Wikipedia intro extracts and stores wiki-prefixed IDs, titles and descriptions, with title-only fallbacks. The completed pipeline does not implement a full Wikidata graph or dense/fuzzy search.'),
 ('Why can gate collapse fail to suppress retrieval?', 'The sentence state already attended to prefix tokens in XLM-R. The post-encoder gate only controls an additional attention mixture; g near zero does not create an encoding without context.'),
 ('How is the ensemble decoded?', 'Average compatible emissions and all CRF start, transition and end parameters with normalized equal weights, then run one Viterbi decode. This averages path scores, not final tags.'),
 ('Are the three members independent seed replications?', 'No. They change seeds plus fusion LR multiplier, and member 3 also changes learning rate and noise rate. Their variation is not a seed-only confidence estimate.'),
 ('What does 77.58 measure?', 'The strongest saved large multilingual ensemble evaluated across the 12 monolingual test files, aggregated by exact entity counts. It is strict span micro-F1, not an average over languages.'),
 ('Can we compare with the leaderboard?', 'Not directly. The official leaderboard ranks macro-F1; this project reports micro-F1 and pools the 12 monolingual tests. Re-evaluate under identical metrics and tracks before comparing.'),
 ('What is the strongest controlled evidence?', 'Within the saved base ladder, A3 improves pooled F1 by 1.61 points over A0. However A3 bundles several interventions, and no repeated matched-seed study is available.'),
 ('Did gated fusion improve the model?', 'Not convincingly. English base improved slightly, pooled base was essentially unchanged, and large pooled gates are near zero. A matched no-fusion large run is needed.'),
 ('What is the significance of the clean/noisy comparison?', 'It measures remaining difficulty on two observed test subsets for the final model. The prediction-data join is verified and the subgroup counts reproduce overall English F1. It is not a paired causal noise test or an A3 ablation.'),
 ('Why is a larger test set not more training data?', 'Train/dev/test have different roles. Test labels evaluate the fixed model; they must not be used to train or select it. Resource comparisons should use training counts, not total examples.'),
 ('What are the checkpoint limitations?', 'Historical A3/A4 omit saved coarse-head weights, so exact continuation of their full auxiliary training state is impossible from those files alone. Their frozen fine classifier/CRF path remains stored. New large checkpoints include the extra module.'),
 ('Which future experiment comes first?', 'Match backbone and seeds, remove one component at a time, and add official macro-F1 plus subgroup intervals. This resolves the causal uncertainties before introducing a more complicated retriever.'),
]
guide += ['','TECHNICAL Q&A FOR EVERY MEMBER','='*76]
for q,a in qa: guide += ['',q,a]
guide += ['','REFERENCES']+[f'[{rid}] {title}\n{url}' for rid,title,url in refs]
(OUT/'Presenter_Guide.txt').write_text('\n'.join(guide),encoding='utf-8')
(OUT/'references.txt').write_text('\n\n'.join(f'[{rid}] {title}\n{url}' for rid,title,url in refs))
print('Created',len(prs.slides),'slides with speaker notes.')
print('Slide titles:',json.dumps(titles,ensure_ascii=False))
