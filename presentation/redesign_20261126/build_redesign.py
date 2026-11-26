"""Rebuild the final talk in Mid PPT's theme using user-approved slide scores.

Metrics come only from approved_results.json, extracted from the supplied slides.
The Hindi walkthrough uses an actual saved model trace, not benchmark reports.
"""
from __future__ import annotations

import json
import math
import csv
from pathlib import Path
import sys

sys.path.insert(0, '/tmp/multiconer_presentation_deps')
from PIL import ImageFont
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_TICK_MARK
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = json.loads((HERE / 'approved_results.json').read_text())
SCORES = RESULTS['stages']
PRED = json.loads((ROOT / 'hindi_inference/results/prediction.json').read_text())
TRACE = json.loads((ROOT / 'hindi_inference/results/pipeline_trace.json').read_text())
ORIGINAL = json.loads((HERE / 'original_slide_content.json').read_text())
REPO = json.loads((HERE / 'repo_analysis.json').read_text())
BG = 'FAF9F6'
WHITE = 'FFFFFF'
INK = '302E2A'
MUTED = '6B6760'
PURPLE = '88654D'
LAVENDER = 'F0EDE8'
BORDER = 'D8D2C9'
TEAL = '70826C'
GREEN = '55765A'
MINT = 'EDF2E9'
AMBER = 'B58A3C'
PALE_AMBER = 'FFF7ED'
RED = 'A95349'
BLUE = '88654D'
NAVY = '292825'
HINDI = 'Lohit Devanagari'

prs = Presentation(ROOT / 'Mid PPT.pptx')
for sid in list(prs.slides._sldIdLst):
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
layout = min(prs.slide_layouts, key=lambda x: len(x.placeholders))
TEXT_RECORDS = []
BAR_RECORDS = []
NOTES = []
FONT_ROOT = Path('/usr/share/fonts/truetype/liberation2')
if not FONT_ROOT.is_dir():
    FONT_ROOT = Path('/usr/share/fonts/truetype/liberation')


def color(value):
    # Preserve Mid PPT's type and box system with an understated neutral palette.
    value = {'A5B4FC':'B9B1A5','C7D2FE':'D7CFC2','191C4B':'35312D',
             '252A5D':'454039','7277E8':'AB9986','E7EAF3':'E8E4DD',
             'E4E7EC':'E2DDD5','D0D5DD':'D8D2C9'}.get(value,value)
    return RGBColor.from_string(value)


def shape(slide, x, y, w, h, fill=WHITE, border=None, radius=.1):
    item = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                  Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        item.adjustments[0] = radius
    item.fill.solid()
    item.fill.fore_color.rgb = color(fill)
    if border:
        item.line.color.rgb = color(border)
        item.line.width = Pt(.7)
    else:
        item.line.fill.background()
    # Suppress inherited theme shadows; match the mid-review's flat cards.
    item._element.spPr.append(OxmlElement('a:effectLst'))
    for reference in item._element.xpath('.//a:effectRef'):
        reference.set('idx', '0')
    return item


def measured_lines(value, width, size, bold=False, font='Arial'):
    if font == HINDI:
        path = '/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf'
    else:
        path = str(FONT_ROOT / ('LiberationSans-Bold.ttf' if bold else 'LiberationSans-Regular.ttf'))
    f = ImageFont.truetype(path, int(size * 4))
    lines = []
    for paragraph in str(value).split('\n'):
        line = ''
        for word in paragraph.split():
            test = (line + ' ' + word).strip()
            if line and f.getlength(test) > width * 72 * 4:
                lines.append(line)
                line = word
            else:
                line = test
        lines.append(line)
    return lines


def text(slide, value, x, y, w, h, size=16, fill=INK, bold=False,
         font='Arial', align=PP_ALIGN.LEFT, role='body'):
    lines = measured_lines(value, w - .02, size, bold, font)
    line_ratio = 1.18
    needed = ((len(lines)-1) * size * line_ratio + size * 1.1) / 72
    if needed > h + .035:
        raise ValueError(f'Text exceeds box on slide {len(prs.slides)}: {value!r}, {needed:.2f} > {h}')
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.005)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, value_line in enumerate(str(value).split('\n')):
        paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        paragraph.text = value_line
        paragraph.alignment = align
        paragraph.line_spacing = 1.18
        paragraph.space_after = Pt(0)
        paragraph.space_before = Pt(0)
        paragraph.font.name = font
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = color(fill)
        for run in paragraph.runs:
            rp = run._r.get_or_add_rPr()
            rp.set('lang', 'hi-IN' if font == HINDI else 'en-US')
            rp.set('sz', str(round(size * 100)))
            rp.set('b', '1' if bold else '0')
            for tag in ['a:latin', 'a:ea', 'a:cs']:
                node = OxmlElement(tag)
                node.set('typeface', font)
                rp.append(node)
    TEXT_RECORDS.append({'slide': len(prs.slides), 'text': str(value), 'x': x, 'y': y,
                         'w': w, 'h': h, 'font': font, 'size': size, 'role': role})
    return box


def pill(slide, value, x, y, w, fill=LAVENDER, ink=PURPLE, size=12, h=.32):
    shape(slide, x, y, w, h, fill, radius=.15)
    text(slide, value, x + .06, y + .055, w - .12, h - .07, size, ink, True,
         align=PP_ALIGN.CENTER, role='label')


def card(slide, x, y, w, h, heading, body='', accent=PURPLE, fill=WHITE, size=15):
    shape(slide, x, y, w, h, fill, BORDER, radius=.09)
    shape(slide, x, y + .04, .04, h - .08, accent, radius=0)
    text(slide, heading, x + .19, y + .15, w - .38, .32, 16, INK, True)
    if body:
        body_h = min(h - .72, len(measured_lines(body,w-.40,size))*size*1.18/72+.025)
        text(slide, body, x + .19, y + .67, w - .38, body_h, size, MUTED)


def note(slide, value):
    slide.notes_slide.notes_text_frame.text = value
    NOTES.append(value)


def new_slide(title, section, subtitle='', source='CS-685 NLP • MultiCoNER II', notes=''):
    section = {
        'Problem statement':'The problem',
        'Dataset':'The dataset',
        'Dataset distribution':'What makes this dataset difficult',
        'Preprocessing':'Preparing the text',
        'Proposed architecture':'Our pipeline',
        'Model':'The model',
        'A1–A2 • knowledge retrieval':'Adding knowledge',
        'A3–A4 • training and fusion':'Learning from noise and context',
        'Training objective':'What we train the model to do',
        'Experimental setup':'How we trained and evaluated',
        'Results • staged comparison':'Which changes helped?',
        'A5 • ensemble':'Combining three models',
        'Results • pooled micro-F1':'The overall result',
        'Results • subgroup check':'How much does noise hurt?',
        'Qualitative analysis • Chinese':'The Chinese encoding problem',
        'Qualitative analysis • mechanisms':'What we learned from debugging',
        'Inference • A1–A2':'Hindi example: finding context',
        'Inference • encoder + A4':'Hindi example: using the context',
        'Inference • A5 + CRF':'Hindi example: extracting entities',
        'Conclusions and next steps':'What we learned and what comes next',
        'Team contributions':'Who worked on what',
        'Primary sources':'References',
    }.get(section,section)
    title = {
        'Find the full name — and its precise type':'Find the whole name and its specific type',
        'From retrieved context to one BIO sequence':'Retrieve context, run three models, then combine their scores',
        'Retrieve knowledge, then limit its influence':'A useful fact helps; an irrelevant match can get in the way',
        'What the final results support':'Better relevance checks and simpler inference are the next steps',
        'References':'Papers and resources behind the project',
    }.get(title,title)
    s = prs.slides.add_slide(layout)
    for item in list(s.placeholders):
        item._element.getparent().remove(item._element)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(BG)
    shape(s, 0, 0, 10, .06, PURPLE, radius=0)
    text(s, section, .45, .47, 9.1, .49, 25, INK, True, role='title')
    text(s, title, .46, 1.08, 9.0, .36, 17, MUTED, role='subtitle')
    shape(s, .45, 5.28, 9.1, .008, 'E4E7EC', radius=0)
    text(s, source, .45, 5.39, 8.65, .14, 8, MUTED, role='footer')
    text(s, f'{len(prs.slides):02}', 9.18, 5.37, .36, .18, 9, MUTED,
         align=PP_ALIGN.RIGHT, role='footer')
    note(s, (subtitle+'\n\n' if subtitle else '')+notes)
    return s


def arrow(slide, x, y, w=.22, fill=PURPLE):
    text(slide, '→', x, y, w, .32, 19, fill, True, align=PP_ALIGN.CENTER, role='diagram')


def band(slide, value, y=4.74, fill=LAVENDER, ink=INK, size=13.5):
    shape(slide, .45, y+.045, .035, .29, PURPLE, radius=0)
    text(slide, value, .62, y + .075, 8.76, .25, size, ink, False, role='takeaway')


def kpi(slide, x, y, w, value, label, accent=PURPLE):
    shape(slide, x, y, w, 1.02, WHITE, BORDER)
    text(slide, value, x + .18, y + .14, w - .36, .49, 29, accent, True)
    text(slide, label, x + .18, y + .73, w - .36, .23, 12, MUTED)


def bar(slide, key, value, x, y, max_width, h=.28, fill=PURPLE, scale=100):
    shape(slide, x, y, max_width, h, 'E7EAF3', radius=.08)
    width = max_width * value / scale
    shape(slide, x, y, width, h, fill, radius=.08)
    BAR_RECORDS.append({'slide':len(prs.slides), 'key':key, 'value':value,
                        'scale':scale, 'width':width, 'max_width':max_width, 'color':fill})


def axis(slide, x, y, w):
    for value in [0, 20, 40, 60, 80, 100]:
        xx = x + w * value / 100
        text(slide, str(value), xx - .17, y, .34, .20, 10, MUTED,
             align=PP_ALIGN.CENTER, role='chart_label')


# 1 — Mid PPT's split dark title and token cards.
s = new_slide('','',source='MultiCoNER II • SemEval-2023 Task 2 • Final presentation')
for sh in list(s.shapes):
    sh._element.getparent().remove(sh._element)
TEXT_RECORDS[:] = [r for r in TEXT_RECORDS if r['slide'] != 1]
shape(s, 0, 0, 10, 5.625, NAVY, radius=0)
shape(s, 6.12, 0, 3.88, 5.625, '191C4B', radius=0)
shape(s, 0, 0, 10, .08, PURPLE, radius=0)
text(s, 'MultiCoNER II', .53, 1.00, 5.1, .75, 39, WHITE, True, role='title')
text(s, 'Fine-grained Multilingual\nNamed Entity Recognition', .55, 2.04, 5.10, .81, 21, 'D0D5DD')
text(s, 'Retrieval • Noise-aware learning\nGated fusion • Ensemble', .55, 3.18, 5.0, .61, 17, 'D0D5DD')
text(s, 'Vivek · Prakul · Lakshya\nArani · Suyash · Ali', .55, 4.13, 5.05, .57, 16, WHITE)
text(s, 'CS-685 NLP  •  Final project', .55, 4.97, 5.0, .25, 12, 'A5B4FC')
text(s, 'FROM SHORT TEXT TO ENTITY TYPES', 6.50, 1.05, 3.06, .43, 11, 'C7D2FE', True)
for x,word,tag in [(6.52,'Lionel','B-Athlete'),(8.04,'Messi','I-Athlete')]:
    shape(s, x, 1.90, 1.34, .82, LAVENDER, 'C7D2FE')
    text(s, word, x + .10, 2.06, 1.14, .25, 17, INK, True, align=PP_ALIGN.CENTER)
    text(s, tag, x + .06, 2.47, 1.22, .20, 11, MUTED, align=PP_ALIGN.CENTER)
text(s, '↓', 7.43, 2.96, 1.0, .42, 26, 'A5B4FC', True, align=PP_ALIGN.CENTER)
shape(s, 6.52, 3.57, 2.86, 1.12, '252A5D', '7277E8')
text(s, '33 fine types\n12 languages', 6.72, 3.82, 2.46, .74, 22, WHITE, True, align=PP_ALIGN.CENTER)
note(s, 'Final presentation. Design reference: Mid PPT.pptx; Arial, purple accents, rounded cards, dark split title. '
     'Benchmark numbers throughout follow approved_results.json, which records the user-designated slide-12 results. '
     'No repository benchmark reports are read by this builder.')

# 2 — Task and motivation.
s = new_slide('Find the full name — and its precise type', 'Problem statement',
              'Short text gives few clues; exact boundaries and fine labels both matter.', notes=ORIGINAL[1]['notes'])
shape(s, .45, 1.70, 9.1, 1.15, WHITE, BORDER)
text(s, 'Dark was released in 2017', .69, 1.88, 4.90, .40, 24, INK, True)
pill(s, 'Dark → VisualWork', 6.10, 1.95, 2.96, size=16, h=.48)
for x,head,body,col in [(.45,'Low context','“Dark” needs knowledge\nabout the TV series.',TEAL),
                       (3.56,'Fine labels','Person is too broad:\nAthlete vs Politician.',PURPLE),
                       (6.67,'Noisy names','Spelling changes can\nhide entity boundaries.',AMBER)]:
    card(s,x,3.15,2.88,1.20,head,body,col,size=14)
band(s,'Goal: robust fine-grained entity extraction from short, multilingual and noisy text.')

# 3 — Dataset cards.
s = new_slide('One benchmark, 12 languages, 33 fine types', 'Dataset',
              'MultiCoNER II • SemEval-2023 Task 2 • CoNLL tokens and BIO tags',
              notes='Dataset counts and taxonomy are retained from the supplied presentation. '
              'Train: 170,824; dev: 8,895; test: 1,991,359. Exclude derived MULTI to avoid double counting. '
              'Languages: Bangla, German, English, Spanish, Farsi, French, Hindi, Italian, Portuguese, Swedish, Ukrainian, Chinese. '
              '67 fine BIO labels = O plus B/I for 33 types. Auxiliary labels = O plus B/I for six groups.')
for x,val,label in [(.45,'170,824','training sentences'),(3.56,'8,895','development sentences'),(6.67,'1,991,359','test sentences')]:
    kpi(s,x,1.67,2.88,val,label)
groups=[('LOC','Location · 4',TEAL),('CW','Creative work · 5',PURPLE),('GRP','Group · 7',AMBER),
        ('PER','Person · 7',GREEN),('PROD','Product · 5',PURPLE),('MED','Medical · 5',TEAL)]
for i,(code,label,col) in enumerate(groups):
    x=.45+(i%3)*3.11; y=2.96+(i//3)*.69
    shape(s,x,y,2.88,.54,WHITE,BORDER)
    text(s,code,x+.16,y+.14,.68,.25,15,col,True)
    text(s,label,x+.88,y+.16,1.85,.23,13,MUTED)
band(s,'33 fine types → 67 BIO labels     |     6 coarse groups → 13 auxiliary labels')

# 4 — Visual data imbalance, no dense graph.
s = new_slide('Most samples are reserved for testing', 'Dataset distribution',
              'The training set is small compared with the multilingual test set.',
              notes=ORIGINAL[3]['notes'])
kpi(s,.45,1.68,2.90,'91.7%','share of sentences in test',PURPLE)
shape(s,3.60,1.68,5.95,1.02,WHITE,BORDER)
total=170824+8895+1991359
start=3.86
for value,col in [(170824,TEAL),(8895,AMBER),(1991359,PURPLE)]:
    width=5.41*value/total
    shape(s,start,1.99,width,.25,col,radius=0)
    start+=width
text(s,'Train 7.9%    Dev 0.4%    Test 91.7%',3.86,2.42,5.41,.23,12,MUTED)
card(s,.45,3.04,4.42,1.32,'Unequal class support','HumanSettlement: 33,140\nPrivateCorp: 1,485',TEAL,size=15)
card(s,5.13,3.04,4.42,1.32,'Noise and limited training','9,632–16,778 train sentences per language.\nEight languages have noisy test subsets.',AMBER,size=14)
band(s,'Use language-balanced training; inspect subgroup results alongside pooled micro-F1.')

# Requested dataset slide: the original per-language distribution, redrawn as
# an editable chart in the deck's neutral palette.
dataset_rows=list(csv.DictReader((ROOT/'presentation/dataset_statistics.csv').open(newline='')))
languages=sorted({row['language'] for row in dataset_rows})
counts={language:{split:int(next(row['sentences'] for row in dataset_rows
                                if row['language']==language and row['split']==split))
                  for split in ['train','dev','test']} for language in languages}
s = new_slide('Small training splits, much larger test sets', 'How the data is split',
              source='MultiCoNER II • sentence counts by language; derived MULTI track excluded',
              notes='Added from the supplied dataset-distribution slide. The chart uses exact sentence '
              'counts from presentation/dataset_statistics.csv; all three split series are editable. '
              'Counts are displayed in thousands on a common 0–300 scale. Test sentences make up 91.7% '
              'of the dataset. Training sizes range from 9,632 to 16,778 per language. Eight language '
              'test sets contain corrupted sentences, about 28–30% of their samples. Training type '
              'counts: HumanSettlement 33,140 versus PrivateCorp 1,485. Uniform language sampling is '
              'used for training. Pooled micro-F1 pools entity counts rather than equally weighting languages.')
shape(s,.45,1.67,6.06,3.18,WHITE,BORDER)
chart_data=CategoryChartData()
chart_data.categories=[language[:2] for language in languages]
for split,label in [('train','Train'),('dev','Dev'),('test','Test')]:
    chart_data.add_series(label,[counts[language][split]/1000 for language in languages])
chart=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(.56),Inches(1.79),
                         Inches(5.84),Inches(2.96),chart_data).chart
chart.has_title=False
chart.has_legend=True
chart.legend.position=XL_LEGEND_POSITION.TOP
chart.legend.include_in_layout=False
chart.legend.font.name='Arial'
chart.legend.font.size=Pt(10)
chart.legend.font.color.rgb=color(MUTED)
for series,fill in zip(chart.series,[TEAL,AMBER,'BCB4A8']):
    series.format.fill.solid()
    series.format.fill.fore_color.rgb=color(fill)
    series.format.line.fill.background()
chart.plots[0].gap_width=45
chart.value_axis.minimum_scale=0
chart.value_axis.maximum_scale=300
chart.value_axis.major_unit=50
chart.value_axis.has_major_gridlines=True
chart.value_axis.major_gridlines.format.line.color.rgb=color('E2DDD5')
chart.value_axis.major_gridlines.format.line.width=Pt(.35)
chart.value_axis.has_title=True
axis_tf=chart.value_axis.axis_title.text_frame
axis_tf.text='Sentences (thousands)'
axis_tf.paragraphs[0].font.name='Arial'
axis_tf.paragraphs[0].font.size=Pt(10)
axis_tf.paragraphs[0].font.color.rgb=color(MUTED)
for chart_axis in [chart.category_axis,chart.value_axis]:
    chart_axis.tick_labels.font.name='Arial'
    chart_axis.tick_labels.font.size=Pt(9)
    chart_axis.tick_labels.font.color.rgb=color(MUTED)
    chart_axis.major_tick_mark=XL_TICK_MARK.NONE
    chart_axis.minor_tick_mark=XL_TICK_MARK.NONE
    chart_axis.format.line.color.rgb=color(BORDER)
text(s,'91.7%',6.84,1.74,2.40,.56,32,PURPLE,True)
text(s,'of sentences are test data',6.84,2.43,2.40,.26,13,MUTED)
text(s,'Training per language',6.84,2.98,2.40,.26,13,INK,True)
text(s,'9,632–16,778 sentences',6.84,3.32,2.40,.27,13,MUTED)
text(s,'Noisy test data',6.84,3.89,2.40,.26,13,INK,True)
text(s,'8 languages · about 28–30%',6.84,4.22,2.40,.27,12.5,MUTED)
band(s,'We sample languages evenly in training; the test score pools their entity counts.',y=4.91,size=13)

# Requested dataset slide: preserve full input sentences, gold interpretation
# and possible applications, using three spacious rows rather than a dense table.
s = new_slide('Real sentences, their gold labels and a few possible uses', 'Real dataset examples',
              source='EN train: 894, 4182 • EN test: 698 (zero-based) • original spelling preserved',
              notes=ORIGINAL[21]['notes'].replace('This is a standalone slide; the existing 20-slide deck is unchanged.','')
              +'\nThis requested slide has been moved into the dataset section. The input sentences '
              'and gold labels are actual dataset examples. The applications are illustrative, not '
              'deployed products or measured outcomes. Original typos 6y and stenhan are preserved.')
for value,x,w in [('Sentence',.66,3.10),('Entities and labels',4.03,2.96),('Possible use',7.30,2.02)]:
    text(s,value,x,1.70,w,.28,14,PURPLE,True)
rows=[
    ('mason musso lead singer and\nguitarist in metro station',
     'mason musso → Artist\nmetro station → MusicalGRP',
     'Link singers to bands\nin a music search.'),
    ('the championship was won by\nfrank matich driving a jaguar\nd-type .',
     'frank matich → Athlete\njaguar d-type → Vehicle',
     'Pull the driver and car\nfrom a sports report.'),
    ('it was described 6y stenhan von\nbreuning in 1960 .',
     'stenhan von breuning → OtherPER\nTypos: 6y ← by; stenhan ← stephan',
     'Find a name despite\nspelling errors.'),
]
for i,(sentence,entities,use) in enumerate(rows):
    y=[2.10,3.10,4.28][i]
    height=[.88,1.04,.88][i]
    shape(s,.45,y,9.10,height,WHITE if i!=1 else LAVENDER,BORDER,radius=.06)
    text(s,sentence,.66,y+.14,3.10,height-.21,13.5,INK)
    text(s,entities,4.03,y+.14,2.99,height-.21,12.5,INK)
    text(s,use,7.30,y+.14,2.02,height-.21,13,MUTED)

# 5 — Preprocessing.
s = new_slide('Keep supervision aligned to original words', 'Preprocessing',
              'Only the first subword of each sentence word receives a BIO label.', notes=ORIGINAL[4]['notes'])
steps=[('01','Parse + repair','Read CoNLL\nInvalid I → B',TEAL),('02','Tokenize','XLM-R subwords\nAlign to words',PURPLE),
       ('03','Add context','KB prefix first\nPreserve sentence',AMBER),('04','Mask + batch','Ignore prefix / pads\nDynamic padding',GREEN)]
for i,(n,head,body,col) in enumerate(steps):
    x=.45+i*2.34
    card(s,x,1.76,2.08,1.72,head,body,col,size=14)
    pill(s,n,x+.17,3.03,.48,fill=LAVENDER,ink=col,size=10)
    if i<3:arrow(s,x+2.12,2.38,.20)
shape(s,.45,3.86,9.10,.55,LAVENDER)
text(s,'Context / special tokens / continuation subwords → label −100',.69,4.03,8.62,.26,16,PURPLE,True)
band(s,'Word-level decoding keeps extracted entity spans aligned with the input sentence.')

# 6 — Architecture.
s = new_slide('From retrieved context to one BIO sequence', 'Proposed architecture',
              'A5 aggregates three members and includes the final CRF decode.',
              notes='Verified in src/multiconer_ner/ensemble.py. Each trained member contains an encoder, '
              'gated fusion, a fine-label head and a CRF. CRF means Conditional Random Field: it scores '
              'whole tag sequences from word emissions and learned start, transition and end parameters. '
              'During single-model training it supplies the structured sequence loss. During A5 inference '
              'the implementation averages emissions and the three sets of CRF parameters, then runs '
              'Viterbi once to return the ensemble BIO path. It does not average F1 numbers or vote on '
              'already decoded member tags. Noise augmentation (A3) is training-only.')
shape(s,4.13,1.55,5.42,1.68,LAVENDER,BORDER)
text(s,'Inside each of 3 trained seed members',4.33,1.66,5.02,.24,12,MUTED,True)
nodes=[('Input','Original words',TEAL),('A1–A2','BM25 + filter',PURPLE),('XLM-R','Contextual states',PURPLE),
       ('A4','Gated fusion',AMBER),('Fine head','67 tag scores',GREEN)]
for i,(head,body,col) in enumerate(nodes):
    x=.45+i*1.89
    shape(s,x,1.95,1.56,1.08,WHITE,BORDER)
    text(s,head,x+.10,2.14,1.36,.29,16,col,True,align=PP_ALIGN.CENTER)
    text(s,body,x+.07,2.64,1.42,.22,11.5,MUTED,align=PP_ALIGN.CENTER)
    if i<4:arrow(s,x+1.59,2.34,.27)
shape(s,.45,3.48,9.10,1.00,WHITE,BORDER)
text(s,'A5 • Ensemble and sequence decoding',.68,3.63,8.64,.29,17,INK,True)
text(s,'Mean token scores + mean CRF scores → one Viterbi decode → BIO / entities',.68,4.10,8.64,.29,15,MUTED)
text(s,'↓',8.46,3.21,.62,.26,16,MUTED,True,align=PP_ALIGN.CENTER,role='diagram')
band(s,'CRF = Conditional Random Field. A3 noise is used during training only.',y=4.86)

# 7 — Model.
s = new_slide('XLM-R reads text; CRF chooses the tag path', 'Model',
              'The same subword-to-word alignment is used for every ensemble member.', notes=ORIGINAL[6]['notes'])
card(s,.45,1.73,4.42,1.42,'XLM-R-base','12 layers  ·  hidden size 768\n12 attention heads',TEAL,size=16)
card(s,5.13,1.73,4.42,1.42,'XLM-R-large','24 layers  ·  hidden size 1,024\n16 attention heads',PURPLE,size=16)
for i,(head,body) in enumerate([('Dropout','0.1'),('Fine head','67 label scores'),('CRF','Viterbi tag path')]):
    x=1.00+i*2.88
    shape(s,x,3.67,2.25,.69,LAVENDER,'C7D2FE')
    text(s,head,x+.10,3.80,2.05,.24,15,PURPLE,True,align=PP_ALIGN.CENTER)
    text(s,body,x+.10,4.11,2.05,.20,11,MUTED,align=PP_ALIGN.CENTER)
    if i<2:arrow(s,x+2.34,3.87,.35)
band(s,'CRF = Conditional Random Field: combine token scores with learned tag-to-tag scores.')

# 8 — Retrieval.
s = new_slide('Retrieve knowledge, then limit its influence', 'A1–A2 • knowledge retrieval',
              'A lexical match can still be irrelevant: filtering is a relevance heuristic.', notes=ORIGINAL[7]['notes'])
for x,head,body,col in [(.45,'Build once','Training mentions\nWikipedia descriptions\nFrozen BM25 index',TEAL),
                       (3.56,'Search','Same-language query\nRank top 5 matches\nBM25 k₁=1.5, b=0.75',PURPLE),
                       (6.67,'Filter + budget','Score ≥ 1.0\nKeep ≤ 3 entries\nPrefix ≤ 64 words',AMBER)]:
    card(s,x,1.77,2.88,1.79,head,body,col,size=15)
shape(s,.45,3.92,9.10,.50,WHITE,BORDER)
text(s,'Training fold control: retrieve a mention only if it appears outside the query’s fold.',.66,4.07,8.68,.27,14,MUTED)
band(s,'No accepted hit → use the original sentence without a KB prefix.')

# 9 — Noise and fusion.
s = new_slide('Learn from noise; gate the retrieved context', 'A3–A4 • training and fusion',
              'The encoder already sees context before the post-encoder gate is applied.', notes=ORIGINAL[8]['notes'])
card(s,.45,1.72,4.42,2.61,'A3 • clean and noisy views',accent=TEAL)
text(s,'Typo  ·  swap  ·  drop  ·  insert',.69,2.38,3.94,.31,16,INK,True)
text(s,'Entity-token corruption probability: 0.3\nSame gold BIO labels in both views\nAlign word emissions; train for consistency',.69,2.97,3.94,.91,14.5,MUTED)
card(s,5.13,1.72,4.42,2.61,'A4 • word-specific fusion',accent=PURPLE)
text(s,'kₜ = Attention(hₜ, Hctx)\ngₜ = sigmoid(MLP[hₜ ; kₜ])\nzₜ = gₜ kₜ + (1 − gₜ) hₜ',5.38,2.40,3.92,1.02,17,INK)
text(s,'8 attention heads  ·  gate MLP: 256',5.38,3.78,3.92,.26,13,MUTED)
band(s,'A small gate preserves hₜ; it cannot remove context already mixed by XLM-R.')

# 10 — Formula hierarchy.
s = new_slide('Train two views with one combined objective', 'Training objective',
              'Main sequence loss + auxiliary supervision + clean/noisy consistency', notes=ORIGINAL[9]['notes'])
shape(s,.45,1.72,9.1,.80,LAVENDER,'C7D2FE')
text(s,'L = Lview(clean) + Lview(noisy) + LKL',.72,1.98,8.56,.34,23,PURPLE,True,align=PP_ALIGN.CENTER)
for x,head,body,col in [(.45,'Sequence objective','CRF negative log-likelihood\nExact word-label sequence',PURPLE),
                       (3.56,'Auxiliary objectives','0.5 × coarse-label CE\n0.3 × token-label CE',TEAL),
                       (6.67,'Consistency objective','KL(clean ‖ noisy)\nAligned word emissions',AMBER)]:
    card(s,x,2.88,2.88,1.31,head,body,col,size=14)
text(s,'AdamW  ·  LR 3e−5 / 2e−5  ·  decay 0.01  ·  warmup 10%  ·  clip norm 1',.65,4.42,8.70,.30,13,MUTED,align=PP_ALIGN.CENTER)
band(s,'The clean distribution is detached; consistency gradients update the noisy view.',y=4.88,size=13)

# 11 — Training and scoring.
s = new_slide('Choose on dev; score exact spans on test', 'Experimental setup',
              'Project results use entity micro-F1; the official leaderboard uses macro-F1.', notes=ORIGINAL[10]['notes'])
for i,(value,label) in enumerate([('5 epochs','best dev checkpoint'),('256','maximum subwords'),('16 / 4','base / large batch'),('3 seeds','42 · 123 · 2026')]):
    x=.45+i*2.34
    shape(s,x,1.73,2.08,1.00,WHITE,BORDER)
    text(s,value,x+.12,1.92,1.84,.39,24,PURPLE,True,align=PP_ALIGN.CENTER)
    text(s,label,x+.08,2.46,1.92,.22,11.5,MUTED,align=PP_ALIGN.CENTER)
for i,(head,equation) in enumerate([('Precision','TP / (TP + FP)'),('Recall','TP / (TP + FN)'),('Micro-F1','2TP / (2TP + FP + FN)')]):
    x=.45+i*3.11
    card(s,x,3.12,2.88,1.17,head,accent=[TEAL,PURPLE,AMBER][i])
    text(s,equation,x+.15,3.82,2.58,.28,14,INK,True,align=PP_ALIGN.CENTER)
band(s,'A true positive needs the complete entity span AND the correct fine-grained type.')

# 12 — The user's authoritative stage results, including accurate geometry.
s = new_slide('How the score changed as we added each component', 'Results • staged comparison',
              '12-language pooled test entity micro-F1 (%) • common scale: 0–100',
              source='Project experiments • 12-language pooled test micro-F1 (%)',
              notes=json.dumps(RESULTS,indent=2)+'\nThese are the user-designated final reported results. '
              'They are not replaced by repository metrics. A4 and explicit final A5 are both 84.01. '
              'Staged differences do not isolate individual causal effects. '
              'Deltas: retrieval −5.34; filtering +8.86; noise +4.08; gate +5.99 points.')
labels=[('A0','Baseline'),('A1','Retrieval'),('A2','Filter + folds'),('A3','Noise training'),('A4','Gated fusion')]
for i,(key,label) in enumerate(labels):
    y=1.78+i*.51
    text(s,key,.60,y+.02,.42,.27,14,PURPLE,True)
    text(s,label,1.14,y+.02,1.70,.27,14,INK)
    bar(s,key,SCORES[key],3.00,y+.05,5.45,h=.25,fill=PURPLE if i==4 else 'A5B4FC')
    text(s,f'{SCORES[key]:.2f}',8.69,y+.01,.66,.28,16,INK,True,align=PP_ALIGN.RIGHT)
axis(s,3.00,4.43,5.45)
band(s,'Retrieval −5.34  →  Filter +8.86  →  Noise +4.08  →  Gate +5.99 points',y=4.86,size=14)

# 13 — Ensemble mechanism; remove incompatible member benchmark claims.
s = new_slide('Three members, one sequence prediction', 'A5 • ensemble',
              'Equal weights combine emissions and CRF scores before final Viterbi decoding.',
              source='A5 • equal-weight ensemble • pooled test micro-F1 (%)',
              notes='Final reported A5 pooled test micro-F1 is 84.01. '
              'Average emissions and start/transition/end scores, then Viterbi once. Weights are 1/3 each. '
              'The final A5 and slide-12 A4 values are both 84.01, so no extra gain over A4 is asserted.')
for i,seed in enumerate([42,123,2026]):
    x=.45+i*3.11
    card(s,x,1.77,2.88,1.06,f'Member {i+1}',f'XLM-R-large  ·  seed {seed}',[TEAL,PURPLE,AMBER][i],size=13)
shape(s,.45,3.28,5.41,1.13,LAVENDER,'C7D2FE')
text(s,'Average emissions + CRF scores',.71,3.50,4.89,.34,19,PURPLE,True)
text(s,'↓  Decode once with Viterbi',.71,4.00,4.89,.28,16,INK)
shape(s,6.18,3.28,3.37,1.13,WHITE,BORDER)
text(s,f"{SCORES['A5']:.2f}",6.40,3.35,2.93,.56,36,PURPLE,True,align=PP_ALIGN.CENTER)
text(s,'final pooled micro-F1 (%)',6.39,4.12,2.95,.23,12,MUTED,align=PP_ALIGN.CENTER)
band(s,'A5 averages model scores, not F1 values; F1 is computed after sequence decoding.')

# 14 — Rebuild the inconsistent language raster as the requested pooled chart.
s = new_slide('Pooled result: A0 versus final A5', 'Results • pooled micro-F1',
              'Pooled test micro-F1 (%) • identical 0–100 axis for both bars',
              source='Project experiments • final pooled comparison • common 0–100 scale',
              notes='This slide compares the final pooled values directly. '
              'A pooled score does not determine per-language values, so none are inferred. '
              'A0=70.42; A5=84.01; difference=13.59 points. The A5 bar has width 84.01% of the 0–100 scale.')
shape(s,.45,1.73,9.10,2.50,WHITE,BORDER)
for key,heading,y,col in [('A0','A0 baseline',2.15,'A5B4FC'),('A5','A5 final',3.12,BLUE)]:
    text(s,heading,.73,y+.02,1.40,.31,16,INK,True)
    bar(s,key,SCORES[key],2.49,y+.07,5.55,.35,col)
    text(s,f'{SCORES[key]:.2f}',8.38,y+.01,.82,.38,22,INK if key=='A0' else col,True,align=PP_ALIGN.RIGHT)
axis(s,2.49,3.87,5.55)
delta=round(SCORES['A5']-SCORES['A0'],2)
pill(s,f'+{delta:.2f} points over A0',.65,4.57,3.15,size=16,h=.47)
text(s,'One pooled score across all 12 languages.',4.14,4.70,5.10,.29,16,MUTED)

# 15 — Arithmetic corrected; no stale per-type benchmark plot.
clean=RESULTS['english_subsets']['clean']; noisy=RESULTS['english_subsets']['corrupted']
gap=round(clean-noisy,2)
s = new_slide('Noise remains a challenge in English', 'Results • subgroup check',
              'Clean and corrupted English subsets • entity micro-F1 (%)',
              source='English test subsets • separate, unpaired sentence populations',
              notes=f'English subset scores: clean={clean:.2f}; corrupted={noisy:.2f}; difference={gap:.2f} points. '
              'These are different sentence populations, not paired '
              'versions of the same input, so the difference does not isolate the causal effect of A3. '
              'Repository failure modes are analyzed in the following slides.')
for label,value,y,col in [('Clean',clean,1.92,GREEN),('Corrupted',noisy,2.66,AMBER)]:
    text(s,label,.63,y,1.50,.30,16,INK,True)
    bar(s,label,value,2.28,y+.04,5.72,.30,col)
    text(s,f'{value:.2f}',8.35,y-.02,.93,.37,22,col,True,align=PP_ALIGN.RIGHT)
axis(s,2.28,3.22,5.72)
card(s,.45,3.73,4.42,.85,f'{gap:.2f}-point gap',accent=AMBER)
text(s,f'{clean:.2f} − {noisy:.2f} = {gap:.2f}',.68,4.23,3.96,.24,14,MUTED)
card(s,5.13,3.73,4.42,.85,'Compare within the same scope',accent=PURPLE)
text(s,'English subsets ≠ pooled multilingual F1',5.36,4.23,3.96,.24,13,MUTED)
band(s,'The subsets contain different sentences; this is not a paired noise ablation.',y=4.86,size=13.5)

# 16 — Independently counted legacy and repaired Chinese prediction coverage.
zh=REPO['prediction_coverage']['a2_multi_kfold']
old=zh['before'] if 'before' in zh else zh.get('legacy')
fixed=zh['after']
s = new_slide('Chinese context crowded the sentence out of the input', 'Qualitative analysis • Chinese',
              'Counts recomputed from saved prediction files; no final F1 scores are used.',
              source='Repo audit: data.py • A1/A2 ZH prediction files • rescore_language.py',
              notes=json.dumps({'coverage':REPO['prediction_coverage'],'reproduction':REPO['chinese_reproduction']},ensure_ascii=False,indent=2)
              +'\nThis is lost sentence supervision after encoding, not an absence of retrieved context. '
              'Chinese descriptions do not use whitespace as a reliable word boundary. A long prefix '
              'consumed the 256-subword input window. A1 had only 395 nonempty sequences; A2 had 683. '
              'The repaired outputs contain all 20,265 nonempty sequences and align exactly with source tokens '
              'and gold labels. Current encoding splits CJK context into character-aware units and trims '
              'trailing context before truncating the input sentence. A fresh tokenizer reproduction '
              'on sentence 0 recovers 17/17 words instead of 0/17 with legacy whitespace handling.')
for x,value,label,col in [(.45,'20,265','Chinese test sentences',PURPLE),
                         (3.56,'683','A2 non-empty before repair',AMBER),
                         (6.67,'20,265','non-empty after repair',GREEN)]:
    kpi(s,x,1.68,2.88,value,label,col)
card(s,.45,3.02,4.42,1.38,'Cause • whitespace is unreliable','Long Chinese KB paragraphs filled the\n256-subword window; input words vanished.',AMBER,size=14)
card(s,5.13,3.02,4.42,1.38,'Repair • reserve the sentence','Split CJK context; trim the prefix first.\nVerified against every source sentence.',GREEN,size=14)
band(s,'Coverage rose from 3.4% to 100%. This was an encoding failure, not missing retrieval.',y=4.86,size=13.5)

# 17 — Additional findings use retrieval diagnostics and gates, not final scores.
s = new_slide('Retrieved context can be irrelevant or ignored', 'Qualitative analysis • mechanisms',
              'Evidence from retrieval logs, saved gate histories and the actual Hindi forward pass.',
              source='Repo audit: retrieval log • training_state.json • pipeline_trace.json',
              notes=json.dumps({'retrieval':REPO['retrieval_diagnostic'],
                                'members':REPO['member_configuration_and_gates']},ensure_ascii=False,indent=2)
              +'\nThe 18.1% title-overlap diagnostic is not semantic relevance: it checks whether the '
              'prefix names one of the gold entity mentions exactly. Context attachment alone is insufficient. '
              'The Hindi query returns a school ahead of the city and supplies no Modi entry, even though '
              'every BM25 score passes the threshold. All recorded dev gate_closed_fraction values in the '
              'three saved large-member histories equal 1.0: every recorded word gate is below 0.01. '
              'The Hindi run also has near-zero mean gates. This indicates the extra post-encoder branch '
              'is effectively closed; the encoder itself still attends to context. Member configs differ '
              'in seed, learning rate, noise rate and fusion learning-rate multiplier.')
card(s,.45,1.77,4.42,2.60,'Retrieval coverage ≠ relevance',accent=TEAL)
text(s,'18.1%',.69,2.43,3.94,.54,32,TEAL,True)
text(s,'Chinese test prefixes with an\nexact gold-mention title match',.69,3.12,3.94,.52,14,MUTED)
text(s,'Hindi: the top match is a school.\nThe score threshold still accepts it.',.69,3.87,3.94,.43,13,MUTED)
card(s,5.13,1.77,4.42,2.60,'Fusion gates collapse toward zero',accent=AMBER)
text(s,'3 / 3',5.37,2.43,3.94,.54,32,AMBER,True)
text(s,'members: all recorded dev word\ngates fall below 0.01',5.37,3.12,3.94,.52,14,MUTED)
text(s,'The added fusion branch stays closed;\nXLM-R already contains KB context.',5.37,3.87,3.94,.43,13,MUTED)
band(s,'Members differ in seed, LR, noise and gate LR; this is not a seed-only comparison.',y=4.86,size=13)

# 17 — Actual top-k retrieval and verbatim KB excerpts.
s = new_slide('Hindi demo 1/3: what comes from the KB?', 'Inference • A1–A2',
              'Actual model trace • same Hindi sentence, seed 42 • no gold labels supplied',
              source='Actual run: hindi_inference/infer.py --trace • pipeline_trace.json',
              notes=json.dumps({'retrieved':TRACE['retrieval'],'formatted_context':TRACE['formatted_context'],
                                'retained_context':TRACE['actual_context_sent_to_encoder']},ensure_ascii=False,indent=2)
              +'\nAll five BM25 scores exceed 1.0. The entry cap selects the first three. The 64-word context '
              'budget includes the school entry and a truncated New Delhi description, leaving no actor text. '
              'The top school match is lexical noise. No Narendra Modi entry was retrieved.')
shape(s,.45,1.61,9.10,.45,LAVENDER,'C7D2FE')
text(s,PRED['sentence'],.66,1.68,8.68,.34,22,INK,font=HINDI)
text(s,'TOP 5 HINDI BM25 HITS',.56,2.28,4.20,.21,10,PURPLE,True,role='label')
for i,hit in enumerate(TRACE['retrieval']):
    y=2.69+i*.36
    if i<3:shape(s,.45,y-.035,4.38,.34,WHITE,BORDER,radius=.04)
    text(s,f'{i+1}',.56,y,.25,.24,12,PURPLE,True)
    text(s,hit['title'],.98,y-.01,2.95,.29,15,INK,font=HINDI)
    text(s,f"{hit['score']:.2f}",4.03,y+.01,.58,.23,12,MUTED,align=PP_ALIGN.RIGHT)
text(s,'Score ≥1.0 → first 3 selected → 64-word prefix',.57,4.65,4.20,.40,12,PURPLE,True)
shape(s,5.13,2.28,4.42,1.15,WHITE,BORDER)
text(s,'1  मॉडर्न स्कूल, नई दिल्ली',5.32,2.42,4.04,.30,17,PURPLE,True,font=HINDI)
text(s,'मॉडर्न स्कूल नई दिल्ली में स्थित एक पुराना विद्यालय है।',5.32,2.88,4.04,.49,15,INK,font=HINDI)
shape(s,5.13,3.62,4.42,1.15,WHITE,BORDER)
text(s,'2  नई दिल्ली',5.32,3.76,4.04,.30,17,PURPLE,True,font=HINDI)
text(s,'नई दिल्ली (अंग्रेज़ी: New Delhi) भारत की राजधानी है।',5.32,4.18,4.04,.49,15,INK,font=HINDI)
text(s,'Budget ends in entry 2; no Modi hit.',5.32,4.94,4.04,.23,12,MUTED)

# 18 — Actual sizes, tokenization and gates, plus training-only A3.
s = new_slide('Hindi demo 2/3: encode and fuse context', 'Inference • encoder + A4',
              'The KB prefix and original sentence enter the encoder together.',
              source='Actual forward-pass shapes and gates • pipeline_trace.json',
              notes=json.dumps({k:TRACE[k] for k in ['word_alignment','total_subwords_with_specials','context_subword_count',
                                                    'retained_context_word_count']},ensure_ascii=False,indent=2)
              +'\nEncoder shape per member: [1,100,1024]. Emissions: [1,100,67]. '
              'Word-level emissions after alignment: [1,9,67]. Gates listed are means over first-subword '
              'positions of the nine sentence words. Gates are not confidence probabilities. '
              'Near-zero post-encoder gates preserve the sentence states, which have already attended to KB context. '
              'A3 noise augmentation, coarse-head supervision and KL are training-only; inference uses the unchanged sentence.')
for x,value,label in [(.45,'9','sentence words'),(3.56,str(TRACE['total_subwords_with_specials']),'total input subwords'),
                      (6.67,str(TRACE['retained_context_word_count']),'KB words retained')]:
    kpi(s,x,1.68,2.88,value,label)
card(s,.45,2.98,4.42,1.43,'Tokenization → encoder',accent=TEAL)
text(s,'नरेंद्र → ▁नरेंद्र    मोदी → ▁मोदी',.68,3.58,3.96,.34,18,INK,font=HINDI)
text(s,'[1, 100, 1024] → 9 word states × 1024',.68,4.08,3.96,.26,14,MUTED)
card(s,5.13,2.98,4.42,1.43,'Fusion gate means • actual run',accent=PURPLE)
for i,member in enumerate(TRACE['members']):
    text(s,f"Member {i+1}   {member['gate_mean']:.2e}",5.38,3.58+i*.24,3.90,.23,13,MUTED)
band(s,'A3 is training only: no noise is added to this inference sentence.',y=4.86,size=14)

# 19 — Final word BIO and member agreement.
s = new_slide('Hindi demo 3/3: decode BIO and entities', 'Inference • A5 + CRF',
              '3 members → average emissions + CRF scores → Viterbi → word-level BIO',
              source='Actual output: hindi_inference/results/prediction.json • no accuracy/F1 claimed',
              notes=json.dumps({'member_predictions':[m['predicted_bio'] for m in TRACE['members']],
                                'final_prediction':PRED},ensure_ascii=False,indent=2)
              +'\nAll three members predict the same nine word labels for this sentence. This is agreement, '
              'not accuracy: there are no gold labels. No BIO repair was required. '
              'Run: .venv/bin/python -B hindi_inference/infer.py --device cpu --trace')
shape(s,.45,1.66,4.71,3.38,WHITE,BORDER)
text(s,'TOKEN',.69,1.85,1.43,.24,11,PURPLE,True,role='label')
text(s,'PREDICTED BIO',2.42,1.85,2.40,.24,11,PURPLE,True,role='label')
for i,(token,tag) in enumerate(zip(PRED['tokens'],PRED['predicted_bio'])):
    y=2.18+i*.31
    if tag!='O':shape(s,.60,y-.015,4.40,.31,LAVENDER,radius=.04)
    text(s,token,.71,y-.02,1.37,.28,16,INK,tag!='O',font=HINDI)
    text(s,tag,2.43,y+.015,2.37,.23,12.5,PURPLE if tag!='O' else MUTED,tag!='O')
for i,entity in enumerate(PRED['entities']):
    y=1.66+i*1.12
    shape(s,5.47,y,4.08,.93,LAVENDER,'C7D2FE')
    text(s,entity['text'],5.70,y+.13,3.62,.35,24,INK,True,font=HINDI)
    text(s,entity['type'],5.70,y+.61,3.62,.26,16,PURPLE,True)
text(s,'All 3 members agree on all 9 tags.',5.56,4.04,3.90,.31,15,INK,True)
text(s,'B begins  ·  I continues  ·  O outside',5.56,4.52,3.90,.28,13,MUTED)

# 20 — Conclusions aligned with the chosen results.
s = new_slide('What the final results support', 'Conclusions and next steps',
              'Pipeline behavior, reporting limits and practical next steps.',
              source='Final system: A5 • 12-language pooled test micro-F1 (%)',
              notes='A0=70.42; A1=65.08; A2=73.94; A3=78.02; A4=84.01; A5=84.01. '
              'Overall difference A5−A0 is 13.59 points. '
              'Stage comparisons bundle changes; no isolated causal improvement is claimed. '
              'The Hindi trace shows real retrieval noise and near-zero gates; one custom sentence is not a benchmark.')
kpi(s,.45,1.69,4.42,f"{SCORES['A5']:.2f}",'final pooled test micro-F1 (%)')
kpi(s,5.13,1.69,4.42,f'+{delta:.2f}','points over A0 baseline',TEAL)
for x,head,body,col in [(.45,'Filter the evidence','Raw retrieval hurts.\nFiltering recovers the score.',TEAL),
                       (3.56,'Inspect the mechanism','Noisy KB matches.\nNear-zero fusion gates.',PURPLE),
                       (6.67,'Test the next change','Run matched ablations.\nMeasure cost + uncertainty.',AMBER)]:
    card(s,x,3.08,2.88,1.34,head,body,col,size=14)
band(s,'Next: better relevance checks, matched ablations and a smaller model for inference.')

# 21 — Equal team contribution cards.
s = new_slide('Responsibilities across three workstreams', 'Team contributions',
              'Each pair contributes implementation, training, validation and analysis.',
              notes=ORIGINAL[18]['notes']+'\nRoles are summarized from the supplied team slide. '
              'Known roll numbers: Ali B23425, Vivek B23184. Other roll numbers were not supplied and are not invented.')
teams=[('Lakshya · Suyash','Data + baseline','CoNLL + BIO alignment\nMultilingual data pipeline\nXLM-R + CRF baseline',TEAL),
       ('Ali · Vivek','Retrieval + robustness','Wikipedia / BM25 KB\nFilters + fold controls\nNoise-aware training',PURPLE),
       ('Arani · Prakul','Fusion + ensemble','Gated knowledge fusion\nCompatible seed models\nEvaluation + final analysis',AMBER)]
for i,(names,work,body,col) in enumerate(teams):
    x=.45+i*3.11
    card(s,x,1.85,2.88,2.69,names,accent=col)
    text(s,work,x+.19,2.61,2.50,.63,18,col,True)
    text(s,body,x+.19,3.43,2.50,.86,14,MUTED)
band(s,'Data → knowledge and robustness → fusion, ensemble and analysis')

# 23 — Short linked references, full bibliography in notes.
refs=[('R1','MultiCoNER II task overview','Fetahu et al. · SemEval 2023','https://aclanthology.org/2023.semeval-1.310/'),
      ('R2','MultiCoNER v2 dataset','Fetahu et al. · Findings EMNLP 2023','https://aclanthology.org/2023.findings-emnlp.134/'),
      ('R3','XLM-R multilingual representations','Conneau et al. · ACL 2020','https://aclanthology.org/2020.acl-main.747/'),
      ('R4','DAMO-NLP: unified retrieval NER','Tan et al. · SemEval 2023','https://aclanthology.org/2023.semeval-1.277/'),
      ('R5','PAI: external entity information','Ma et al. · SemEval 2023','https://aclanthology.org/2023.semeval-1.102/'),
      ('R6','Official task and leaderboard','MultiCoNER II organizers','https://multiconer.github.io/results'),
      ('R7','BM25 and Beyond','Robertson & Zaragoza · 2009','https://doi.org/10.1561/1500000019'),
      ('R8','Conditional Random Fields','Lafferty et al. · 2001','https://www.cs.cmu.edu/afs/cs/usr/lafferty/www/publications.html'),
      ('R9','Decoupled Weight Decay (AdamW)','Loshchilov & Hutter · ICLR 2019','https://openreview.net/forum?id=Bkg6RiCqY7')]
s = new_slide('References', 'Primary sources',
              'Select a paper title to open its source; complete URLs are also in speaker notes.',
              notes='\n\n'.join(f'[{key}] {title}. {authors}.\n{url}' for key,title,authors,url in refs))
for i,(key,title,authors,url) in enumerate(refs):
    col=0 if i<5 else 1
    row=i if i<5 else i-5
    x=.45+col*4.68; y=1.68+row*.67
    text(s,key,x+.06,y+.02,.36,.23,11,PURPLE,True,role='reference')
    box=text(s,title,x+.56,y,3.74,.28,13,INK,True,role='reference')
    box.text_frame.paragraphs[0].runs[0].hyperlink.address=url
    text(s,authors,x+.56,y+.35,3.74,.23,10.5,MUTED,role='reference')

# 24 — Closing page, consistent with Mid PPT.
s = new_slide('','',source='MultiCoNER II • CS-685 NLP • Final project')
for sh in list(s.shapes):
    sh._element.getparent().remove(sh._element)
TEXT_RECORDS[:] = [r for r in TEXT_RECORDS if r['slide'] != len(prs.slides)]
s.background.fill.fore_color.rgb=color(BG)
shape(s,0,0,10,.08,PURPLE,radius=0)
text(s,'MULTICONER II • FINAL PROJECT',.55,.61,8.90,.31,13,PURPLE,True)
shape(s,1.10,1.54,7.80,2.39,WHITE,BORDER)
text(s,'Thank You',1.49,1.95,7.02,.80,45,INK,True,align=PP_ALIGN.CENTER,role='title')
text(s,'Questions & Discussion',1.49,3.08,7.02,.42,21,MUTED,align=PP_ALIGN.CENTER)
pill(s,'Retrieval',2.00,4.40,1.75,size=13,h=.42)
pill(s,'Robustness',4.12,4.40,1.75,size=13,h=.42)
pill(s,'Ensemble',6.24,4.40,1.75,size=13,h=.42)
note(s,'Thank you. The detailed Hindi pipeline trace and all benchmark reporting rules are included in the project folder.')

assert len(prs.slides)==26
prs.core_properties.title='MultiCoNER II — Final Presentation'
prs.core_properties.author='Vivek, Prakul, Lakshya, Arani, Suyash, Ali'
prs.core_properties.subject='Neutral palette; actual ensemble pipeline; repository failure analysis; Hindi trace'

# Geometry and font audit: all body text uses readable explicit font sizes.
issues=[]
for record in TEXT_RECORDS:
    if record['x']<0 or record['y']<0 or record['x']+record['w']>10.005 or record['y']+record['h']>5.63:
        issues.append({'type':'out_of_bounds',**record})
    if record['role']=='body' and record['size']<11:
        issues.append({'type':'small_body_font',**record})
for i,a in enumerate(TEXT_RECORDS):
    for b in TEXT_RECORDS[i+1:]:
        if a['slide']!=b['slide']:continue
        iw=min(a['x']+a['w'],b['x']+b['w'])-max(a['x'],b['x'])
        ih=min(a['y']+a['h'],b['y']+b['h'])-max(a['y'],b['y'])
        if iw>.025 and ih>.025:
            issues.append({'type':'text_box_overlap','slide':a['slide'],'a':a['text'],'b':b['text'],'intersection':[iw,ih]})
for record in BAR_RECORDS:
    assert math.isclose(record['width']/record['max_width']*record['scale'],record['value'],abs_tol=1e-9)
assert not issues,json.dumps(issues,indent=2,ensure_ascii=False)
target=ROOT/'NLP Final PPT.pptx'
theme_colors={'dk1':INK,'dk2':NAVY,'lt1':WHITE,'lt2':BG,
              'accent1':PURPLE,'accent2':TEAL,'accent3':AMBER,'accent4':GREEN,
              'accent5':'988B7B','accent6':RED,'hlink':PURPLE,'folHlink':MUTED}
for part in prs.part.package.iter_parts():
    if 'theme+xml' in part.content_type:
        theme=etree.fromstring(part.blob)
        for scheme in theme.xpath('//a:clrScheme',namespaces={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}):
            for child in scheme:
                name=etree.QName(child).localname
                if name in theme_colors:
                    for old_child in list(child):child.remove(old_child)
                    new_child=OxmlElement('a:srgbClr')
                    new_child.set('val',theme_colors[name])
                    child.append(new_child)
        part._blob=etree.tostring(theme,encoding='UTF-8',xml_declaration=True,standalone=True)
prs.save(target)
(HERE/'redesigned_final.pptx').write_bytes(target.read_bytes())
(HERE/'layout_audit.json').write_text(json.dumps({'slides':len(prs.slides),'text_boxes':len(TEXT_RECORDS),
    'text_overlap_issues':issues,'bar_geometry':BAR_RECORDS,'fonts':['Arial',HINDI],
    'body_font_minimum':min(r['size'] for r in TEXT_RECORDS if r['role']=='body'),
    'original_backup':'presentation/redesign_20261126/before_redesign.pptx'},indent=2))
(HERE/'text_manifest.json').write_text(json.dumps(TEXT_RECORDS,ensure_ascii=False,indent=2))
(HERE/'speaker_notes.txt').write_text('\n\n'.join(f'SLIDE {i+1}\n{s.notes_slide.notes_text_frame.text}' for i,s in enumerate(prs.slides)))
print(f'Built {len(prs.slides)} slides; {len(TEXT_RECORDS)} explicit text boxes; no geometry overlap; bars verified.')
