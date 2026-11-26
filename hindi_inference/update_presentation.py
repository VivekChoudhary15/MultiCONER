"""Preserve the existing deck, apply a neutral palette, and insert actual inference.

Requires python-pptx. Run from the repository root after infer.py.
"""
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import zipfile

# Reuse the presentation dependencies already available in this workspace.
if Path('/tmp/multiconer_presentation_deps').is_dir():
    sys.path.insert(0, '/tmp/multiconer_presentation_deps')
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DECK = ROOT / 'NLP Final PPT.pptx'
BACKUP = HERE / 'original' / DECK.name
PALETTE = {
    '14283F': '302D29', '172B45': '302D29', '23384D': '36332F',
    '087F8C': '8B5943', '088490': '8B5943', '0097A7': '8B5943',
    '526579': '6A665F', '526982': '6A665F', '78909C': '6A665F',
    'F5F7FA': 'FAF8F4', 'F6F8FB': 'FAF8F4', 'EDF3F8': 'F0ECE5',
    'EAF0F5': 'F0ECE5', 'E8ECF4': 'F0ECE5', 'D5DFE9': 'DCD5CB',
    'CDD8E2': 'DCD5CB', 'CFD7E7': 'DCD5CB', '9CB2CB': 'AAA494',
    '73D6D0': 'C6B79D', '4285F4': '8B5943', '1F497D': '302D29',
    '4F81BD': '8B5943', '4BACC6': '7D856C', '058DC7': '8B5943',
    '24CBE5': '7D856C', '0000FF': '8B5943', '2200CC': '8B5943',
}
NS = {'a': 'http://schemas.openxmlformats.org/drawingml/2006/main'}


def package_texts(path):
    with zipfile.ZipFile(path) as z:
        return {n: etree.fromstring(z.read(n)).xpath('//a:t/text()', namespaces=NS)
                for n in z.namelist()
                if n.startswith(('ppt/slides/slide', 'ppt/notesSlides/notesSlide'))
                and n.endswith('.xml')}


def main():
    result = json.loads((HERE / 'results/prediction.json').read_text())
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP.exists():
        shutil.copy2(DECK, BACKUP)
    original_texts = package_texts(BACKUP)
    neutral = BytesIO()
    replacements = 0
    with zipfile.ZipFile(BACKUP) as original, zipfile.ZipFile(neutral, 'w', zipfile.ZIP_DEFLATED) as out:
        for info in original.infolist():
            data = original.read(info.filename)
            if info.filename.startswith('ppt/') and info.filename.endswith('.xml'):
                xml = etree.fromstring(data)
                for color in xml.xpath('//a:srgbClr', namespaces=NS):
                    value = color.get('val', '').upper()
                    if value in PALETTE:
                        color.set('val', PALETTE[value])
                        replacements += 1
                data = etree.tostring(xml, xml_declaration=True, encoding='UTF-8', standalone=True)
            out.writestr(info, data)
    neutral.seek(0)
    prs = Presentation(neutral)
    original_count = len(prs.slides)
    layout = min(prs.slide_layouts, key=lambda x: len(x.placeholders))
    s = prs.slides.add_slide(layout)
    for placeholder in list(s.placeholders):
        placeholder._element.getparent().remove(placeholder._element)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor.from_string('FAF8F4')

    def box(x, y, w, h, fill):
        sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(fill)
        sh.line.fill.background()
        return sh

    def text(value, x, y, w, h, size=16, color='36332F', bold=False, font='DejaVu Sans'):
        sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = sh.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(.02)
        tf.margin_top = tf.margin_bottom = 0
        for i, line in enumerate(value.split('\n')):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.font.name = font
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = RGBColor.from_string(color)
            p.space_after = Pt(3)
            p.line_spacing = 1.1
            for run in p.runs:
                rpr = run._r.get_or_add_rPr()
                rpr.set('lang', 'hi-IN' if font == 'Lohit Devanagari' else 'en-US')
                for name in ('a:ea', 'a:cs'):
                    el = OxmlElement(name)
                    el.set('typeface', font)
                    rpr.append(el)
        return sh

    box(0, 0, 10, .075, '8B5943')
    text('INFERENCE DEMO  •  ACTUAL SAVED-MODEL OUTPUT', .42, .22, 9.1, .25, 10, '8B5943', True)
    text('Hindi sentence → BIO tags → extracted entities', .42, .62, 9.2, .55, 25, '302D29', True)
    box(.42, 1.26, 9.16, .62, 'F0ECE5')
    text(result['sentence'], .62, 1.36, 8.76, .48, 25, font='Lohit Devanagari')

    text('TOKEN', .58, 2.08, 1.7, .25, 11, '8B5943', True)
    text('PREDICTED BIO', 2.75, 2.08, 2.0, .25, 11, '8B5943', True)
    row_height = .267
    for i, (token, tag) in enumerate(zip(result['tokens'], result['predicted_bio'])):
        y = 2.42 + i * row_height
        entity = tag != 'O'
        if entity:
            box(.43, y - .015, 4.52, row_height, 'F0ECE5')
        text(token, .58, y, 1.95, .265, 16, bold=entity, font='Lohit Devanagari')
        text(tag, 2.75, y + .012, 2.1, .25, 12, '8B5943' if entity else '6A665F', entity)

    text('EXTRACTED ENTITIES', 5.35, 2.08, 4.0, .25, 11, '8B5943', True)
    for i, entity in enumerate(result['entities']):
        y = 2.48 + i * .78
        text(entity['text'], 5.35, y, 3.98, .33, 22, '302D29', True, 'Lohit Devanagari')
        text(entity['type'], 5.35, y + .35, 3.98, .25, 14, '8B5943')
    text('RUN THE SAVED CODE', 5.35, 4.18, 3.98, .25, 10, '8B5943', True)
    text('.venv/bin/python \\\nhindi_inference/infer.py', 5.35, 4.52, 4.0, .5, 12, font='DejaVu Sans Mono')
    box(.43, 5.15, 9.15, .012, 'DCD5CB')
    text('3 × XLM-R-large + retrieval + CRF  •  CPU inference  •  random seed 42', .43, 5.28, 9.15, .22, 9, '6A665F')
    s.notes_slide.notes_text_frame.text = (
        'This is actual fresh inference, not a copied prediction or hand-assigned labels. '
        f"The authored sentence was selected uniformly from {len(result['selection']['candidates'] or [])} candidates with seed {result['selection']['seed']} before inference. "
        'No gold labels are available, so no accuracy or F1 is claimed. '
        'Whitespace defines words, while the saved tokenizer handles subwords. '
        'Existing NERDataset aligns the first subword of every input word. '
        'The frozen Hindi BM25 index uses the saved threshold 1.0, top 5, max 3 entries and 64 context tokens. '
        'Three saved multilingual A5 members average emissions and CRF start, transition and end scores; '
        'Viterbi produces the final word-level tags. '
        f"BIO repair applied: {result['bio_repair_applied']}. "
        'B begins an entity, I continues the same type, O is outside an entity. '
        'The coarse label LOC corresponds here to fine type HumanSettlement.\n\n'
        'Code: hindi_inference/infer.py\nResults: hindi_inference/results/prediction.json and prediction.conll\n'
        + json.dumps(result, ensure_ascii=False, indent=2)
    )
    # Place the demo directly after the existing qualitative-results slide.
    slide_ids = prs.slides._sldIdLst
    new_id = slide_ids[-1]
    slide_ids.remove(new_id)
    slide_ids.insert(16, new_id)
    prs.save(DECK)

    after = package_texts(DECK)
    for name, texts in original_texts.items():
        if after.get(name) != texts:
            raise AssertionError(f'Original text changed: {name}')
    with zipfile.ZipFile(BACKUP) as before_zip, zipfile.ZipFile(DECK) as after_zip:
        media = [name for name in before_zip.namelist() if name.startswith('ppt/media/')]
        assert all(before_zip.read(name) == after_zip.read(name) for name in media)
    assert len(Presentation(DECK).slides) == original_count + 1
    audit = {'original_slides': original_count, 'updated_slides': original_count + 1,
             'new_slide_position': 17, 'all_original_slide_and_note_text_preserved': True,
             'all_original_embedded_images_preserved': True,
             'color_replacements': replacements, 'palette': PALETTE,
             'original_backup': str(BACKUP.relative_to(ROOT))}
    (HERE / 'presentation_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
