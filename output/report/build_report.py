import re, sys, markdown
from docx import Document
from docx.shared import Pt
src, out = sys.argv[1], sys.argv[2]
md = open(src, encoding='utf-8').read()
style = open(out + '/HV_REPORT.html', encoding='utf-8').read().split('<h1>')[0]
body = markdown.markdown(md, extensions=['tables'])
open(out + '/HV_REPORT.html', 'w', encoding='utf-8').write(style + body[body.index('<h1>'):] if '<h1>' in body else style + body)
doc = Document(); doc.styles['Normal'].font.size = Pt(10)
def add_runs(p, text):
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text):
        if part.startswith('**') and part.endswith('**'): p.add_run(part[2:-2]).bold = True
        elif part.startswith('`') and part.endswith('`'): r = p.add_run(part[1:-1]); r.font.name = 'Consolas'
        elif part: p.add_run(part)
lines = md.splitlines(); i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith('#'):
        lvl = len(l) - len(l.lstrip('#')); doc.add_heading(l.lstrip('#').strip(), level=min(lvl, 3) - (0 if lvl > 1 else 1) if lvl > 1 else 0)
    elif l.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells if c): rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows)); t.style = 'Table Grid'
        for r, cells in enumerate(rows):
            for c, txt in enumerate(cells):
                para = t.cell(r, c).paragraphs[0]; add_runs(para, txt)
                for run in para.runs:
                    run.font.size = Pt(8.5); run.bold = run.bold or r == 0
        continue
    elif re.match(r'^\s*[-*] ', l): add_runs(doc.add_paragraph(style='List Bullet'), re.sub(r'^\s*[-*] ', '', l))
    elif re.match(r'^\d+\. ', l): add_runs(doc.add_paragraph(style='List Number'), re.sub(r'^\d+\. ', '', l))
    elif l.strip(): add_runs(doc.add_paragraph(), l)
    i += 1
doc.save(out + '/HV_REPORT.docx'); print('ok')
