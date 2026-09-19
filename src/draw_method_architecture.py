"""Editable proposed-method diagram. No experimental panel or performance claim."""
from pathlib import Path
from html import escape
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def draw():
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="1020" viewBox="0 0 1500 1020">',
      '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#526175"/></marker></defs>',
      '<style>text{font-family:Arial,sans-serif;fill:#192938}.title{font-size:29px;font-weight:bold}.section{font-size:24px;font-weight:bold}.label{font-size:20px;font-weight:bold}.body{font-size:18px}.note{font-size:17px}</style>',
      '<rect width="1500" height="1020" fill="#ffffff"/>']
    def text(x,y,s,cls='body'):
        parts.append(f'<text x="{x}" y="{y}" class="{cls}">{escape(s)}</text>')
    def box(id,x,y,w,h,title,lines,color):
        parts.append(f'<g id="{id}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}" stroke="#9fadb8"/>')
        text(x+18,y+32,title,'label')
        for j,line in enumerate(lines):text(x+18,y+62+25*j,line)
        parts.append('</g>')
    def arrow(x1,y1,x2,y2,dash=False):
        dashed=' stroke-dasharray="7 5"' if dash else ''
        parts.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="#526175" stroke-width="2.2" fill="none" marker-end="url(#arrow)"{dashed}/>')
    text(40,48,'VirtualST: two candidate methods for falsifiable development','title')
    text(40,80,'Proposed architecture | B06, 19 September 2026 | behavior checked; scientific effectiveness untested','note')
    parts.append('<g id="n1-panel">')
    text(40,135,'A   N1: conditional interaction field and protected level restoration','section')
    box('n1-image',40,160,250,150,'H&E representations',['Frozen local features','Image-only context','Complete fixed support'],'#eaf3f7')
    box('n1-field',365,160,315,150,'Compatible interaction field',['H = U(image, context) V^T','All quartets share one field','Fixed spot x gene graph'],'#e4f2ea')
    box('n1-relation-loss',755,160,325,150,'Conditional relation loss',['Exact 2 x 2 count support','Equal weight per patient','Classical Fisher likelihood'],'#f4ebdd')
    box('n1-counts',1150,160,305,150,'Training counts only',['Same patient / same section','Original integer counts','No target RNA at inference'],'#f4ebdd')
    arrow(290,235,365,235);arrow(680,235,755,235);arrow(1150,235,1080,235,True)
    box('n1-point',365,357,475,128,'Empirical point prediction',['stopgrad(Q(H)) + row level + gene level','Separate optimizer; fixed image support','Point loss cannot update relation branch'],'#e4f2ea')
    box('n1-outputs',955,357,500,128,'Distinct outputs and limits',['Relative gene x spot interactions + empirical levels','Disconnected designs: relation-only release','Poisson assumptions; general NB counterexample'],'#f5f6f8')
    arrow(520,310,520,357);text(535,338,'stop gradient','note');arrow(840,420,955,420)
    text(40,519,'Known tools: conditional likelihood, low-rank parameterization, graph rank and gradient isolation. Task value remains to be tested.','note')
    parts.append('</g><g id="n3-panel">')
    text(40,575,'B   N3: decision-semantic budget with a shared reference','section')
    box('n3-prediction',40,602,275,150,'Fixed H&E predictor',['Atomic effects + directions','One fixed shared reference','No automatic N1 fusion'],'#eaf3f7')
    box('n3-geometry',365,602,315,150,'Trainable score geometry',['Positive atom/reference scales','Shared-factor probit training','Labels used only in valid fit'],'#e4f2ea')
    box('n3-calibration',755,602,325,150,'Independent patient calibration',['Score: cost of measured errors','One score per complete patient','Freeze model and episode rule'],'#f4ebdd')
    box('n3-budget',1150,602,305,150,'Budget q',['Split-conformal rank','Too few patients: infinity','Marginal patient event'],'#f4ebdd')
    arrow(315,677,365,677);arrow(680,677,755,677);arrow(1080,677,1150,677)
    box('n3-oracle',365,799,475,125,'Exact report oracle',['Minimum cost to cause k atomic errors','1D piecewise quadratic; rational arithmetic','Accept only when J_k > q'],'#e4f2ea')
    box('n3-output',955,799,500,125,'Report keeps atomic meaning',['At most 24 equal-area atoms / fixed episode','Shared event bounds tail FDP under assumptions','Keep empty reports, failures and simple baselines'],'#f5f6f8')
    arrow(520,752,520,799);arrow(1300,752,1300,780);arrow(1300,780,815,780);arrow(815,780,815,799);arrow(840,861,955,861)
    text(40,958,'Known tools: conformal ranking, robust selection and excursion sets. New candidate: task-specific score + shared-reference oracle.','note')
    text(40,990,'Solid arrows: model/inference flow. Dashed arrow: training labels. Both routes require real-patient falsification before scale-up.','note')
    parts.append('</g></svg>')
    svg='\n'.join(parts)+'\n'
    tree=ET.fromstring(svg)
    ids=[e.attrib['id'] for e in tree.iter() if 'id' in e.attrib]
    assert len(ids)==len(set(ids))
    out=ROOT/'outputs/B06_METHOD_ARCHITECTURE.svg'
    out.write_text(svg,encoding='utf-8')
    print(out)


if __name__=='__main__':draw()
