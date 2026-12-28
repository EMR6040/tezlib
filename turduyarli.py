"""Rapor 4.7'deki tür duyarlı keşifsel eşleşme kuralının yeniden yazımı."""
import re
from tezlib import metrics

MON='january february march april may june july august september october november december'.split()
NUM={w:i for i,w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}
def date(s):
    s=s.lower(); d={}
    mo=[i+1 for i,m in enumerate(MON) if re.search(rf'\b{m}\b',s)]
    ys=re.findall(r'\b\d{4,6}\b',s); ds=re.findall(r'\b(\d{1,2})(?:st|nd|rd|th)?\b',s)
    if len(mo)==1:d['m']=mo[0]
    if len(ys)==1:d['y']=ys[0]
    if len(ds)==1:d['d']=int(ds[0])
    return d
def nums(s):
    s=s.lower()
    if re.search(r'\b(about|around|approximately|over|more than|nearly|between)\b|\d\s*[-–]\s*\d',s): return None
    v=[int(x.replace(',','')) for x in re.findall(r'\d[\d,]*\d|\d',s)]+[NUM[w] for w in re.findall(r'[a-z]+',s) if w in NUM]
    return v[0] if len(v)==1 else None
def tur_duyarli(pred,gold):
    g=gold.lower().strip()
    if any(re.search(rf'\b{m}\b',g) for m in MON):
        G,P=date(g),date(pred)
        if G: return all(P.get(k)==v for k,v in G.items())
        return metrics.normalize(pred)==metrics.normalize(gold)
    if re.fullmatch(r'(1\d|20)\d\d',g):
        y=re.findall(r'\b(?:1\d|20)\d\d\b',pred); return len(set(y))==1 and y[0]==g
    n=nums(g)
    if n is not None: return nums(pred)==n
    return metrics.normalize(pred)==metrics.normalize(gold)
