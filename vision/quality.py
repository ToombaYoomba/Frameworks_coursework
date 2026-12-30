"""Screen generated scenes and record every decision."""
from pathlib import Path
import csv
import hashlib
from collections import Counter
import cv2 as cv
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'
with (ROOT/'results/manifest.csv').open() as f:
    real={r['file']:r for r in csv.DictReader(f) if r['source']=='R' and r['status']=='ok'}
with (WORK/'candidates.csv').open() as f:
    candidates=list(csv.DictReader(f))
bad=ROOT/'results/rejected.txt'
excluded=set(bad.read_text().split()) if bad.exists() else set()
seen=set()
for r in candidates:
    name=r['file']
    im=cv.imread(str(WORK/'images/S'/name))
    c,x,y,w,h=map(float,(WORK/'labels/S'/Path(name).with_suffix('.txt')).read_text().split())
    digest=hashlib.sha256(im.tobytes()).hexdigest()
    a,b=real[r['object']],real[r['background']]
    assert a['fold']==b['fold']==r['fold'] and a['group']!=b['group']
    assert c==int(r['cls']) and a[['AluCan','Glass','PET'][int(c)]]=='1'
    assert im.shape==(512,512,3) and 0<=x-w/2<x+w/2<=1 and 0<=y-h/2<y+h/2<=1
    roi=im[round((y-h/2)*512):round((y+h/2)*512),round((x-w/2)*512):round((x+w/2)*512)]
    contrast=float(np.std(cv.cvtColor(roi,cv.COLOR_BGR2GRAY)))
    status='ok'
    if name in excluded or r['object'] in excluded:
        status='review'
    elif digest in seen:
        status='duplicate'
    elif min(w,h)<.04 or not .01<w*h<.5:
        status='size'
    elif contrast<10:
        status='contrast'
    seen.add(digest)
    r.update(status=status,contrast=round(contrast,2),area=w*h)
with (WORK/'quality.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=candidates[0])
    writer.writeheader()
    writer.writerows(candidates)
print(Counter(r['status'] for r in candidates))
