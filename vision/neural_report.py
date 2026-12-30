"""Write the LaTeX table and contact sheet from the actual checked training mix."""
import csv
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw
import random

base=Path(__file__).resolve().parent
out=base/'results'
with (out/'neural.csv').open() as f:
    rows=list(csv.DictReader(f))
with (out/'mix.csv').open() as f:
    used={r['file'] for r in csv.DictReader(f) if r['source']=='N'}
assert len(used)==2800
counts=Counter(r['decision'] for r in rows)
lines=[]
for c in range(3):
    part=[r for r in rows if int(r['cls'])==c]
    lines.append([['AluCan','Glass','PET'][c],len(part),sum(r['decision']=='ok' for r in part),
                  sum(r['file'] in used for r in part)])
lines.append(['Всего',len(rows),counts['ok'],len(used)])
(out/'neural_table.tex').write_text(''.join(' & '.join(map(str,row))+r' \\'+'\n' for row in lines))
rng=random.Random(42)
canvas=Image.new('RGB',(6*256,4*256))
for i,r in enumerate(rng.sample([r for r in rows if r['file'] in used],24)):
    im=Image.open(base/'work/neural'/r['file']).convert('RGB')
    x,y,w,h=[int(r[k]) for k in ('x','y','w','h')]
    ImageDraw.Draw(im).rectangle((x,y,x+w-1,y+h-1),outline=['orange','lime','cyan'][int(r['cls'])],width=4)
    canvas.paste(im.resize((256,256)),(i%6*256,i//6*256))
canvas.save(out/'neural_sample.jpg',quality=94)
print(counts,lines)
