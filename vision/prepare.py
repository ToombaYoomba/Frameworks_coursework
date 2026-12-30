"""Audit and normalize Drinking Waste. Original files are read-only."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parent
WORK = BASE / 'work'
RESULT = BASE / 'results'
RAW = Path.home() / 'kursovaya/data/raw/drinking_waste/Images_of_Waste/YOLO_imgs'
NAMES = ['AluCan', 'Glass', 'PET']


def inspect(pair):
    kind, path = pair
    label = (path.with_suffix('.txt') if kind == 'R' else
             BASE.parent / 'image' / ('annotations_b' if path.stem == 'AluCan_051' else 'annotations_a') / path.parent.name / (path.stem + '.txt'))
    row = dict(source=kind, file=path.name, status='ok', clipped=0, width='', height='',
               digest='', group='', fold='', AluCan=0, Glass=0, PET=0)
    if not label.exists():
        row['status'] = 'missing_label'
        return row
    boxes = []
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        if kind == 'R' and c == 2:
            row['status'] = 'HDPEM'
            return row
        c = {0:0,1:1,3:2}[c] if kind == 'R' else {0:0,1:1,2:2}[c]
        if not (0 <= x <= 1 and 0 <= y <= 1 and w > 0 and h > 0):
            row['status'] = 'invalid'
            return row
        l,t,r,b = max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
        row['clipped'] += int(w-(r-l)>1e-6 or h-(b-t)>1e-6)
        boxes.append(f'{c} {(l+r)/2:.8f} {(t+b)/2:.8f} {r-l:.8f} {b-t:.8f}')
    if not boxes:
        row['status'] = 'empty'
        return row
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
        row['width'],row['height'] = im.size
        row['digest'] = hashlib.sha256(im.tobytes()).hexdigest()
        small = im.convert('L').resize((9,8))
        row['group'] = sum((small.getpixel((x,y)) > small.getpixel((x+1,y))) << (8*y+x)
                           for y in range(8) for x in range(8))
        dest = WORK/'images'/kind/(path.stem+'.jpg')
        if src.getexif().get(274,1) != 1:
            im.save(dest,quality=95)
        else:
            dest.write_bytes(path.read_bytes())
    for box in boxes:
        row[NAMES[int(box[0])]] += 1
    (WORK/'labels'/kind/label.name).write_text('\n'.join(boxes)+'\n')
    return row


def main(raw):
    files = sorted(p for p in raw.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.heic'})
    manual = sorted((BASE.parent/'image/selected').glob('*/*.jpg'))
    if len(files)<3000 or len(manual)!=150:
        raise ValueError('Unexpected dataset size')
    for folder in ['images','labels']:
        for kind in ['R','H']:
            (WORK/folder/kind).mkdir(parents=True,exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(inspect,[('R',p) for p in files]+[('H',p) for p in manual]))
    seen = set()
    real = []
    for r in rows:
        if r['status']!='ok':
            continue
        if r['digest'] in seen:
            r['status']='duplicate'
            continue
        seen.add(r['digest'])
        if r['source']=='R':
            real.append(r)
    # Connected components for visually similar images (64-bit dHash).
    parent = list(range(len(real)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    hashes = [r['group'] for r in real]
    for i,h in enumerate(hashes):
        for j in range(i):
            if (h^hashes[j]).bit_count()<=4:
                parent[root(i)]=root(j)
    for i,r in enumerate(real):
        r['group']=root(i)
    splitter = StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for fold,(_,test) in enumerate(splitter.split(real,[max(NAMES,key=r.get) for r in real],
                                                 [r['group'] for r in real]),1):
        for i in test:
            real[i]['fold']=fold
    with (RESULT/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(Counter((r['source'],r['status']) for r in rows))
    print('groups',len(set(r['group'] for r in real)), 'clipped',sum(r['clipped'] for r in real))
    for k in range(1,6):
        part=[r for r in real if r['fold']==k]
        print(k,len(part),[sum(r[c] for r in part) for c in NAMES])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=RAW)
    main(parser.parse_args().raw)
