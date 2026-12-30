"""Build a fixed neural subset and five fold-safe Copy-Paste subsets."""
from pathlib import Path
import csv
import hashlib
import random
import shutil
from collections import Counter

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'work'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def balanced(rows,count,seed):
    """Round robin, filling shortfalls with the other classes."""
    buckets=[[r for r in rows if int(r['cls'])==k] for k in range(3)]
    rng=random.Random(seed)
    for bucket in buckets:
        rng.shuffle(bucket)
    if sum(map(len,buckets))<count:
        raise ValueError(f'Need {count}, available {sum(map(len,buckets))}')
    result=[]
    while len(result)<count:
        for bucket in buckets:
            if bucket and len(result)<count:
                result.append(bucket.pop())
    return result


def build():
    neural=balanced([r for r in read(ROOT/'results/neural.csv') if r['decision']=='ok'],2800,42)
    if len({r['digest'] for r in neural})!=2800:
        raise ValueError('Repeated image')
    print('SDXL',Counter(r['cls'] for r in neural))
    for directory in ['images/N','labels/N']:
        (WORK/directory).mkdir(parents=True,exist_ok=True)
    for r in neural:
        src=WORK/'neural'/r['file']
        if hashlib.sha256(src.read_bytes()).hexdigest()!=r['digest']:
            raise ValueError(src)
        shutil.copyfile(src,WORK/'images/N'/src.name)
        x,y,w,h=[int(r[v]) for v in ('x','y','w','h')]
        assert 0<x<x+w<512 and 0<y<y+h<512
        (WORK/'labels/N'/src.with_suffix('.txt').name).write_text(
            f"{r['cls']} {(x+w/2)/512} {(y+h/2)/512} {w/512} {h/512}\n")
    real={r['file']:int(r['fold']) for r in read(ROOT/'results/manifest.csv')
          if r['source']=='R' and r['status']=='ok'}
    paste=read(WORK/'quality.csv')
    with (ROOT/'results/mix.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['fold','subset','source','file','cls'])
        for fold in range(1,6):
            safe=[r for r in paste if r['status']=='ok' and fold not in
                  (real[r['object']],real[r['background']])]
            for code,rows,small in [('N',neural,114),('S',balanced(safe,910,42),36)]:
                for i,r in enumerate(rows):
                    writer.writerow([fold,'small' if i<small else 'extra',code,r['file'],r['cls']])


if __name__=='__main__':
    build()
