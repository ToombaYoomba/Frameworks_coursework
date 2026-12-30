"""Check class consistency of SDXL candidates using the local CLIP checkpoint."""
import argparse
import csv
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import clip

BASE=Path(__file__).resolve().parent
WORK=BASE/'work'
DIR=WORK/'neural'
REPORT=BASE/'results/neural.csv'
CLASSES=['an aluminum drink can','a glass beer or wine bottle','a transparent plastic water bottle',
         'a group of bottles and cans','a piece of trash or a scrap of metal','an empty background']
REJECT={1,5,15,20,87,513,689,725,1222,1732,1278,1082,1591,1834,1875,1080,2989,2651,2753,2066,2690,2550,3394,3232,3287,3328,3354,4178,3493}


@torch.inference_mode()
def screen(weights):
    torch.set_num_threads(5)
    net,preprocess=clip.load(str(weights),device='cpu')
    tokens=clip.tokenize(['a photo of '+c for c in CLASSES])
    text=net.encode_text(tokens)
    text/=text.norm(dim=-1,keepdim=True)
    with (DIR/'log.csv').open() as f:
        rows=list(csv.DictReader(f))
    previous={}
    if REPORT.exists():
        with REPORT.open() as f:
            previous={r['file']:r for r in csv.DictReader(f)}
    seen=set()
    todo=[]
    for r in rows:
        name=r['file']
        p=DIR/name
        if not p.exists():
            raise FileNotFoundError(p)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        r.update(digest=digest,clip_id='',margin='',decision=r['status'])
        if digest in seen:
            r['decision']='duplicate'
        elif int(p.stem[1:]) in REJECT:
            r['decision']='review'
        elif r['status']=='candidate':
            x,y,w,h=[int(r[k]) for k in ('x','y','w','h')]
            if min(x,y,512-x-w,512-y-h)<9 or w*h<.025*512**2:
                r['decision']='partial'
            elif name in previous and previous[name]['digest']==digest:
                r.update(previous[name])
            else:
                todo.append(r)
        seen.add(digest)
    for k in range(0,len(todo),16):
        batch=todo[k:k+16]
        crops=[]
        for r in batch:
            x,y,w,h=[int(r[v]) for v in ('x','y','w','h')]
            assert 0<x<x+w<512 and 0<y<y+h<512
            im=Image.open(DIR/r['file']).convert('RGB')
            assert im.size==(512,512)
            scale=208/max(w,h)
            square=Image.new('RGB',(224,224),'#808080')
            crop=im.crop((x,y,x+w,y+h)).resize((round(w*scale),round(h*scale)))
            square.paste(crop,((224-crop.width)//2,(224-crop.height)//2))
            crops.append(preprocess(square))
        emb=net.encode_image(torch.stack(crops))
        scores=100*(emb/emb.norm(dim=-1,keepdim=True))@text.T
        for r,values in zip(batch,scores):
            indices=values.argsort(descending=True)
            a,b=indices[:2].tolist()
            margin=float(values[a]-values[b])
            r.update(clip_id=a,margin=round(margin,4),
                     decision='class' if int(r['cls'])!=a else 'ok' if margin>=.5 else 'ambiguous')
    temp=REPORT.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(REPORT)
    print(len(rows),Counter(r['decision'] for r in rows),Counter(r['cls'] for r in rows if r['decision']=='ok'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,default=Path.home()/'kursovaya/weights/clip/ViT-B-32.pt')
    screen(parser.parse_args().weights)
