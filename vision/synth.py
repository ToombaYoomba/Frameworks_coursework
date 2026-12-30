"""Generate Copy-Paste scenes using only donors from one outer fold per scene."""
from pathlib import Path
import random
import csv
import argparse
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT/'work'
SIZE = 512
cv.setNumThreads(1)


def load(row):
    filename = row['file']
    im = cv.imread(str(WORK/'images/R'/filename))
    h,w = im.shape[:2]
    c,x,y,bw,bh = map(float,(WORK/'labels/R'/Path(filename).with_suffix('.txt')).read_text().split())
    return im,int(c),tuple(round(v) for v in ((x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h))


def extract(row,seed):
    im,c,(x,y,w,h) = load(row)
    if min(w,h)<50 or min(x,y,im.shape[1]-x-w,im.shape[0]-y-h)<6:
        return
    patch = im[y-6:y+h+6,x-6:x+w+6].copy()
    scale = min(1.,300/max(patch.shape[:2]))
    patch = cv.resize(patch,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    h,w = patch.shape[:2]
    border = max(1,round(6*scale))
    mask = np.zeros((h,w),np.uint8)
    cv.setRNGSeed(seed)
    cv.grabCut(patch,mask,(border,border,w-2*border,h-2*border),None,None,3,cv.GC_INIT_WITH_RECT)
    contours,_ = cv.findContours(mask%2,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    main = max(contours,key=cv.contourArea)
    _,_,mw,mh = cv.boundingRect(main)
    if mw<w*.68 or mh<h*.68 or cv.contourArea(main)<.24*w*h:
        return
    mask.fill(0)
    cv.drawContours(mask,[main],-1,255,-1)
    return patch,mask,c


def scene(obj,bg,rng):
    patch,mask,c = obj
    im,_,(x,y,w,h) = load(bg)
    crops = [im[:max(0,y-8)],im[y+h+8:],im[:,:max(0,x-8)],im[:,x+w+8:]]
    crop = max(crops,key=lambda a:min(a.shape[:2]))
    side = min(crop.shape[:2])
    if side<180:
        return
    x,y = [rng.randint(0,n-side) for n in crop.shape[:2][::-1]]
    canvas = cv.resize(crop[y:y+side,x:x+side],(SIZE,SIZE))
    angle = rng.uniform(-45,45)
    target = rng.randint(140,310)
    h,w = mask.shape
    mat = cv.getRotationMatrix2D((w/2,h/2),angle,target/max(w,h))
    mat[:,2] += [240-w/2,240-h/2]
    m = cv.warpAffine(mask,mat,(480,480))
    p = cv.warpAffine(patch,mat,(480,480))
    a,b,w,h = cv.boundingRect((m>127).astype(np.uint8))
    x,y = rng.randint(12,SIZE-w-12),rng.randint(12,SIZE-h-12)
    alpha = m[b:b+h,a:a+w].astype('float32')/255
    shadow = np.zeros(canvas.shape[:2],np.float32)
    shadow[y+6:y+6+h,x+4:x+4+w] = alpha
    canvas = (canvas*(1-.29*cv.GaussianBlur(shadow,(31,31),6)[:,:,None])).astype('uint8')
    alpha = cv.GaussianBlur(alpha,(5,5),.9)[:,:,None]
    roi = canvas[y:y+h,x:x+w]
    roi[:] = p[b:b+h,a:a+w]*alpha + roi*(1-alpha)
    return canvas,(c,(x+w/2)/SIZE,(y+h/2)/SIZE,w/SIZE,h/SIZE),angle,target


def generate(fold,count):
    with (ROOT/'results/manifest.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['source']=='R' and r['status']=='ok'
              and sum(int(r[k]) for k in ['AluCan','Glass','PET'])==1]
    for folder in ('images','labels'):
        (WORK/folder/'S').mkdir(exist_ok=True,parents=True)
    log=[]
    sheet=np.zeros((5*144,6*144,3),np.uint8)
    if fold in range(1,6):
        group=[r for r in rows if int(r['fold'])==fold]
        rng=random.Random(4200+fold)
        cache={}
        for i in range(count):
            cls=i%3
            options=[r for r in group if int(r[['AluCan','Glass','PET'][cls]])]
            for attempt in range(100):
                source=rng.choice(options)
                bg=rng.choice(group)
                if source['group']==bg['group']:
                    continue
                key=source['file']
                if key not in cache:
                    cache[key]=extract(source,42)
                if cache[key] is None:
                    continue
                sample=scene(cache[key],bg,rng)
                if sample is not None:
                    break
            else:
                raise RuntimeError('No valid pair')
            canvas,box,angle,target=sample
            name=f's{fold}_{i:04d}'
            if not cv.imwrite(str(WORK/'images/S'/(name+'.jpg')),canvas):
                raise OSError(name)
            (WORK/'labels/S'/(name+'.txt')).write_text(' '.join(map(str,box))+'\n')
            log.append(dict(file=name+'.jpg',fold=fold,seed=4200+fold,object=key,
                            background=bg['file'],angle=angle,target=target,cls=cls))
            if i<6:
                sheet[(fold-1)*144:fold*144,i*144:(i+1)*144]=cv.resize(canvas,(144,144))
        print(fold,len(log),flush=True)
    return log,sheet[(fold-1)*144:fold*144]


def main(count):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as pool:
        parts=list(pool.map(generate,range(1,6),[count]*5))
    log=[r for rows,_ in parts for r in rows]
    sheet=np.vstack([im for _,im in parts])
    with (WORK/'candidates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=log[0])
        writer.writeheader()
        writer.writerows(log)
    cv.imwrite(str(ROOT/'results/pilot.jpg'),sheet)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--per-fold',type=int,default=6)
    main(parser.parse_args().per_fold)
