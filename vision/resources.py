"""Extract maximum reported reserved GPU memory and annotation times."""
import re,csv,json,zipfile
from pathlib import Path
import numpy as np
import agreement
base=Path(__file__).resolve().parent
out=base/'results'
with zipfile.ZipFile(out/'trainlogs.zip') as archive,(out/'resources.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['fold','variant','peak_logged_reserved_GiB','train_batches'])
    for k in range(1,6):
        for v in range(1,7):
            tag=f'fold{k}_v{v}'
            data=archive.read(tag+'.log').decode(errors='replace')
            mem=re.findall(r'(\d+)/20\s+([0-9.]+)G',data)
            assert len(set(int(e) for e,_ in mem))==20
            n=len((base/'work'/tag/'train.txt').read_text().splitlines())
            writer.writerow([k,v,max(float(a) for _,a in mem),20*((n+31)//32)])
files=[base.parent/'image'/f'export_{k}.json' for k in 'ab']
times=[{t['data']['file']:t['annotations'][0].get('lead_time') for t in json.load(open(p))} for p in files]
a,b=map(agreement.load_ls,files)
pairs=[]
with (out/'annotation_time.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['file','seconds_a','seconds_b','boxes_a','boxes_b'])
    for name in sorted(a):
        writer.writerow([name,times[0][name],times[1][name],len(a[name]),len(b[name])])
        used=set()
        for box,_ in a[name]:
            score,j=max(((agreement.iou(box,z),-i) for i,(z,_) in enumerate(b[name]) if i not in used),default=(0,0))
            if score>=.5:
                used.add(-j)
                pairs.append([box,b[name][-j][0]])
assert len(pairs)==268
with (out/'icc.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['coordinate','ICC_A1'])
    for name,x in zip(['left','top','right','bottom'],np.array(pairs).transpose(2,0,1)):
        n,k=x.shape
        rows=x.mean(1,keepdims=True)
        cols=x.mean(0,keepdims=True)
        mr=k*rows.var(ddof=1)
        mc=n*cols.var(ddof=1)
        me=((x-rows-cols+x.mean())**2).sum()/((n-1)*(k-1))
        writer.writerow([name,(mr-me)/(mr+(k-1)*me+k*(mc-me)/n)])
