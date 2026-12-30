"""Summarize actual training lists by fold and enrichment condition."""
from pathlib import Path
import csv
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from train import BASE, WORK

names=['R','R + H','R + S₁₅₀','R + H + S₁₅₀','R + S','R + H + S']
classes=['AluCan','Glass','PET']
cache={}
rows=[]
for fold in range(1,6):
    for variant,name in enumerate(names,1):
        files=(WORK/f'fold{fold}_v{variant}'/'train.txt').read_text().splitlines()
        areas=[]
        counts=[0,0,0]
        for file in files:
            p=Path(file)
            if file not in cache:
                labels=WORK/'labels'/p.parent.name/p.with_suffix('.txt').name
                cache[file]=[list(map(float,x.split())) for x in labels.read_text().splitlines()]
            for c,_,_,w,h in cache[file]:
                counts[int(c)]+=1
                areas.append(100*w*h)
        rows.append(dict(fold=fold,variant=variant,images=len(files),boxes=sum(counts),
                         **dict(zip(classes,counts)),median_area_pct=round(median(areas),4)))
out=BASE/'results'
with (out/'enrichment.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained',sharey=True)
def mean(key):
    return np.array([np.mean([r[key] for r in rows if r['variant']==i]) for i in range(1,7)])
y=np.arange(6)
ax[0].set_yticks(y,names)
ax[0].invert_yaxis()
for axis,key,title in [(ax[0],'images','Кадры в обучении'),(ax[2],'median_area_pct','Медианная площадь рамки, %')]:
    values=mean(key)
    bars=axis.barh(y,values,color='#146e80')
    axis.set_xlim(0,max(values)*1.25)
    axis.bar_label(bars,fmt='%.1f',padding=3)
    axis.set_title(title)
left=np.zeros(6)
for c,color in zip(classes,['#146e80','#e0973d','#56417c']):
    values=100*mean(c)/mean('boxes')
    ax[1].barh(y,values,left=left,color=color,label=c)
    left+=values
ax[1].set_title('Доля рамок по классам, %')
ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=3)
fig.suptitle('Обучающие выборки по шести условиям, средние по пяти фолдам')
fig.savefig(out/'enrichment.png',dpi=180)
