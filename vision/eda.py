"""Rebuild report figures and side-by-side annotations for review."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageOps
from statistics import median

base=Path(__file__).resolve().parent
out=base/'results'
with (out/'manifest.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['status']=='ok']
classes=['AluCan','Glass','PET']
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for k,(source,title,color) in enumerate([('R','Исходные','#146e80'),('H','Ручные','#c64d23')]):
    subset=[r for r in rows if r['source']==source]
    counts=[sum(int(r[c]) for r in subset) for c in classes]
    areas=[]
    for r in subset:
        label=base/'work/labels'/source/(Path(r['file']).stem+'.txt')
        for line in label.read_text().splitlines():
            _,_,_,w,h=map(float,line.split())
            areas.append(w*h*100)
    print(source,counts,sum(counts),median(areas))
    bars=axes[0].bar([i+0.36*k for i in range(3)],[100*n/sum(counts) for n in counts],
                     width=.35,color=color,label=title)
    axes[0].bar_label(bars,labels=counts)
    axes[1].hist(areas,bins=range(0,101,5),weights=[100/len(areas)]*len(areas),
                 histtype='step',linewidth=2,label=title,color=color)
axes[0].set_xticks([.18,1.18,2.18],classes)
axes[0].set_title('Доля рамок по классам, %')
axes[0].set_ylim(0,52)
axes[0].legend(ncol=2)
axes[1].set_title('Распределение площадей рамок')
axes[1].set_xlabel('Площадь рамки относительно кадра, %')
axes[1].set_ylabel('Доля рамок, %')
axes[1].legend()
fig.savefig(out/'eda.png',dpi=180)

canvas=Image.new('RGB',(960,1360),'white')
for i,name in enumerate(['AluCan_051','Glass_023','Glass_025','Glass_028']):
    folder=name.split('_')[0]
    for j,a in enumerate('ab'):
        path=base.parent/'image'
        im=ImageOps.contain(Image.open(path/'selected'/folder/(name+'.jpg')).convert('RGB'),(470,310))
        draw=ImageDraw.Draw(im)
        for line in (path/('annotations_'+a)/folder/(name+'.txt')).read_text().splitlines():
            c,x,y,w,h=map(float,line.split())
            x0,y0=(x-w/2)*im.width,(y-h/2)*im.height
            color=['orange','lime','cyan'][int(c)]
            draw.rectangle((x0,y0,x0+w*im.width,y0+h*im.height),outline=color,width=2)
            draw.text((x0+2,y0+1),classes[int(c)],fill=color,stroke_width=1,stroke_fill='black')
        canvas.paste(im,(480*j+(480-im.width)//2,340*i+24))
        ImageDraw.Draw(canvas).text((480*j+12,340*i+3),name+'   '+a.upper(),fill='black',font_size=16)
canvas.save(out/'review.jpg',quality=92)
