from pathlib import Path
import csv
import yaml
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
root=out/'training'
names=['Исходные','+ ручные','+ 150 синт.','+ ручные и 150 синт.','+ 3710 синт.','+ ручные и 3710 синт.']
colors=['#133352','#bc5720','#8866ad','#c49005','#00897b','#b33468']
keys=['metrics/mAP50-95(B)','metrics/mAP50(B)','train/box_loss','val/box_loss','metrics/precision(B)','metrics/recall(B)']
fig,axes=plt.subplots(2,2,figsize=(11,7))
summary=[]
for i,name in enumerate(names,1):
    values=[]
    times=[]
    for fold in range(1,6):
        path=root/f'fold{fold}_v{i}'
        args=yaml.safe_load((path/'args.yaml').read_text())
        for k,v in dict(pretrained=False,epochs=20,seed=42,batch=32,imgsz=416,model='yolo26n.yaml',optimizer='AdamW',lr0=.001).items():
            assert args[k]==v,(path,k,args[k])
        rows=list(csv.DictReader((path/'results.csv').open()))
        assert [int(r['epoch']) for r in rows]==list(range(1,21))
        record=next(csv.DictReader(path.with_suffix('.csv').open()))
        assert all(record[k]==rows[-1][k] for k in keys)
        values.append([[float(r[k]) for k in keys] for r in rows])
        times.append(float(record['seconds']))
    data=np.array(values)
    assert np.isfinite(data).all()
    scores=data[:,-1,0]*100
    sd=scores.std(ddof=1)
    margin=t.ppf(.975,4)*sd/np.sqrt(5)
    avg=data.mean(axis=0)
    if i==1:
        baseline=scores
    summary.append([i,name,*(avg[-1,[4,5,1,0]]*100),sd,scores.mean()-margin,scores.mean()+margin,np.mean(scores-baseline),sum(times)/60])
    for j,ax in enumerate(axes.flat):
        ax.plot(range(1,21),avg[:,j]*(100 if j<2 else 1),label=name,color=colors[i-1],lw=1.8)
        ax.set_xticks([1,5,10,15,20])
        ax.grid(alpha=.2)
for ax,label in zip(axes.flat,['mAP50–95, %','mAP50, %','Ошибка локализации на обучении','Ошибка локализации на проверке']):
    ax.set_title(label)
    ax.set_xlabel('Эпоха')
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.1,1,1))
fig.savefig(out/'curves.png',dpi=180)
with (out/'training_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['variant','name','precision_pct','recall_pct','mAP50_pct','mAP50_95_pct','sd_pp','ci95_low','ci95_high','delta_pp','total_min'])
    for row in summary:
        w.writerow(row[:2]+[round(v,5) for v in row[2:]])
