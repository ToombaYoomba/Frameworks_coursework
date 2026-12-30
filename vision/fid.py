"""FID on the 3710 real frames and each full synthetic set, plus one t-SNE."""
from pathlib import Path
import csv
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent
result=base/'results'
features=np.load(base/'work/features.npz')
names=features['names']
idx={name:i for i,name in enumerate(names)}
x=features['x'].astype('float64')
assert x.shape==(len(idx),2048) and np.isfinite(x).all()
real=x[np.char.startswith(names,'R/')]
assert len(real)==3710
mu=real.mean(axis=0)
cov=np.cov(real,rowvar=False)
v,q=np.linalg.eigh(cov)
root=(q*np.sqrt(v.clip(min=0)))@q.T
with (result/'mix.csv').open() as f:
    mix=list(csv.DictReader(f))
with (result/'fid.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['fold','real_n','synthetic_n','fid'])
    for k in range(1,6):
        keys=[r['source']+'/'+r['file'] for r in mix if int(r['fold'])==k]
        assert len(keys)==len(set(keys))==3710
        synth=x[[idx[key] for key in keys]]
        c=np.cov(synth,rowvar=False)
        tr=np.sqrt(np.linalg.eigvalsh(root@c@root).clip(min=0)).sum()
        score=((mu-synth.mean(axis=0))**2).sum()+np.trace(cov)+np.trace(c)-2*tr
        writer.writerow([k,len(real),len(synth),score])
        print(k,score,flush=True)
rng=np.random.default_rng(42)
samples=[]
for prefix in ['R/','N/','S/']:
    pool=[idx[n] for n in (names if prefix=='R/' else keys) if n.startswith(prefix)]
    samples.extend(rng.choice(pool,600,replace=False))
reduced=PCA(n_components=50,random_state=42).fit_transform(x[samples])
y=TSNE(perplexity=30,init='pca',random_state=42,learning_rate='auto').fit_transform(reduced)
fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained')
for group,title,color in zip(np.split(y,3),['Исходные','SDXL Turbo','Copy-Paste'],['#17627d','#d86a24','#5b4397']):
    ax.scatter(*group.T,s=10,c=color,label=title,alpha=.72,linewidths=0)
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0))
ax.axis('off')
fig.savefig(result/'tsne.png',dpi=180)
