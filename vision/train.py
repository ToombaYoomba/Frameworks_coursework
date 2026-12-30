"""Generate comparable training lists and run a single fold/condition."""
import argparse
import csv
from pathlib import Path
import random
import yaml

BASE=Path(__file__).resolve().parent
WORK=BASE/'work'


def config(fold,variant,smoke):
    with (BASE/'results/manifest.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['status']=='ok']
    def path(r):
        return WORK/'images'/r['source']/(Path(r['file']).stem+'.jpg')
    train=[path(r) for r in rows if r['source']=='R' and int(r['fold'])!=fold]
    val=[path(r) for r in rows if r['source']=='R' and int(r['fold'])==fold]
    manual=[path(r) for r in rows if r['source']=='H']
    if variant in [2,4,6]:
        train+=manual
    if variant>=3:
        with (BASE/'results/mix.csv').open() as f:
            synth=[WORK/'images'/r['source']/r['file'] for r in csv.DictReader(f)
                   if int(r['fold'])==fold and (variant>=5 or r['subset']=='small')]
        expected=(3710,910) if variant>=5 else (150,36)
        if (len(set(synth)),sum(p.parent.name=='S' for p in synth))!=expected or len(synth)!=expected[0]:
            raise ValueError('Invalid synthetic sample size or augmentation share')
        train+=synth
    if smoke:
        train=random.Random(42).sample(train,8)
        val=random.Random(42).sample(val,4)
    if set(train)&set(val):
        raise ValueError('Пересечение train и val')
    tag='smoke' if smoke else f'fold{fold}_v{variant}'
    folder=WORK/tag
    folder.mkdir(parents=True,exist_ok=True)
    for name,paths in [('train',train),('val',val)]:
        for p in paths:
            label=WORK/'labels'/p.parent.name/(p.stem+'.txt')
            if not p.is_file() or not label.is_file():
                raise FileNotFoundError(p)
        (folder/f'{name}.txt').write_text(''.join(f'{p}\n' for p in paths))
    data=folder/'data.yaml'
    data.write_text(yaml.safe_dump(dict(path=str(folder),train='train.txt',val='val.txt',
                                        names=['AluCan','Glass','PET'])))
    print(tag,len(train),len(val))
    return tag,data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,choices=range(1,6),default=1)
    parser.add_argument('--variant',type=int,choices=range(1,7),default=1)
    parser.add_argument('--model',default='yolo26n.yaml')
    parser.add_argument('--device',default=None)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--imgsz',type=int,default=416)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--lists-only',action='store_true')
    a=parser.parse_args()
    if not a.model.endswith('.yaml'):
        parser.error('Для обучения с нуля укажите YAML архитектуры')
    tag,data=config(a.fold,a.variant,a.smoke)
    if a.lists_only:
        return
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(42,deterministic=True)
    model=YOLO(a.model,task='detect')
    model.train(data=str(data),project=str(BASE/'runs'),name=tag,
                optimizer='AdamW',lr0=0.001,pretrained=False,seed=42,deterministic=True,amp=False,
                device=a.device or ('cpu' if a.smoke else '0'),epochs=1 if a.smoke else a.epochs,
                imgsz=128 if a.smoke and not a.device else a.imgsz,batch=4 if a.smoke else a.batch,
                workers=0 if a.smoke else 4,plots=not a.smoke,patience=0,
                mosaic=0,fliplr=0,scale=0,translate=0,hsv_h=0,hsv_s=0,hsv_v=0,
                close_mosaic=0)


if __name__=='__main__':
    main()
