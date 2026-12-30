"""Reevaluate last.pt on the identical real fold with paired Gaussian noise."""
import csv
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

BASE=Path(__file__).resolve().parent
OUT=BASE/'results/robustness.csv'


class NoiseValidator(DetectionValidator):
    sigma=0
    fold=0
    def preprocess(self,batch):
        batch=super().preprocess(batch)
        x=batch['img']
        if self.sigma:
            if not hasattr(self,'noise_rng'):
                self.noise_rng=torch.Generator(device=x.device).manual_seed(4200+self.fold)
            eps=torch.randn(x.shape,generator=self.noise_rng,device=x.device)
            batch['img']=(x+eps*(self.sigma/255)).clamp(0,1)
        return batch


def run():
    done=set()
    if OUT.exists():
        with OUT.open() as f:
            done={(int(r['fold']),int(r['variant']),int(r['sigma'])) for r in csv.DictReader(f)}
    with OUT.open('a',newline='') as f:
        writer=csv.writer(f)
        if not f.tell():
            writer.writerow(['fold','variant','sigma','map50','map5095'])
        for fold in range(1,6):
            NoiseValidator.fold=fold
            for variant in range(1,7):
                tag=f'fold{fold}_v{variant}'
                model=YOLO(BASE/'runs'/tag/'weights/last.pt')
                for sigma in (0,15,30):
                    if (fold,variant,sigma) in done:
                        continue
                    NoiseValidator.sigma=sigma
                    metrics=model.val(validator=NoiseValidator,data=str(BASE/'work'/tag/'data.yaml'),
                                      device=0,batch=32,imgsz=416,workers=0,plots=False,
                                      half=False,verbose=False,project=str(BASE/'work'),name='noise',exist_ok=True)
                    writer.writerow([fold,variant,sigma,metrics.box.map50,metrics.box.map])
                    f.flush()


if __name__=='__main__':
    run()
