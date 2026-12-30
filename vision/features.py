"""Extract standard pytorch-fid Inception pool3 features once for all folds."""
from pathlib import Path
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor
from pytorch_fid.inception import InceptionV3

BASE=Path(__file__).resolve().parent


class Frames(Dataset):
    def __init__(self):
        with (BASE/'results/manifest.csv').open() as f:
            names={'R/'+r['file'] for r in csv.DictReader(f) if r['status']=='ok' and r['source']=='R'}
        with (BASE/'results/mix.csv').open() as f:
            names.update(r['source']+'/'+r['file'] for r in csv.DictReader(f))
        self.files=sorted(names)

    def __len__(self):
        return len(self.files)

    def __getitem__(self,i):
        with Image.open(BASE/'work/images'/self.files[i]) as im:
            x=to_tensor(im.convert('RGB'))
        return torch.nn.functional.interpolate(x[None],size=(299,299),mode='bilinear',align_corners=False)[0]


@torch.inference_mode()
def main():
    dataset=Frames()
    net=InceptionV3([3],resize_input=False).cuda().eval()
    outputs=[]
    for i,batch in enumerate(DataLoader(dataset,batch_size=32,num_workers=2)):
        outputs.append(net(batch.cuda())[0].flatten(1).cpu().numpy())
        if i%40==0:
            print(i*32,len(dataset),flush=True)
    np.savez(BASE/'work/features.npz',names=dataset.files,x=np.vstack(outputs))


if __name__=='__main__':
    main()
