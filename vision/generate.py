"""SDXL Turbo candidates and saliency-based candidate boxes for Drinking Waste."""
import argparse
import csv
from pathlib import Path
import random
import time
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
REV = '71153311d3dbb46851df1931d3ca6e939de83304'
OBJECTS = [
    ['red aluminum soda can','dented silver aluminum drink can','green aluminum beer can','crushed aluminum soft drink can','blue aluminium beverage can'],
    ['empty amber glass beer bottle','long neck green glass wine bottle','dark brown glass beer bottle','clear glass beer bottle','empty green glass beer bottle'],
    ['empty transparent PET plastic water bottle with blue screw cap','crumpled clear plastic water bottle','ribbed plastic water bottle with blue label','disposable clear PET soda bottle with red plastic cap']]
FLOORS = ['a weathered wooden deck','grey concrete pavement','a pale wood floor','short grass',
          'a grey carpet','a kitchen tile floor','a wooden tabletop','dark asphalt','a light grey table']
cv.setNumThreads(3)


def prompt(i):
    rng = random.Random(i+731)
    thing = rng.choice(OBJECTS[i%3])
    floor = rng.choice(FLOORS)
    view = rng.choice(['overhead view','top down view','high angle view'])
    light = rng.choice(['overcast daylight','natural light','soft sunlight','diffuse lighting'])
    return (f'{view} smartphone photo of a single {thing} lying on its side on {floor}, '
            f'wide shot, entire object in the middle, lots of empty space around, {light}, realistic snapshot')


def segment(net, rgb):
    x = cv.resize(rgb,(320,320)).astype('float32') / 255.
    x = (x - np.float32([.485,.456,.406])) / np.float32([.229,.224,.225])
    net.setInput(cv.dnn.blobFromImage(x))
    prob = net.forward()[0,0]
    mask = (cv.resize(prob,(512,512))>.5).astype('uint8')
    n,_,stats,_ = cv.connectedComponentsWithStats(mask)
    if n<2:
        return 'empty',None
    first,*rest = sorted(stats[1:],key=lambda s:-int(s[4]))
    x,y,w,h,area = map(int,first)
    if rest and rest[0][4]>.12*area:
        return 'multiple',None
    if min(x,y,512-x-w,512-y-h)<4:
        return 'border',None
    if not .012<w*h/512**2<.58 or min(w,h)<32 or area/(w*h)<.22:
        return 'size',None
    return 'candidate',(x,y,w,h)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,default=24)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--steps',type=int,default=2)
    args=parser.parse_args()
    import torch
    from diffusers import StableDiffusionXLPipeline
    folder=BASE/'work/neural'
    folder.mkdir(parents=True,exist_ok=True)
    if any((folder/f"n{i:06d}.jpg").exists() for i in range(args.start,args.start+args.count)):
        raise ValueError("Choose a fresh range of scene IDs")
    net=cv.dnn.readNetFromONNX(str(BASE/'u2netp.onnx'))
    pipe=StableDiffusionXLPipeline.from_pretrained(str(BASE.parent/'turbo'),variant='fp16',
        torch_dtype=torch.float16,local_files_only=True,use_safetensors=True,add_watermarker=False).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    sheet=Image.new('RGB',(6*160,4*160))
    start=time.monotonic()
    with (folder/'log.csv').open('a',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        if f.tell()==0:
            writer.writerow(['file','cls','seed','prompt','revision','steps','status','x','y','w','h'])
        for j in range(0,args.count,args.batch):
            ids=range(args.start+j,args.start+min(j+args.batch,args.count))
            seeds=[970000+i for i in ids]
            gens=[torch.Generator(device='cuda').manual_seed(s) for s in seeds]
            images=pipe([prompt(i) for i in ids],height=512,width=512,num_inference_steps=args.steps,
                        guidance_scale=0.,generator=gens).images
            for i,seed,im in zip(ids,seeds,images):
                name=f'n{i:06d}'
                status,box=segment(net,np.asarray(im))
                im.save(folder/(name+'.jpg'),quality=94)
                if box:
                    x,y,w,h=box
                    (folder/(name+'.txt')).write_text(f'{i%3} {(x+w/2)/512} {(y+h/2)/512} {w/512} {h/512}\n')
                    ImageDraw.Draw(im).rectangle((x,y,x+w-1,y+h-1),outline='lime',width=4)
                writer.writerow([name+'.jpg',i%3,seed,prompt(i),REV,args.steps,status,*(box or ['']*4)])
                pos=(i-args.start)%24
                ImageDraw.Draw(im).text((3,4),str(i)+' '+status,fill='white',stroke_width=2,stroke_fill='black',font_size=28)
                sheet.paste(im.resize((160,160)),(pos%6*160,pos//6*160))
                if pos==23 or i==args.start+args.count-1:
                    sheet.save(folder/f'preview_{i}.jpg',quality=93)
            f.flush()
            if j%48==0 or j+args.batch>=args.count:
                print(i,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=='__main__':
    main()
