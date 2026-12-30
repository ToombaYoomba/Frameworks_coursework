"""Pack only selected SDXL photos, YOLO annotations and generation records."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
root=Path(__file__).resolve().parent
with (root/'results/mix.csv').open() as f:
    files=sorted({r['file'] for r in csv.DictReader(f) if r['source']=='N'})
assert len(files)==2800
out=root/'work/SDXL_2800.zip'
with ZipFile(out,'w') as z:
    for name in files:
        z.write(root/'work/images/N'/name,'images/'+name)
        label=Path(name).with_suffix('.txt').name
        z.write(root/'work/labels/N'/label,'labels/'+label,compress_type=ZIP_DEFLATED)
    z.writestr('classes.txt','AluCan\nGlass\nPET\n')
    z.write(root/'results/neural.csv','candidates.csv',compress_type=ZIP_DEFLATED)
    z.write(root/'results/neural_sample.jpg','preview.jpg')
with ZipFile(out) as z:
    assert z.testzip() is None and len(z.namelist())==5603
print(out,out.stat().st_size)
