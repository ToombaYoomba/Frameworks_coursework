"""Pack only frames used by at least one experiment, plus split and provenance records."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import hashlib

BASE=Path(__file__).resolve().parent
WORK=BASE/'work'
OUT=BASE/'results'


def package():
    selected=set()
    splits={}
    for fold in range(1,6):
        for variant in range(1,7):
            folder=WORK/f'fold{fold}_v{variant}'
            for split in ['train','val']:
                files=[Path(line).relative_to(WORK/'images').as_posix()
                       for line in (folder/(split+'.txt')).read_text().splitlines()]
                assert len(files)==len(set(files))
                selected.update(files)
                splits[f'{folder.name}/{split}.txt']=''.join('images/'+s+'\n' for s in files)
    folder=WORK/'submission'
    folder.mkdir(exist_ok=True)
    file=folder/'drinking_waste.zip'
    with ZipFile(file,'w') as archive:
        for name in sorted(selected):
            im=WORK/'images'/name
            label=(WORK/'labels'/name).with_suffix('.txt')
            assert im.is_file() and label.stat().st_size>0
            archive.write(im,'vision/work/images/'+name)
            archive.write(label,'vision/work/labels/'+str(Path(name).with_suffix('.txt')),compress_type=ZIP_DEFLATED)
        for key,data in splits.items():
            archive.writestr('vision/work/splits/'+key,data,compress_type=ZIP_DEFLATED)
        archive.writestr('vision/work/classes.txt','AluCan\nGlass\nPET\n')
        for p in [BASE.parent/'image/sources.csv',WORK/'quality.csv',OUT/'neural.csv',OUT/'manifest.csv',OUT/'mix.csv']:
            archive.write(p,p.relative_to(BASE.parent),compress_type=ZIP_DEFLATED)
        archive.writestr('README.txt',"""Распакуйте в корень репозитория. Списки splits содержат пути относительно vision/work.
R — исходные, H — ручные, N — SDXL Turbo, S — Copy-Paste. В архиве объединение пяти фолдов.
Для запуска train.py восстанавливает абсолютные пути по manifest.csv и mix.csv.
YOLO TXT содержит класс, центр x и y, ширину и высоту в долях кадра.
Исходные изображения Drinking Waste (Arkadiy Serezhkin, CC0 по карточке проекта)
https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification
Источники и лицензии H в image/sources.csv, selected=yes. Протоколы синтеза включают и отбракованные кадры.
""")
    with ZipFile(file) as z:
        assert z.testzip() is None
        print(len(selected),'frames',file.stat().st_size,'bytes')


if __name__=='__main__':
    package()
