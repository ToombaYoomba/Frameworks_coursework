"""Check the real folds and verify all six list combinations on actual data."""
import csv
from pathlib import Path

import train

with (train.BASE/'results/manifest.csv').open() as f:
    real=[r for r in csv.DictReader(f) if r['source']=='R' and r['status']=='ok']
assert len({r['digest'] for r in real})==len(real)
assert len({(r['group'],r['fold']) for r in real})==len({r['group'] for r in real})
seen=set()
for fold in range(1,6):
    sets=[]
    for variant in range(1,7):
        _,yaml=train.config(fold,variant,False)
        read=lambda s: set((yaml.parent/(s+'.txt')).read_text().splitlines())
        sets.append(read('train'))
        if variant==1:
            test=read('val')
            assert not seen & test
            seen.update(test)
        assert test==read('val')
    r,rh,small,both,full,all_data=sets
    assert len(r)+len(test)==len(real)
    assert len(rh-r)==len(small-r)==150
    assert small<full and both==rh|small and all_data==rh|full
    with (train.WORK/'quality.csv').open() as f:
        donors={x['file']:(x['object'],x['background']) for x in csv.DictReader(f)}
    with (train.BASE/'results/neural.csv').open() as f:
        ok={x['file'] for x in csv.DictReader(f) if x['decision']=='ok'}
    for series,target in [(small-r,114),(full-r,2800)]:
        assert sum(Path(p).parent.name=='N' for p in series)==target
        assert sum(Path(p).parent.name=='S' for p in series)<=len(series)/4
    for path in full-r:
        if Path(path).parent.name=='N':
            assert Path(path).name in ok
            continue
        assert all(str(train.WORK/'images/R'/n) in r for n in donors[Path(path).name])
assert len(seen)==len(real)
print('OK')
