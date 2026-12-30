"""Run the 30 independent detector fits, keeping logs and final epoch results."""
from pathlib import Path
import csv
import ctypes
import os
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
LOG = BASE / 'series_logs'
EPOCHS = 20
BATCH = 32


def run():
    LOG.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    def record(line):
        with (LOG/'progress.txt').open('a', encoding='utf-8') as f:
            print(time.strftime('%Y-%m-%d %H:%M:%S'), line, file=f)
    failures = []
    for fold in range(1, 6):
        for variant in range(1, 7):
            tag = f'fold{fold}_v{variant}'
            output = BASE/'runs'/tag
            summary = LOG/(tag+'.csv')
            if summary.exists():
                continue
            if output.exists():
                record('BLOCKED existing run '+tag)
                failures.append(tag)
                continue
            args = [sys.executable, '-u', str(BASE/'train.py'), '--device', '0',
                    '--fold', str(fold), '--variant', str(variant), '--epochs', str(EPOCHS),
                    '--batch', str(BATCH), '--imgsz', '416', '--model', 'yolo26n.yaml']
            start = time.monotonic()
            record('START '+tag)
            with (LOG/(tag+'.log')).open('ab') as log:
                result = subprocess.run(args,cwd=BASE.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
            elapsed = round(time.monotonic()-start,1)
            path = output/'results.csv'
            try:
                if result.returncode or not (output/'weights/last.pt').is_file():
                    raise RuntimeError(f'exit {result.returncode} or missing last.pt')
                with path.open() as f:
                    rows = list(csv.DictReader(f,skipinitialspace=True))
                if int(rows[-1]['epoch']) != EPOCHS:
                    raise RuntimeError('incomplete epochs')
                data = dict(fold=fold,variant=variant,seconds=elapsed,**rows[-1])
                with summary.open('w',newline='') as f:
                    writer = csv.DictWriter(f,fieldnames=data)
                    writer.writeheader()
                    writer.writerow(data)
                record(f'DONE {tag} {elapsed}s')
            except Exception as e:
                record(f'ERROR {tag} {e}')
                failures.append(tag)
                if len(failures)>=3:
                    raise
    record('FINISHED errors='+str(failures))
    return int(bool(failures))


if __name__=='__main__':
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        sys.exit(run())
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
