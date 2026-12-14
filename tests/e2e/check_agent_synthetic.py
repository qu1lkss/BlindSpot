"""Синтетические испытания полного цикла v7 без облака и подготовки пользовательских данных."""
import csv
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

from check_search_offline import ROOT, check

FAMILIES = ('tail', 'duplicate', 'joint', 'two_tails', 'rounded', 'null', 'near_copy', 'rare')


def make_bundle(path, family, seed):
    shutil.copytree(ROOT/'examples/binary',path,ignore=shutil.ignore_patterns('.DS_Store'))
    rng = np.random.default_rng(seed)
    n = 2000
    x = rng.normal(size=(n,10)).round(4)
    if family == 'duplicate':
        x[:,5:8] = x[:,[2]]
    elif family == 'near_copy':
        x[:,5] = x[:,2]
        x[:20,5] *= -1
    elif family == 'rounded':
        x[:,2:] = np.clip(np.round(x[:,2:]),0,2)
    elif family == 'rare':
        x[:,2] = (rng.random(n) < .03).astype(float)
    a,b = x[:,2],x[:,3]
    issue = {'tail':a>0.7,'duplicate':a<0,'joint':(a<0)&(b>0),
             'two_tails':abs(a)>.7,'rounded':a==1,'null':np.zeros(n,dtype=bool),
             'near_copy':a>0,'rare':a>0}[family]
    model = ort.InferenceSession(str(path/'model.onnx'),providers=['CPUExecutionProvider'])
    y = model.run(['label'],{'features':x.astype('float32')})[0].reshape(-1)
    y ^= (rng.random(n)<(.08+.28*issue)).astype(y.dtype)
    with (path/'data.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id','target',*[f'x{i}' for i in range(10)]])
        writer.writerows([str(i),label,*row] for i,(label,row) in enumerate(zip(y,x)))


def main():
    def offline(event, _):
        if event in ('socket.connect','socket.getaddrinfo'):
            raise AssertionError('Обращение к сети запрещено')
    sys.addaudithook(offline)
    os.environ['BLINDSPOT_PROFILES'] = os.devnull
    writer = None
    for family in FAMILIES:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'bundle'
            make_bundle(path,family,98127+FAMILIES.index(family))
            for scenario in ('first','mixed'):
                result = check(family,scenario,1234,bundle=path)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout,fieldnames=list(result),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(result)
                sys.stdout.flush()


if __name__=='__main__':
    main()
