"""Fix review thresholds on development writers, then run the UJI test split."""
import csv
import hashlib
from pathlib import Path
import re
import string
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata
from audit.ranking import total_curvature, save
from examples import example, uniform, length, DATA
from method import predict
from stress.data import records
from stress.evaluate import verify, paired_indices
from stress.render import jitter, observations, translate

OUT = Path(__file__).resolve().parent / 'results'
URL = 'https://archive.ics.uci.edu/static/public/177/uji+pen+characters+version+2.zip'
DIGEST = '0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90'
ALPHABET = string.ascii_letters + string.digits
SCORES = ('curvature', 'length')


def uji():
    source = DATA / 'uji2.zip'
    if not source.exists():
        DATA.mkdir(exist_ok=True)
        with urlopen(URL, timeout=120) as stream:
            blob = stream.read()
        assert hashlib.sha256(blob).hexdigest() == DIGEST
        source.write_bytes(blob)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == DIGEST
    with ZipFile(source) as archive:
        raw = archive.read('ujipenchars2.txt').decode('latin-1')
    seen = set()
    for block in re.split(r'(?m)^WORD ', raw)[1:]:
        head, *body = block.splitlines()
        key = re.fullmatch(r'([a-zA-Z0-9]) tst_(?:UJI|UPV)_W(\d+)-0([12])', head.strip())
        if not key:
            continue
        char, writer, repeat = key.groups()
        w, j = int(writer), ALPHABET.index(char)*2 + int(repeat)-1
        strokes = []
        for row in body:
            if row.strip().startswith('POINTS'):
                n, coords = row.split('#')
                xy = np.fromstring(coords, sep=' ').reshape(-1, 2)
                assert len(xy) == int(n.split()[1])
                strokes.append(xy)
        assert len(strokes) == int(body[0].split()[1]) and max(map(length, strokes)) > 0
        assert (w,j) not in seen
        seen.add((w,j))
        yield w,j,strokes
    assert len(seen) == 2480 and len({w for w,_ in seen}) == 20


def all_views(w,j,strokes):
    clean,target = example((w+21000, j, strokes))

    b,a,_,_ = clean
    rng = np.random.default_rng([774511,w+21000,j])
    corrupt = rng.random() < .25
    noisy = jitter(clean,rng)
    rng = np.random.default_rng([761030,w+21000,j])
    shift = [(2,0),(-2,0),(0,2),(0,-2)][rng.integers(4)]
    additions = np.argwhere(a & ~b)
    y,x = additions[rng.integers(len(additions))] if len(additions) else (64,64)
    row,col = np.ogrid[:128,:128]
    keep = (row-y)**2+(col-x)**2 > 64
    yield 'standard',noisy if corrupt else clean,target
    yield 'clean',clean,target
    yield 'noise',noisy,target
    yield 'shift',(translate(b,*shift),a,*clean[2:]),target
    yield 'occlusion',(b&keep,a&keep,*clean[2:]),target
    yield 'mixed',(translate(noisy[0],*shift)&keep,noisy[1]&keep,*noisy[2:]),target


def test_views(w,j,strokes):
    yield from (t for t in all_views(w,j,strokes) if t[0] in ('clean','mixed'))


def measurement(w,j,condition,obs,target):
    path = predict(*obs)
    ref = uniform(target,101)
    return dict(writer=w,index=j,condition=condition,curvature=total_curvature(path),
                length=length(path),ref_turn=total_curvature(ref),
                error_px=np.linalg.norm(uniform(path,101)-ref,axis=1).mean())


def calibrate():
    rows = []
    for w,j,strokes in records():
        if w>22:
            break
        if j in paired_indices(w):
            c,obs,target,_ = next(view for view in observations(w,j,strokes,True)
                                  if view[0]=='combined')
            rows.append(measurement(w,j,c,obs,target))
    return rows


def thresholds(rows):
    assert len(rows)==744 and len({int(r['writer']) for r in rows})==12
    return {k:float(np.quantile([float(r[k]) for r in rows],.9,method='lower'))
            for k in SCORES}


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def generate():
    verify()
    dev=calibrate()
    print('Development cutoffs',thresholds(dev),flush=True)
    save('cutoffs',dev,False)
    rows=[measurement(w,j,*view) for w,j,strokes in uji()
          for view in test_views(w,j,strokes)]
    save('uji_raw',rows,False)


def summarize(rows,cut):
    result=[]
    for condition in ('clean','mixed'):
        subset=[r for r in rows if r['condition']==condition]
        def array(k):
            return np.array([float(r[k]) for r in subset])
        assert len(subset)==2480 and len(set(zip(array('writer'),array('index'))))==2480
        assert len(set(array('writer')))==20
        m=array('error_px')>5
        ref=array('ref_turn')
        for key,value in cut.items():
            scores=array(key)
            flags=scores>=value
            pos=m.sum()
            auc=(rankdata(scores)[m].sum()-pos*(pos+1)/2)/(pos*(len(m)-pos))
            # Ordered true curves are used only for retrospective interpretation.
            result.append(dict(condition=condition,score=key,threshold=value,
                observations=len(m),severe=pos,flagged=flags.sum(),caught=(flags&m).sum(),
                remaining=((~flags)&m).sum(),kept=(~flags).sum(),auroc=auc,
                ref_turn_false_positive=np.median(ref[flags&~m]),
                ref_turn_true_negative=np.median(ref[~flags&~m])))
    return result


if __name__=='__main__':
    check='--check' in sys.argv
    if not check:
        generate()
    cut=thresholds(read('cutoffs'))
    rows=read('uji_raw')
    assert len(rows)==4960
    save('uji',summarize(rows,cut),check)
