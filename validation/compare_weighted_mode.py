"""Numeric weighted_mode ranks, broadcasts, exact groups and quiet IEEE values."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.utils.extmath import weighted_mode

DTYPES=[np.float64,np.int32,np.int64,np.bool_,np.float32]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    shapes=[(),(7,),(31,),(5,3),(17,1),(1,7),(9,17),(1,1)]
    for seed,kind,shape in itertools.product([0,7,42],range(5),shapes):
        rng=np.random.RandomState(seed+71);size=int(np.prod(shape)) if shape else 1
        labels=np.array([-7,0,2,9],dtype=DTYPES[kind])
        if kind==2:labels=np.array([-2**63,-2**53-1,2**53,2**53+1,2**63-1],np.int64)
        a=labels[rng.randint(len(labels),size=size)].reshape(shape)
        axes=[None] if not shape else [0,-1,None] if len(shape)==1 else [0,1,-1,-2,None]
        forms=[np.array(2.),rng.choice([-3.,0.,.25,1.,2.],size=shape),np.array([1.])]
        if len(shape)==1:
            forms += [np.asarray(forms[1])[None,:],np.ones((1,1))]
        if len(shape)==2:
            forms += [rng.choice([-2.,0.,1.,3.],size=(shape[0],1)),
                      rng.choice([-2.,0.,1.,3.],size=shape[1]),np.ones((1,shape[1]))]
        for axis,form in itertools.product(axes,range(len(forms))):
            wk=(kind+form+seed)%5;w=np.asarray(forms[form],dtype=DTYPES[wk])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:weighted_mode(a,w,axis=axis)
                except ValueError:continue
            yield dict(seed=seed,kind=kind,weight_kind=wk,axis=axis,form=form),a,w
    for shape,axis in itertools.product([(13,), (9,3),(1,17),(17,1)],[0,-1,None]):
        for variant in range(8):
            rng=np.random.RandomState(variant+917)
            a=rng.choice([-np.inf,-2.,0.,1.,np.inf,np.nan],size=shape)
            w=rng.choice([-3.,0.,.5,2.,np.inf,-np.inf,np.nan],size=shape)
            if variant==0:a[:]=np.nan
            if variant==1:w[:]=-1
            if variant==2:w[:]=0
            if variant==3:a[:]=7;w[:]=np.inf
            if variant==4:a[:]=7;w.flat[0]=np.inf;w.flat[-1]=-np.inf
            yield dict(kind=0,weight_kind=0,axis=axis,special='ieee',variant=variant),a,w
    for n,p,axis in itertools.product([7,8,9,127,128,129],[1,2,3,9],[0,1,None]):
        rng=np.random.RandomState(n+p);a=rng.randint(-1,3,size=(n,p))
        w=rng.choice([1.e16,-1.e16,1.,-1.,.25],size=(n,p))
        yield dict(kind=1,weight_kind=0,axis=axis,special='reduction_order',n=n,p=p),a,w
    for axis in [0,1,None]:
        a=np.array([[1.,np.nextafter(1.,2),-0.],[np.nextafter(1.,0),0.,1.]])
        w=np.array([[1.e308,1.e308,-1.e308],[-1.e308,1.e308,1.e308]])
        yield dict(kind=0,weight_kind=0,axis=axis,special='adjacent_and_overflow'),a,w

def payload(c,a,w):
    ar=a.ndim;n,p=(1,1) if ar==0 else (len(a),1) if ar==1 else a.shape
    wr=w.ndim;wn,wp=(1,1) if wr==0 else (1,len(w)) if wr==1 else w.shape
    lines=[' '.join(map(str,[c['kind'],ar,n,p,c['weight_kind'],wr,wn,wp,99 if c['axis'] is None else c['axis']]))]
    for values,kind,shape in [(a,c['kind'],(n,p)),(w,c['weight_kind'],(wn,wp))]:
        for row in values.reshape(shape):
            lines.append(' '.join(str(int(v)) if kind in [1,2,3] else str(v) for v in row))
    return '\n'.join(lines)+'\n'

def parse(output):
    lines=iter(output.splitlines());result={}
    for line in lines:
        if not line.strip():continue
        name,n,p=line.split();result[name]=np.array([list(map(float,next(lines).split())) for _ in range(int(n))])
        assert result[name].shape==(int(n),int(p))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];warnings_found=[];values=0
    for index,(c,a,w) in enumerate(fixtures()):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');modes,counts=weighted_mode(a,w,axis=c['axis'])
        if caught:warnings_found.append(dict(fixture=index,messages=[str(x.message) for x in caught]))
        wanted=dict(values=np.asarray(modes).reshape(1,1) if np.ndim(modes)<2 else modes,
                    counts=np.asarray(counts).reshape(1,1) if np.ndim(counts)<2 else counts)
        run=subprocess.run([str(exe)],input=payload(c,a,w),capture_output=True,text=True)
        assert run.returncode==0,(index,c,run.stdout[-200:],run.stderr[-3000:])
        actual=parse(run.stdout);assert actual.keys()==wanted.keys()
        for field,expected in wanted.items():
            np.testing.assert_array_equal(actual[field],expected,err_msg=str((index,c,field,a,w)))
            checks.append(dict(fixture=index,field=field,passed=True));values+=expected.size
        configs.append(c)
        if (index+1)%200==0:print(index+1,'weighted_mode fixtures passed',flush=True)
    assert sha(exe)==digest
    root=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        numpy=np.__version__,fixtures=len(configs),comparison_groups=len(checks),compared_values=values,
        configurations=configs,checks=checks,source_warnings=warnings_found,all_values_exact=True,
        source_sha256={'utils/extmath.py':sha(root/'utils/extmath.py')},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'weighted_mode groups passed exactly',flush=True)

if __name__=='__main__':main()
