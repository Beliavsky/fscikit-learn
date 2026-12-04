"""Dense MeanShift reference across radius backends, fitting and prediction."""
from pathlib import Path
import argparse, concurrent.futures, copy, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', LOKY_MAX_CPU_COUNT='1')
import numpy as np
import sklearn, scipy
from sklearn.cluster import MeanShift, mean_shift
from threadpoolctl import threadpool_info


def cases():
    for seed,n,p,bw,bins,all_points in itertools.product([7,42],[1,11,37,65,129],
            [1,3,16,17],[.4,1.5,-1.],[False,True],[False,True]):
        mode=(seed+n+p+int(bins)+int(all_points))%4
        yield dict(seed=seed,n=n,p=p,bw=bw,bins=bins,all_points=all_points,mode=mode,
                   explicit=mode in [1,2],max_iter=[0,1,30][(seed+n+p)%3],freq=1,pattern='clusters')
    for n,p,pattern in itertools.product([7,65,129],[1,3,17],
            ['zero','negative_zero','duplicate','boundary','translated','tiny','large']):
        yield dict(seed=42,n=n,p=p,bw=1. if pattern=='boundary' else .4,
            bins=False,all_points=False,mode=0,explicit=False,max_iter=30,freq=1,pattern=pattern)
    for change in [dict(n=0),dict(p=0),dict(bw=0.),dict(bw=-2.),dict(bw=float('nan')),
                   dict(max_iter=-1),dict(freq=0),dict(pattern='nan'),dict(pattern='inf'),dict(pattern='far_seeds')]:
        yield dict(dict(seed=42,n=7,p=3,bw=.4,bins=False,all_points=True,mode=0,
            explicit=False,max_iter=30,freq=1,pattern='clusters'),**change)


def fixture(c):
    rng=np.random.RandomState(c['seed']);n=c['n'];p=c['p']
    x=(np.arange(n)%3)[:,None]*np.arange(1,p+1)[None,:]*4.+rng.normal(scale=.035,size=(n,p))
    q=np.vstack([x[::max(1,n//7)],np.full((1,p),-20.),np.full((1,p),30.)])
    pattern=c['pattern']
    if pattern=='zero':x[:]=0.
    if pattern=='negative_zero':x[:]=-0.
    if pattern=='duplicate':x[1::2]=x[0]
    if pattern=='boundary':x[:]=0.;x[:,0]=np.arange(n)%7
    if pattern=='boundary':q[:]=0.;q[:,0]=np.arange(len(q))*.5-1.
    if pattern=='translated':x+=1.e6;q+=1.e6
    if pattern=='tiny':x*=1.e-160;q*=1.e-160
    if pattern=='large':x*=1.e150;q*=1.e150
    if pattern=='nan':x[0,0]=np.nan
    if pattern=='inf':x[0,0]=np.inf
    seeds=x[[0,n//2,n-1]].copy() if c['explicit'] and n else np.empty((0,p))
    if pattern=='far_seeds':seeds=np.full((2,p),1.e6)
    text=f"{n} {p} {len(q)} {len(seeds)} {c['mode']} {c['bw']:.17g} {c['max_iter']} {int(c['all_points'])} {int(c['bins'])} {c['freq']}\n"
    text+='\n'.join(' '.join(f'{v:.17g}' for v in row) for a in [x,q,seeds] for row in a)+'\n'
    return text,x,q,seeds


def reference(c,x,q,seeds):
    opts=dict(bandwidth=None if c['bw']==-1 else c['bw'],bin_seeding=c['bins'],
              cluster_all=c['all_points'],max_iter=c['max_iter'],min_bin_freq=c['freq'],
              seeds=seeds if len(seeds) else None)
    m=MeanShift(**opts)
    if c['mode']==1:m.fit_predict(x)
    else:m.fit(x)
    if c['mode']==3:m=copy.deepcopy(m);m.fit(x)
    result=dict(centers=m.cluster_centers_.ravel().tolist(),labels=m.labels_.tolist(),
                prediction=m.predict(q).tolist(),state=[m.n_features_in_,m.n_iter_])
    if c['mode']==2:
        centers,labels=mean_shift(x,**opts)
        result.update(functional_centers=centers.ravel().tolist(),functional_labels=labels.tolist())
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);a=ap.parse_args()
    a.report.parent.mkdir(parents=True,exist_ok=True);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(a.executable);configs=list(cases())
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))],stdin=subprocess.DEVNULL)
            r=json.loads(report.read_text());assert p.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['source_sha256']==parts[0]['source_sha256'] and p['executable_sha256']==digest for p in parts)
        result=dict(parts[0],records=records,configurations=len(records),accepted=sum(p['accepted'] for p in parts),
            paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
    else:
        records=[]
        for index,c in enumerate(configs[a.start:a.stop],a.start):
            data,x,q,seeds=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data)
            expected=actual=error=None;differences=[]
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore');expected=reference(c,x,q,seeds)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            p=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            if p.returncode==0 and error is None:
                actual={}
                for line in out.read_text().splitlines():
                    key,*values=line.split();actual[key]=[float(v) for v in values]
                if actual.keys()!=expected.keys():differences.append('keys')
                for key,want in expected.items():
                    got=actual.get(key,[])
                    if np.shape(got)!=np.shape(want):differences.append(key+'_shape')
                    elif 'centers' in key:
                        if not np.allclose(got,want,rtol=3e-12,atol=0. if c['pattern']=='tiny' else 3e-12,equal_nan=True):differences.append(key)
                        elif any(v==w==0 and np.signbit(v)!=np.signbit(w) for v,w in zip(got,want)):differences.append(key+'_zero_sign')
                    elif not np.array_equal(got,want):differences.append(key)
            elif (p.returncode==0)!=(error is None):differences.append('acceptance')
            if p.returncode not in [0,1] or p.returncode==1 and 'fscikit-learn:' not in p.stdout:differences.append('abnormal_exit')
            records.append(dict(index=index,config=c,input_sha256=hashlib.sha256(data.encode()).hexdigest(),
                expected=expected,actual=actual,source_error=error,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,differences=differences))
            if index%200==0:print(index,'/',len(configs),'MeanShift fixtures',flush=True)
        sk=Path(sklearn.__file__).parent;nr=Path(np.__file__).parent
        files=[sk/'cluster/_mean_shift.py',sk/'neighbors/_base.py',sk/'metrics/pairwise.py',sk/'utils/validation.py',
               *sk.glob('neighbors/_kd_tree*.pyd'),*sk.glob('metrics/_pairwise_distances_reduction/*.pyd'),
               *nr.glob('_core/_multiarray_umath*.pyd'),*nr.glob('linalg/_linalg.py'),
               *sk.glob('utils/_cython_blas*.pyd'),*[Path(p['filepath']) for p in threadpool_info()]]
        result=dict(configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']],
            accepted=sum(r['source_error'] is None for r in records),
            paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
            numerical_certificates=0,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
            executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files})
    assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('MeanShift neighbors:',len(result['records']),result['failures'],flush=True);raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
