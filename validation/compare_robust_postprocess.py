"""Source state-driven correction/reweight calls, including cutoff neighbors."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.stats import chi2
from sklearn.covariance import MinCovDet,EllipticEnvelope


def cases():
    for seed,n,p,centered,store,kind,mode in itertools.product([7,42],[1,3,17,65],
            [1,2,5],[False,True],[False,True],[0,1],range(6)):
        yield dict(seed=seed,n=n,p=p,centered=centered,store=store,kind=kind,mode=mode,pattern='random')
    cutoff_widths=list(range(1,33))+[64,65,66,73,74,79,80,82,90,91,92,93,94,95]
    for p,centered,store,kind in itertools.product(cutoff_widths,[False,True],[False,True],[0,1]):
        yield dict(seed=42,n=9,p=p,centered=centered,store=store,kind=kind,mode=1,pattern='cutoff')
    for p,pattern,mode in itertools.product([1,3],['zero_dist','negative_dist','nan_dist','inf_dist',
            'all_inf_dist','zero_raw','nan_raw','empty_dist','ignored_nan','ignored_empty',
            'ignored_width','zero_width','excluded_nan','included_nan','excluded_inf','included_inf'],[0,1,2,3]):
        yield dict(seed=7,n=7,p=p,centered=False,store=True,kind=0,mode=mode,pattern=pattern)
    for n,p,centered,store,kind,mode in itertools.product([7,35,101],[1,2,5],
            [False,True],[False,True],[2,3],range(6)):
        yield dict(seed=42,n=n,p=p,centered=centered,store=store,kind=kind,mode=mode,pattern='fit')


def fixture(c):
    rng=np.random.RandomState(c['seed']);n=c['n'];p=c['p'];pattern=c['pattern']
    x=rng.normal(size=(n,p))+np.arange(p)*.3
    raw=np.diag(np.arange(1,p+1,dtype=float))+.1
    dist=np.abs(rng.normal(size=n))*max(1,p)
    support=rng.uniform(size=n)>.2
    if pattern=='cutoff':
        t=chi2.isf(.025,p)
        dist=np.array([np.nextafter(t,-np.inf),t,np.nextafter(t,np.inf),0.,1.,np.nan,np.inf,-np.inf,.25])
    if pattern=='zero_dist':dist[:]=0
    if pattern=='negative_dist':dist[:]=-np.arange(1,n+1)
    if pattern=='nan_dist':dist[0]=np.nan
    if pattern=='inf_dist':dist[0]=np.inf
    if pattern=='all_inf_dist':dist[:]=np.inf
    if pattern=='zero_raw':raw[:]=0;support[0]=False
    if pattern=='nan_raw':raw[0,0]=np.nan
    if pattern=='empty_dist':dist=np.empty(0);support=np.empty(0,dtype=bool)
    if pattern=='ignored_nan':x[:]=np.nan
    if pattern=='ignored_empty':x=np.empty((0,p))
    if pattern=='ignored_width':x=np.empty((0,p+2))
    if pattern=='zero_width':x=np.empty((n,0))
    if pattern in ['excluded_nan','included_nan','excluded_inf','included_inf']:
        x[0,0]=np.nan if 'nan' in pattern else np.inf
        dist[0]=np.inf if pattern.startswith('excluded') else -1.
    data=f"{c['mode']} {len(x)} {x.shape[1]} {len(raw)} {len(dist)} {len(support)} {int(c['centered'])} {int(c['store'])} {c['kind']}\n"
    data+='\n'.join(' '.join(f'{v:.17g}' for v in row) for a in [x,raw] for row in a)+'\n'
    if len(dist):data+=' '.join(f'{v:.17g}' for v in dist)+'\n'
    if len(support):data+=' '.join(str(int(v)) for v in support)+'\n'
    return data,x,raw,dist,support


def reference(c,x,raw,dist,support):
    cls=MinCovDet if c['kind']%2==0 else EllipticEnvelope
    m=cls(assume_centered=c['centered'],store_precision=c['store'])
    p=len(raw);m.raw_covariance_=raw.copy();m.raw_location_=np.zeros(p);m.raw_support_=support.copy()
    m.support_=support.copy();m.dist_=dist.copy();m.covariance_=3*raw;m.location_=np.full(p,3.)
    m.precision_=2*np.eye(p) if c['store'] else None;m.n_features_in_=p
    if c['kind']%2:m.offset_=17.
    if c['kind']>=2:
        m.set_params(random_state=0,support_fraction=1. if p==1 else None)
        m.fit(x)
    result={};mode=c['mode']
    if mode in [0,2,3,5]:result['corrected']=m.correct_covariance(x)
    if mode==3:result['corrected_second']=m.correct_covariance(x)
    if mode in [1,2,4,5]:
        loc,cov,mask=m.reweight_covariance(x)
        result.update(returned_location=loc,returned_covariance=cov,returned_support=mask.astype(int))
    if mode==4:m.reweight_covariance(x)
    if mode==5:result['corrected_after_reweight']=m.correct_covariance(x)
    result.update(location=m.location_,covariance=m.covariance_,support=m.support_.astype(int),dist=m.dist_,
        raw_covariance=m.raw_covariance_,raw_location=m.raw_location_,raw_support=m.raw_support_.astype(int),
        state=[m.n_features_in_,int(m.precision_ is not None)])
    if m.precision_ is not None:result['precision']=m.precision_
    if c['kind']%2:result['offset']=[m.offset_]
    return {k:np.asarray(v).ravel(order='F').tolist() for k,v in result.items()}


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
            result=json.loads(report.read_text());assert p.returncode==bool(result['failures']);return result
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['source_sha256']==parts[0]['source_sha256'] and p['executable_sha256']==digest for p in parts)
        result=dict(parts[0],configurations=len(records),records=records,accepted=sum(p['accepted'] for p in parts),
            paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
    else:
        records=[]
        for index,c in enumerate(configs[a.start:a.stop],a.start):
            data,x,raw,dist,support=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data)
            expected=actual=error=None;differences=[]
            try:
                with warnings.catch_warnings():warnings.simplefilter('ignore');expected=reference(c,x,raw,dist,support)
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
                    elif key in ['state','support','raw_support','returned_support'] or \
                            c['pattern']!='fit' and key in ['offset','raw_location']:
                        if not np.array_equal(got,want,equal_nan=True):differences.append(key)
                    elif not np.allclose(got,want,rtol=3e-7 if c['pattern']=='fit' else 3e-12,
                                         atol=3e-7 if c['pattern']=='fit' else 3e-12,equal_nan=True):differences.append(key)
                    elif any(v==w==0 and np.signbit(v)!=np.signbit(w) for v,w in zip(got,want)):differences.append(key+'_zero_sign')
            elif (p.returncode==0)!=(error is None):differences.append('acceptance')
            if p.returncode not in [0,1] or p.returncode==1 and 'fscikit-learn:' not in p.stdout:differences.append('abnormal_exit')
            records.append(dict(index=index,config=c,input=data,expected=expected,actual=actual,source_error=error,
                returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,differences=differences))
            if index%300==0:print(index,'/',len(configs),'robust postprocess fixtures',flush=True)
        sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent
        files=[sk/'covariance/_robust_covariance.py',sk/'covariance/_empirical_covariance.py',sc/'stats/_continuous_distns.py',
               *sc.glob('special/_ufuncs*.pyd'),*sc.glob('linalg/_flapack*.pyd')]
        result=dict(configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']],
            accepted=sum(r['source_error'] is None for r in records),
            paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
            numerical_certificates=0,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
            executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files})
    assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Robust postprocess:',len(result['records']),result['failures'],flush=True);raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
