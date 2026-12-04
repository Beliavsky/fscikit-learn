"""Raw FastMCD selection, duplicate/tied data and original-row-order moments."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.linalg import pinvh
from sklearn.covariance import fast_mcd


def cases():
    for n,seed,pattern,fraction in itertools.product([2,3,7,17,33,65,129,257],[0,7],
            ['normal','integers','ramp','constant','duplicates','cancellation'],[0.,.5,.75,1.]):
        yield dict(n=n,p=1,seed=seed,pattern=pattern,fraction=fraction)
    for n,p,seed,fraction in itertools.product([7,17,65],[2,3,5],[0,7],[0.,.75,1.]):
        yield dict(n=n,p=p,seed=seed,pattern='normal',fraction=fraction)
    for n,p in [(2,2),(3,5),(5,8)]:
        yield dict(n=n,p=p,seed=0,pattern='normal',fraction=0.)
    for n,pattern,fraction in itertools.product([8191,8192,8193,16385],['normal','cancellation'],[.5,1.]):
        yield dict(n=n,p=1,seed=7,pattern=pattern,fraction=fraction)
    for n,pattern,fraction in itertools.product([2,17],['signed_zero','tiny','subnormal','overflow_singleton'],[.5,1.]):
        yield dict(n=n,p=1,seed=7,pattern=pattern,fraction=fraction)


def fixture(c):
    rng=np.random.RandomState(c['seed']);n=c['n'];p=c['p'];pattern=c['pattern']
    x=rng.normal(size=(n,p))
    if pattern=='integers':x=rng.randint(-4,5,size=(n,p)).astype(float)
    if pattern=='ramp':x=rng.permutation(np.arange(n,dtype=float)).reshape(n,1)
    if pattern=='constant':x[:]=3.25
    if pattern=='duplicates':x[:]=0;x[n//2:]=rng.normal(size=(n-n//2,p))
    if pattern=='cancellation':x=(rng.randint(-8,9,size=(n,p))*2.**45+rng.normal(size=(n,p)))
    if pattern=='signed_zero':x=np.zeros((n,1));x[::2]=-0.
    if pattern=='tiny':x=np.linspace(-1,1,n).reshape(n,1)*1.e-150
    if pattern=='subnormal':x=np.linspace(-1,1,n).reshape(n,1)*1.e-160
    if pattern=='overflow_singleton':x=np.full((n,1),1.e308)
    data=f"{n} {p} {c['seed']} {c['fraction']:.17g}\n"
    data+='\n'.join(' '.join(f'{v:.17g}' for v in row) for row in x)+'\n'
    return x,data


def singular_certificate(c,x,expected,actual,differences):
    """Certify globally minimal zero determinants; retain the Source differences."""
    if c['p']<=1 or not differences or not set(differences)<= {'location','covariance','support','dist'}:
        return None
    h=int(c['fraction']*len(x)) if c['fraction'] else int(np.ceil((len(x)+c['p']+1)/2))
    if not 1<=h<=c['p']:return None
    evidence=[]
    for result in [expected,actual]:
        loc=np.asarray(result['location']);cov=np.asarray(result['covariance']).reshape((c['p'],c['p']),order='F')
        mask=np.asarray(result['support'],dtype=bool);dist=np.asarray(result['dist'])
        if mask.sum()!=h or not all(np.isfinite(a).all() for a in [loc,cov,dist]):return None
        want_loc=x[mask].mean(0);want_cov=np.atleast_2d(np.cov(x[mask].T,bias=1))
        if not np.allclose(loc,want_loc,rtol=3e-12,atol=3e-12):return None
        if not np.allclose(cov,want_cov,rtol=3e-12,atol=3e-12):return None
        rank=int(np.linalg.matrix_rank(cov));eigen=np.linalg.eigvalsh(cov)
        if rank!=h-1 or eigen[0]<-32*np.finfo(float).eps*c['p']*max(1.,np.max(np.abs(eigen))):return None
        z=x-loc;want_dist=np.sum((z@pinvh(cov))*z,axis=1)
        if not np.allclose(dist,want_dist,rtol=3e-7,atol=3e-7):return None
        evidence.append(dict(support=(np.flatnonzero(mask)+1).tolist(),rank=rank,minimum_eigenvalue=float(eigen[0]),
            location_error=float(np.max(abs(loc-want_loc))),covariance_error=float(np.max(abs(cov-want_cov))),
            distance_error=float(np.max(abs(dist-want_dist)))))
    return dict(reason='Both supports have h<=p, population PSD covariance of rank h-1 and globally minimal determinant zero.',
                limitation='The returned supports and estimates differ from sklearn; this certifies nonuniqueness, not Source equality.',
                h=h,p=c['p'],source=evidence[0],native=evidence[1])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int)
    ap.add_argument('--allow-singular-certificates',action='store_true',
                    help='Keep certified nonunique singular supports as explicit numerical diagnostics.')
    a=ap.parse_args()
    a.report.parent.mkdir(parents=True,exist_ok=True);configs=list(cases())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable)
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs))),
                *(['--allow-singular-certificates'] if a.allow_singular_certificates else [])],stdin=subprocess.DEVNULL)
            result=json.loads(report.read_text());assert p.returncode==bool(result['failures']);return result
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['source_sha256']==parts[0]['source_sha256'] and p['executable_sha256']==digest for p in parts)
        result=dict(parts[0],records=records,configurations=len(records),failures=[i for p in parts for i in p['failures']],
                    source_failures=[r['index'] for r in records if r['differences']],
                    numerical_certificates=sum(p['numerical_certificates'] for p in parts),
                    univariate_bitwise_cases=sum(p['univariate_bitwise_cases'] for p in parts),
                    accepted=sum(p['accepted'] for p in parts),paired_rejections=sum(p['paired_rejections'] for p in parts))
    else:
        records=[]
        for index,c in enumerate(configs[a.start:a.stop],a.start):
            x,data=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data)
            expected=actual=error=None;differences=[]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    loc,cov,mask,dist=fast_mcd(x,support_fraction=c['fraction'] or None,random_state=c['seed'])
                expected=dict(location=loc.tolist(),covariance=cov.ravel(order='F').tolist(),
                              support=mask.astype(int).tolist(),dist=dist.tolist())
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
                    elif key=='support':
                        if not np.array_equal(got,want):differences.append(key)
                    elif c['p']==1 and not np.array_equal(got,want,equal_nan=True):differences.append(key+'_bitwise')
                    elif not np.allclose(got,want,rtol=3e-7,atol=3e-7,equal_nan=True):differences.append(key)
                    elif any(v==w==0 and np.signbit(v)!=np.signbit(w) for v,w in zip(got,want)):differences.append(key+'_zero_sign')
            elif (p.returncode==0)!=(error is None):differences.append('acceptance')
            if p.returncode not in [0,1] or p.returncode==1 and 'fscikit-learn:' not in p.stdout:differences.append('abnormal_exit')
            certificate=singular_certificate(c,x,expected,actual,differences) if expected is not None and actual is not None else None
            records.append(dict(index=index,config=c,input=data,expected=expected,actual=actual,source_error=error,
                returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,differences=differences,singular_certificate=certificate))
            if index%200==0:print(index,'/',len(configs),'FastMCD selection fixtures',flush=True)
        sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent
        files=[sk/'covariance/_robust_covariance.py',sk/'covariance/_empirical_covariance.py',
               *sc.glob('linalg/_flapack*.pyd')]
        result=dict(configurations=len(records),records=records,
            failures=[r['index'] for r in records if r['differences'] and not (a.allow_singular_certificates and r['singular_certificate'])],
            source_failures=[r['index'] for r in records if r['differences']],
            accepted=sum(r['source_error'] is None for r in records),
            paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
            numerical_certificates=sum(bool(r['singular_certificate']) for r in records),
            univariate_bitwise_cases=sum(r['config']['p']==1 and r['source_error'] is None and not r['differences'] and
                all(np.isfinite(v).all() for v in r['expected'].values()) for r in records),
            sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
            executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files})
    assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('FastMCD selection:',len(result['records']),'failures',result['failures'],
          'strict Source differences',result['source_failures'],flush=True);raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
