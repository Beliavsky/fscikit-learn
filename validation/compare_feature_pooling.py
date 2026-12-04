"""FeatureAgglomeration pooling/callback/inverse reference with canonical IDs."""
from pathlib import Path
import argparse,concurrent.futures,copy,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from sklearn.cluster import FeatureAgglomeration


class CanonicalFeatures(FeatureAgglomeration):
    def fit(self,x,y=None):
        super().fit(x,y)
        order=sorted(np.unique(self.labels_),key=lambda k:np.flatnonzero(self.labels_==k)[0])
        original=self.labels_.copy()
        for code,label in enumerate(order):self.labels_[original==label]=code
        return self


def cases():
    for seed,n,p,link,pool in itertools.product([13,82],[1,3,7,31],[2,5,9],range(4),range(7)):
        mode=(seed+n+p+link+pool)%4
        yield dict(seed=seed,n=n,p=p,m=3,k=min(3,p),link=link,pool=pool,mode=mode,extra=pool%2)
    for p,pool,pattern in itertools.product([2,5,9,129],range(7),
            ['overflow','tiny','zero','signed_zero','negative_zero','cancellation','nan','inf','empty']):
        yield dict(seed=31,n=7,p=p,m=3 if pattern!='empty' else 0,k=1 if pool%2 else min(3,p),
                   link=0,pool=pool,mode=0,extra=0,pattern=pattern)
    for pool,mode in itertools.product(range(3,7),[2,3,4]):
        yield dict(seed=13,n=7,p=9,m=3,k=3,link=3,pool=pool,mode=mode,extra=2)
    for n,p,k in [(0,3,2),(1,1,1),(7,5,0),(7,5,6)]:
        yield dict(seed=31,n=n,p=p,m=3,k=k,link=0,pool=3,mode=0,extra=0)


def fixture(c):
    rng=np.random.RandomState(c['seed']);n=c['n'];p=c['p'];m=c['m']
    x=rng.normal(size=(n,p))*np.arange(1,p+1)+np.arange(p)*.3
    q=rng.normal(size=(m,p))*.7+.137;pattern=c.get('pattern')
    if pattern=='overflow':q[:]=1.e308
    if pattern=='tiny':q[:]=np.nextafter(0.,1.)
    if pattern=='zero':q[:]=0
    if pattern=='negative_zero':q[:]=-0.
    if pattern=='signed_zero':q[:]=-0.;q[:,::2]=0.
    if pattern=='cancellation':
        q[:]=1.;q[:,::3]=1.e16;q[:,1::3]=-1.e16
    if pattern=='nan':q[0,0]=np.nan
    if pattern=='inf':q[0,0]=np.inf
    text=f"{n} {p} {m} {c['k']} {c['link']+1} {c['pool']} {c['mode']} {c['extra']}\n"
    text+='\n'.join(' '.join(f'{v:.17g}' for v in row) for row in x)+'\n'
    text+='\n'.join(' '.join(f'{v:.17g}' for v in row) for row in q)+'\n'
    return text,x,q


def reference(c,x,q):
    history=[];pool=c['pool'];mode=c['mode']
    def callback(group,axis):
        assert axis==1;history.append(group.copy());call=len(history)
        if pool==3:
            values=np.zeros(len(group))
            for j in range(group.shape[1]):values=values+float(j+1)*group[:,j]
            return values
        if pool==4:return np.max(group,axis=1)-np.min(group,axis=1)
        if pool==5:return group[:,0]+float(call)*.001+float(group.shape[1])
        return np.full(len(group),{1:np.nan,2:np.inf,0:-np.inf}[call%3])
    function=[np.mean,np.median,np.max][pool] if pool<3 else callback
    model=CanonicalFeatures(n_clusters=c['k'],linkage=['ward','single','complete','average'][c['link']],
                            pooling_func=np.mean if mode==4 else function).fit(x)
    assert not history
    if mode==2:model=copy.copy(model)
    if mode==3:model.fit(x)
    if mode==4:model.pooling_func=function
    z=model.fit_transform(x) if mode==1 else model.transform(q)
    inverse_input=np.column_stack([z,np.full((len(z),c['extra']),17.)]) if c['extra'] else z
    expected=dict(labels=model.labels_.tolist(),shape=list(z.shape),pooled=z.ravel(order='F').tolist(),
        inverse=model.inverse_transform(inverse_input).ravel(order='F').tolist(),
        vector=model.inverse_transform(inverse_input[0]).tolist(),calls=[len(history)])
    expected.update({f'group{i+1}':group.ravel(order='F').tolist() for i,group in enumerate(history)})
    return expected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(a.executable);configs=list(cases())
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),'--report',str(report),
                '--start',str(start),'--stop',str(min(start+width,len(configs)))],stdin=subprocess.DEVNULL)
            r=json.loads(report.read_text());assert p.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==digest and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        result=dict(parts[0],records=records,configurations=len(records),accepted=sum(p['accepted'] for p in parts),
            paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
        print('Feature pooling:',len(records),result['failures'],flush=True);raise SystemExit(bool(result['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        text,x,q=fixture(c);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        native=expected=error=None;differences=[]
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');expected=reference(c,x,q)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        p=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        if p.returncode==0 and error is None:
            native={}
            for line in out.read_text().splitlines():
                key,*values=line.split();native[key]=[float(v) for v in values]
            if native.keys()!=expected.keys():differences.append('keys')
            for key,want in expected.items():
                actual=native.get(key,[])
                if np.shape(actual)!=np.shape(want):differences.append(key+'_shape');continue
                if key in ['labels','shape','calls'] or key.startswith('group'):
                    if not np.array_equal(actual,want):differences.append(key)
                elif not np.allclose(actual,want,rtol=3e-12,atol=3e-12,equal_nan=True):differences.append(key)
                elif any(v==w==0 and np.signbit(v)!=np.signbit(w) for v,w in zip(actual,want)):differences.append(key+'_zero_sign')
        elif (p.returncode==0)!=(error is None):differences.append('acceptance')
        if p.returncode not in [0,1] or p.returncode==1 and 'fscikit-learn:' not in p.stdout:differences.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
            returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,differences=differences))
        if index%500==0:print(index,'/',len(configs),'feature pooling fixtures',flush=True)
    sk=Path(sklearn.__file__).parent;sc=Path(scipy.__file__).parent;np_root=Path(np.__file__).parent
    files=[sk/'cluster/_feature_agglomeration.py',sk/'cluster/_agglomerative.py',sk/'utils/validation.py',
        *sk.glob('cluster/_hierarchical_fast*.pyd'),*sc.glob('cluster/_hierarchy*.pyd'),*np_root.glob('_core/_multiarray_umath*.pyd')]
    assert sha(a.executable)==digest
    result=dict(configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']],
        accepted=sum(r['source_error'] is None for r in records),paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,numerical_certificates=0,
        binding_adaptation='Source labels are canonicalized to first-feature order, preserving existing native cluster IDs.',
        executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Feature pooling:',len(records),result['failures'],flush=True)
    raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
