"""Public dense/CSR/callable distance dispatch against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.metrics import pairwise_distances
from compare_kernel_sparse import raw

NAMES=['euclidean','l2','l1','manhattan','cityblock','sqeuclidean','chebyshev','minkowski',
       'cosine','nan_euclidean','haversine','braycurtis','canberra','correlation','hamming',
       'dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath','yule',
       'matching','seuclidean','mahalanobis','precomputed','wminkowski','bad']


def cases():
    for seed,p,metric,storage,csr_kind in itertools.product([31,82],[1,2,9],range(28),range(10),[0,2]):
        yield dict(seed=seed,p=p,metric=metric,storage=storage,csr_kind=csr_kind)
    for metric,storage,kind,power in itertools.product([7],range(10),[0,2],[0.,-0.,-1.,.5,1.,2.,3.5,np.inf,-np.inf,np.nan]):
        yield dict(p=3,metric=metric,storage=storage,csr_kind=kind,power=power)
    for metric,storage,nonfinite,ensure in itertools.product(range(28),[0,1,2,3,4,5,6,7],['nan','inf'],[-99,0,1,2]):
        yield dict(p=2,metric=metric,storage=storage,nonfinite=nonfinite,ensure=ensure)
    for metric,storage,finite in itertools.product([0,7,15,25,100],range(10),[3,4,5]):
        yield dict(p=2,metric=metric,storage=storage,ensure=finite)
    for metric,storage,force,ensure in itertools.product([0,7,15,25,100],[0,1,4,5],[0,1,2,5],[-99,0,2]):
        yield dict(p=2,metric=metric,storage=storage,force=force,ensure=ensure)
    for metric,storage in itertools.product(range(100,107),range(10)):
        yield dict(p=3,metric=metric,storage=storage)
        yield dict(p=3,metric=metric,storage=storage,nonfinite='nan',ensure=0)
    for storage,weights,power in itertools.product([0,4,6,8],['positive','zero','negative','nan','inf','short'],[.5,2.,np.inf]):
        yield dict(p=3,metric=7,storage=storage,weights=weights,power=power)
    for storage,metric,param in itertools.product([0,4,6,8],[23,24],['valid','zero','negative','nan','short']):
        # SciPy's VI conversion does not validate its buffer dimensions. Test
        # the native square-matrix guard separately, without an unsafe C read.
        if metric==24 and param=='short':continue
        yield dict(p=3,metric=metric,storage=storage,parameter=param)
    for metric,storage,squared in itertools.product([0,1,5,7,9],range(10),[False,True]):
        yield dict(p=2,metric=metric,storage=storage,squared=squared)
    for storage,style in itertools.product(range(10),['row','column','wrong','nonfinite']):
        yield dict(p=3,metric=0,storage=storage,norms=style)
    for storage in range(10):
        yield dict(p=2,metric=25,storage=storage,negative=True)
        yield dict(p=2,metric=25,storage=storage,negative=True,nonfinite='nan',ensure=0)
        yield dict(p=2,metric=9,storage=storage,missing=0.)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--limit',type=int)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int)
    ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args();args.report.parent.mkdir(parents=True,exist_ok=True)
    executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest()
    records=[];configs=list(cases())
    if args.limit:configs=configs[:args.limit]
    if args.workers>1:
        assert args.start==0 and args.stop is None
        width=(len(configs)+args.workers-1)//args.workers
        def partition(start):
            path=args.report.with_name(args.report.stem+f'_part{start}.json')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--executable',str(args.executable.resolve()),
                 '--report',str(path),'--start',str(start),'--stop',str(min(start+width,len(configs)))]
            if args.limit:cmd+=['--limit',str(args.limit)]
            p=subprocess.run(cmd)
            assert p.returncode in [0,1] and path.exists(),(start,p.returncode)
            result=json.loads(path.read_text())
            assert p.returncode==bool(result['failures']),'child failed without a matching report'
            return result
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            parts=list(pool.map(partition,range(0,len(configs),width)))
        source_hashes=parts[0]['source_sha256']
        assert all(p['source_sha256']==source_hashes and p['executable_sha256']==executable_sha256 for p in parts)
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        report=dict(parts[0],configurations=len(records),accepted=sum(p['accepted'] for p in parts),
                    paired_rejections=sum(p['paired_rejections'] for p in parts),records=records,
                    failures=[r['index'] for r in records if r['differences']])
        assert executable_sha256==hashlib.sha256(args.executable.read_bytes()).hexdigest()
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print('Pairwise dispatch',len(records),'configurations, failures',report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    for index,c in enumerate(configs[args.start:args.stop],start=args.start):
        p=c['p'];n=7;m=3;metric=c['metric'];storage=c['storage'];rng=np.random.RandomState(c.get('seed',31))
        x=rng.normal(size=(n,p))*.4;y=rng.normal(size=(m,p))*.4;x[abs(x)<.2]=0;y[abs(y)<.2]=0;x[0]=0
        if storage>=4:m=n;y=x.copy()
        if metric==25:
            x=np.abs(x@x.T);p=n
            y=np.ones((m,2))
            if storage in [4,5,6,7]:y=x.copy()
        if c.get('negative'):x[0,0]=-1
        if c.get('nonfinite'):x[-1,0]=np.nan if c['nonfinite']=='nan' else np.inf
        if storage in [8,9] and metric!=25:y=x.copy()
        csr_kind=c.get('csr_kind',0)
        def sparse(a):
            if csr_kind==2:return raw(a)
            if csr_kind==1:
                rows=np.repeat(np.arange(len(a)),a.shape[1]);cols=np.tile(np.arange(a.shape[1]),len(a))
                return csr_matrix((a.ravel(),(rows,cols)),shape=a.shape)
            return csr_matrix(a)
        sx,sy=sparse(x),sparse(y)
        train=x if storage in [0,3,4,6,8] else sx
        query=y if storage in [0,2,8] else sy
        if storage in [4,5]:query=None
        if storage in [6,7]:query=train
        ef,ff=c.get('ensure',-99),c.get('force',-99)
        finite={0:False,1:True,2:'allow-nan',3:'bad',4:1,5:'deprecated'}
        opts={};mask=0;wv=vv=vi=nx=ny=None;power=c.get('power',2.);missing=c.get('missing',np.nan)
        if 'power' in c:opts['p']=power;mask|=1
        if 'squared' in c:opts['squared']=c['squared'];mask|=2
        if 'weights' in c:
            wv=np.array([.5,1.,2.]);typ=c['weights']
            if typ=='zero':wv[:]=0
            if typ=='negative':wv[0]=-1
            if typ=='nan':wv[0]=np.nan
            if typ=='inf':wv[0]=np.inf
            if typ=='short':wv=wv[:2]
            opts['w']=wv;mask|=4
        if 'parameter' in c:
            typ=c['parameter'];vv=np.array([1.,2.,3.]) if metric==23 else None
            vi=np.array([[1.,.1,0],[.1,2.,0],[0,0,3.]]) if metric==24 else None
            a=vv if vv is not None else vi
            if typ=='zero':a[:]=0
            if typ=='negative':a[:]=-a
            if typ=='nan':a.flat[0]=np.nan
            if typ=='short':
                if vv is not None:vv=vv[:2]
                else:vi=vi[:2]
            if vv is not None:opts['V']=vv;mask|=8
            else:opts['VI']=vi;mask|=16
        if 'missing' in c:opts['missing_values']=missing;mask|=32
        if 'norms' in c:
            nx=(x*x).sum(axis=1);ny=(y*y).sum(axis=1)
            if c['norms']=='wrong':nx=nx[:2]
            if c['norms']=='nonfinite':nx[0]=np.nan
            if c['norms']=='column':nx=nx[:,None];ny=ny[:,None]
            else:nx=nx[None,:];ny=ny[None,:]
            opts.update(X_norm_squared=nx,Y_norm_squared=ny);mask|=192
        if ef!=-99:opts['ensure_all_finite']=finite[ef]
        if ff!=-99:opts['force_all_finite']=finite[ff]
        def shape(a):return (0,0) if a is None else a.shape
        text=f'{n} {p} {m} {y.shape[1]} {storage} {csr_kind} {metric} {mask} {ef} {ff} {int(c.get("squared",False))}\n'
        text+=' '.join(map(str,[0 if wv is None else len(wv),0 if vv is None else len(vv),*shape(vi),*shape(nx),*shape(ny)]))+'\n'
        text+=f'{power:.17g} {missing:.17g}\n'
        for a in [x,y,wv,vv,vi,nx,ny]:
            if a is not None:
                text+='\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.atleast_2d(a))+'\n'
        inp=args.report.with_suffix('.in');out=args.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(args.executable),str(inp),str(out)],capture_output=True,text=True)
        error=None;differences=[];source=None;native=None
        def callback(a,b):
            u=np.asarray(a.toarray() if issparse(a) else a).ravel();v=np.asarray(b.toarray() if issparse(b) else b).ravel()
            if metric==100:return np.abs(u-v).sum()
            if metric==101:return np.dot(u,v)+1+power*(u.sum()-v.sum())
            if metric==102:return -0.
            if metric==103:return np.inf
            if metric==104:return np.nan
            if metric==105:return -np.abs(u-v).sum()
            if metric==106:
                u=u.copy();v=v.copy();u[np.isnan(u)]=0;v[np.isnan(v)]=0
                return np.abs(u-v).sum()
            raise AssertionError(metric)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                expected=pairwise_distances(train,query,metric=callback if metric>=100 else NAMES[metric],**opts)
            if issparse(expected):
                source=dict(sparse=True,shape=expected.shape,indptr=expected.indptr.tolist(),indices=expected.indices.tolist(),data=expected.data.tolist())
            else:source=dict(sparse=False,shape=expected.shape,data=expected.ravel(order='F').tolist())
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            lines=out.read_text().splitlines();head=np.fromstring(lines[0],sep=' ',dtype=int)
            native=dict(sparse=bool(head[0]),shape=head[1:].tolist())
            if native['sparse']!=source['sparse'] or native['shape']!=list(source['shape']):differences.append('storage_or_shape')
            offset=1
            if native['sparse']:
                native['indptr']=(np.fromstring(lines[1],sep=' ',dtype=int)-1).tolist()
                native['indices']=(np.fromstring(lines[2],sep=' ',dtype=int)-1).tolist();offset=3
                if native['indptr']!=source.get('indptr') or native['indices']!=source.get('indices'):differences.append('CSR_structure')
            native['data']=np.fromstring(lines[offset],sep=' ').tolist()
            a=np.asarray(native['data']);b=np.asarray(source['data'])
            if a.shape!=b.shape or not np.allclose(a,b,rtol=3e-12,atol=3e-12,equal_nan=True):differences.append('values')
            elif not np.array_equal(np.signbit(a[(a==0)&(b==0)]),np.signbit(b[(a==0)&(b==0)])):differences.append('zero_signs')
        elif (proc.returncode==0)!=(error is None):differences.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:differences.append('abnormal_native_exit')
        records.append(dict(index=index,config=c,input=text,source=source,source_error=error,native=native,
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=differences))
        if index%1000==0:print(index,'/',len(configs),'distance fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;scroot=Path(scipy.__file__).parent
    sources=[skroot/'metrics/pairwise.py',scroot/'spatial/distance.py',*scroot.glob('spatial/_distance_pybind*.pyd'),
             *scroot.glob('spatial/_distance_wrap*.pyd'),*skroot.glob('metrics/_dist_metrics*.pyd'),
             *Path(np.__file__).parent.glob('_core/_multiarray_umath*.pyd'),
             *Path(np.__file__).parent.parent.glob('numpy.libs/*.dll')]
    assert executable_sha256==hashlib.sha256(args.executable.read_bytes()).hexdigest(),'executable changed during audit'
    report=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,configurations=len(records),
        executable=str(args.executable.resolve()),executable_sha256=executable_sha256,
        accepted=sum(r['source_error'] is None for r in records),paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],records=records,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('Pairwise dispatch',len(records),'configurations, failures',report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
