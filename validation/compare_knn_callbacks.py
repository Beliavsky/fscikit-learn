"""KNNImputer metric/weight procedures and numeric markers against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.impute import KNNImputer,MissingIndicator
from sklearn import config_context


def cases():
    for seed,n,p,metric,weights in itertools.product([47,81],[7,19],[2,5],range(9),range(10)):
        code=seed+metric+weights
        yield dict(seed=seed,n=n,p=p,metric=metric,weights=weights,marker=[np.nan,0.,-9.][code%3],
                   operation=code%2,keep=bool(code%3==0),add=bool(code%2))
    for n,p,metric,weights in itertools.product([1,7,16,65,129,257],[1,2,5],[0,5,7],[0,1,2,7]):
        yield dict(n=n,p=p,metric=metric,weights=weights,ties=True,keep=True,add=True)
    for metric,weights,marker,memory in itertools.product([0,1,2,6],[2,7],[np.nan,-9.],[0.,.0003,1024.]):
        yield dict(n=19,p=5,metric=metric,weights=weights,marker=marker,memory=memory,add=True)
    for marker,keep,add in itertools.product([np.nan,0.,-9.,1.25,np.inf,-np.inf],[False,True],[False,True]):
        yield dict(n=7,p=3,marker=marker,keep=keep,add=add)
    for marker,nonfinite,metric,weights in itertools.product([np.nan,-9.],['nan','inf'],[0,1],[0,2]):
        yield dict(n=7,p=3,marker=marker,nonfinite=nonfinite,metric=metric,weights=weights)
    for controls in [dict(neighbors=0),dict(neighbors=-1),dict(metric=-1),dict(weights=-1)]:
        yield dict(n=7,p=3,**controls)
    for marker,keep,add in itertools.product([np.nan,0.,-9.,1.25],[False,True],[False,True]):
        yield dict(n=7,p=3,marker=marker,keep=keep,add=add,operation=3)


def fixture(c):
    n,p=c['n'],c['p'];m=9;rng=np.random.RandomState(c.get('seed',47))
    x=np.round(rng.normal(size=(n,p)),2);q=np.round(rng.normal(size=(m,p)),2)
    x[rng.uniform(size=x.shape)<.28]=np.nan;q[rng.uniform(size=q.shape)<.32]=np.nan
    q[0]=np.nan
    if n>1:x[0]=np.arange(p)*.5;x[1]=x[0]
    if p>2:x[:,-1]=np.nan
    if c.get('ties'):
        x=np.arange(n*p,dtype=float).reshape(n,p)%7;q=np.zeros((m,p));q[:,0]=np.nan
        if p>1:x[::3,0]=np.nan
    marker=c.get('marker',np.nan)
    if not np.isnan(marker):x[np.isnan(x)]=marker;q[np.isnan(q)]=marker
    if c.get('nonfinite'):x[-1,0]=np.nan if c['nonfinite']=='nan' else np.inf
    return x,q


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);ap.add_argument('--limit',type=int)
    args=ap.parse_args();args.report.parent.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(args.executable)
    configs=list(cases())
    if args.limit:configs=configs[:args.limit]
    if args.workers>1:
        width=(len(configs)+args.workers-1)//args.workers
        def part(start):
            report=args.report.with_name(args.report.stem+f'_part{start}.json')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--executable',str(args.executable.resolve()),
                 '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))]
            if args.limit:cmd+=['--limit',str(args.limit)]
            proc=subprocess.run(cmd,stdin=subprocess.DEVNULL);data=json.loads(report.read_text())
            assert proc.returncode==bool(data['failures'])
            return data
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for d in parts for r in d['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==binary_hash and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        result=dict(parts[0],configurations=len(records),records=records,
                    accepted=sum(d['accepted'] for d in parts),paired_rejections=sum(d['paired_rejections'] for d in parts),
                    failures=[r['index'] for r in records if r['differences']])
        assert sha(args.executable)==binary_hash
        args.report.write_text(json.dumps(result,indent=2)+'\n');print('KNN callbacks:',len(records),result['failures'],flush=True)
        raise SystemExit(bool(result['failures']))
    records=[]
    for index,c in enumerate(configs[args.start:args.stop],args.start):
        x,q=fixture(c);n,p=x.shape;m=len(q);metric=c.get('metric',0);weights=c.get('weights',0)
        marker=c.get('marker',np.nan);memory=c.get('memory',1024.);operation=c.get('operation',0)
        neighbors=c.get('neighbors',3);keep=c.get('keep',False);add=c.get('add',False)
        text=f'{n} {p} {m} {neighbors} {metric} {weights} {int(keep)} {int(add)} {operation}\n{marker:.17g} {memory:.17g}\n'
        text+='\n'.join(' '.join(f'{v:.17g}' for v in row) for a in [x,q] for row in a)+'\n'
        inp=args.report.with_suffix('.in');out=args.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(args.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        metric_calls=0;weight_shapes=[]
        def distance(a,b,missing_values):
            nonlocal metric_calls
            metric_calls+=1
            valid=~np.isnan(a)&~np.isnan(b) if np.isnan(missing_values) else (a!=missing_values)&(b!=missing_values)
            value=np.abs(a[valid]-b[valid]).sum()*len(a)/valid.sum() if valid.any() else np.nan
            if metric==2:value=np.nan
            if metric==3:value=np.inf
            if metric==4:value=-value
            if metric==5:value=0.
            if metric==6 and valid.any():value+=a[valid].sum()*.1
            if metric==7:value=-0.
            if metric==8 and b[0]==0:value=np.inf
            return value
        def weight(d):
            weight_shapes.append(list(d.shape));w=1/(1+np.abs(d))
            if weights==3:w[:]=0
            if weights==4:w[:]=2*(np.arange(d.shape[1])%2==0)-1
            if weights==5:w[:]=np.nan
            if weights==6:w[:,0]=np.inf
            if weights==7:w=np.arange(1,len(d)+1)[:,None]+np.arange(1,d.shape[1]+1)[None,:]
            if weights==8:w[:]=-0.
            if weights==9:w[:]=np.inf
            return w.astype(float)
        expected=None;error=None;diff=[];native=None
        try:
            with warnings.catch_warnings(),config_context(working_memory=memory):
                warnings.simplefilter('ignore')
                if operation==3:
                    model=MissingIndicator(missing_values=marker,features='all' if keep else 'missing-only',error_on_new=add)
                    model.fit(x);z=model.transform(q)
                    expected=dict(shape=list(z.shape),data=z.astype(float).ravel(order='F').tolist(),features=(model.features_+1).tolist())
                else:
                    model=KNNImputer(n_neighbors=neighbors,metric='nan_euclidean' if metric==0 else 'invalid' if metric<0 else distance,
                        weights='uniform' if weights==0 else 'distance' if weights==1 else 'invalid' if weights<0 else weight,
                        missing_values=marker,keep_empty_features=keep,add_indicator=add)
                    if operation==1:z=model.fit_transform(x)
                    else:model.fit(x);z=model.transform(q)
                    expected=dict(shape=list(z.shape),data=z.ravel(order='F').tolist(),valid=model._valid_mask.astype(int).tolist(),
                        features=(model.indicator_.features_+1).tolist() if add else None)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            lines=out.read_text().splitlines();offset=2 if operation==3 else 3
            native=dict(shape=np.fromstring(lines[0],sep=' ',dtype=int).tolist(),data=np.fromstring(lines[1],sep=' ').tolist())
            native['features']=np.fromstring(lines[offset],sep=' ',dtype=int).tolist()
            if operation!=3:native['valid']=np.fromstring(lines[2],sep=' ',dtype=int).tolist()
            counts=np.fromstring(lines[offset+1],sep=' ',dtype=int).tolist()
            shapes=np.fromstring(lines[offset+2],sep=' ',dtype=int).reshape(-1,2).tolist()
            native.update(metric_calls=counts[0],weight_shapes=shapes)
            if native['shape']!=expected['shape']:diff.append('shape')
            a,b=np.array(native['data']),np.array(expected['data'])
            if a.shape!=b.shape or not np.allclose(a,b,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('values')
            elif not np.array_equal(np.signbit(a[(a==0)&(b==0)]),np.signbit(b[(a==0)&(b==0)])):diff.append('zero_signs')
            if operation!=3 and native['valid']!=expected['valid']:diff.append('valid')
            if expected['features'] is not None and native['features']!=expected['features']:diff.append('features')
            if counts!=[metric_calls,len(weight_shapes)] or shapes!=weight_shapes:diff.append('callback_batches')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=error,native=native,
            differences=diff,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
        if index%250==0:print(index,'/',len(configs),'KNN fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;nproot=Path(np.__file__).parent
    sources=[skroot/'impute/_knn.py',skroot/'impute/_base.py',skroot/'neighbors/_base.py',skroot/'metrics/pairwise.py',
             nproot/'ma/extras.py',nproot/'ma/core.py',*nproot.glob('_core/_multiarray_umath*.pyd'),*nproot.parent.glob('numpy.libs/*.dll')]
    assert sha(args.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(args.executable.resolve()),
        executable_sha256=binary_hash,source_sha256={str(p):sha(p) for p in sources})
    args.report.write_text(json.dumps(report,indent=2)+'\n');print('KNN callbacks:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
