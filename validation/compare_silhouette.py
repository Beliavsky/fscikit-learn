"""Streamed silhouette metrics, storage, labels and sampling against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.metrics import silhouette_samples,silhouette_score
from compare_pairwise_dispatch import NAMES


def cases():
    for seed,p,metric,storage,kind,memory,op in itertools.product([31,82],[1,2,9],range(28),[0,1],[0,2],[0.,1024.],[0,1]):
        yield dict(seed=seed,p=p,metric=metric,storage=storage,kind=kind,memory=memory,operation=op,label_kind=(metric+storage+seed)%8)
    for metric,storage,kind,memory,op in itertools.product(range(100,108),[0,1],[0,2],[0.,.0001,1024.],[0,1]):
        yield dict(p=3,metric=metric,storage=storage,kind=kind,memory=memory,operation=op)
    for metric,storage,count,seed,memory in itertools.product([0,8,18,24,25,100,101],[0,1],[3,5,7,20],
                                                            [0,1,4294967295],[0.,1024.]):
        yield dict(p=3,metric=metric,storage=storage,sample=count,random_state=seed,memory=memory,operation=1,kind=2)
    for p,kind,label,storage in itertools.product([2,9],[0,2],range(11),[0,1]):
        yield dict(p=p,kind=kind,label_kind=label,storage=storage,memory=0.)
    for metric,storage,params in itertools.product([7,23,24],[0,1],['valid','zero','negative','nan','inf','short']):
        if metric==24 and params=='short':continue # Avoid SciPy's unchecked VI buffer access.
        yield dict(p=3,metric=metric,storage=storage,parameter=params,memory=0.,**(dict(power=.5) if metric==7 else {}))
    for power,memory in itertools.product([0.,-1.,.5,1.,2.,np.inf,-np.inf,np.nan],[0.,1024.]):
        yield dict(p=3,metric=7,power=power,memory=memory)
    for metric,storage,nonfinite,ensure in itertools.product([0,9,15,25,100],[0,1],['nan','inf'],[-99,0,2]):
        yield dict(p=2,metric=metric,storage=storage,nonfinite=nonfinite,ensure=ensure)
    for metric,storage,ef,ff in itertools.product([0,7,25],[0,1],[0,3,4],[-99,0,5]):
        yield dict(p=2,metric=metric,storage=storage,ensure=ef,force=ff)
    for metric,memory,style in itertools.product([0,1,5],[0.,1024.],['row','column','wrong','nonfinite']):
        yield dict(p=3,metric=metric,memory=memory,norms=style)
    for metric,storage,diag in itertools.product([25],[0,1],[0.,1.e-15,1.e-13,-1.e-15]):
        yield dict(p=2,metric=metric,storage=storage,diagonal=diag,kind=2)
    for pattern,metric,storage in itertools.product(['one','unique','singleton','noise','zero'],[0,8,25,106],[0,1]):
        yield dict(p=2,metric=metric,storage=storage,pattern=pattern)
    for size,seed,seed_kind in itertools.product([0,1,2,6,10],[0,-1,4294967296],[0,1,2]):
        yield dict(p=2,operation=1,sample=size,random_state=seed,seed_kind=seed_kind)
    for metric,memory in itertools.product([0,25],[-1.,np.nan,np.inf,1.e308]):
        yield dict(p=2,metric=metric,memory=memory)
    for width,size,storage in itertools.product([4,10],[3,5,20],[0,1]):
        yield dict(p=2,metric=25,precomputed_width=width,operation=1,sample=size,storage=storage)
    yield dict(p=2,short_labels=True)
    for metric,storage,squared,memory in itertools.product([0,1,5,7,9,25],[0,1],[False,True],[0.,1024.]):
        yield dict(p=2,metric=metric,storage=storage,squared=squared,memory=memory)
    for storage,metric,memory in itertools.product([0,1],[0,9],[0.,1024.]):
        yield dict(p=3,storage=storage,metric=metric,missing=0.,memory=memory)


def fixture(c):
    n=7;p=c['p'];rng=np.random.RandomState(c.get('seed',31));x=rng.normal(size=(n,p))*.4
    x[abs(x)<.2]=0;x[0]=0
    labels=np.array([0,0,1,1,2,2,2])
    pattern=c.get('pattern')
    if pattern=='one':labels[:]=0
    if pattern=='unique':labels=np.arange(n)
    if pattern=='singleton':labels=np.array([0,1,1,2,2,2,2])
    if pattern=='noise':labels=np.array([-1,-1,3,3,9,9,9])
    if pattern=='zero':x[:]=0
    if c.get('metric',0)==25:
        x=np.sqrt(((x[:,None,:]-x[None,:,:])**2).sum(axis=2));np.fill_diagonal(x,c.get('diagonal',0.))
        if 'precomputed_width' in c:
            width=c['precomputed_width'];x=np.pad(x,((0,0),(0,max(0,width-n))))[:,:width]
    if c.get('nonfinite'):x[-1,0]=np.nan if c['nonfinite']=='nan' else np.inf
    if c.get('short_labels'):labels=labels[:-1]
    return x,labels


def raw(a,kind):
    if kind!=2:return csr_matrix(a)
    data=[];cols=[];ptr=[0]
    for row in a:
        for j in range(len(row)-1,-1,-1):
            cols.extend([j]*3);data.extend([.6*row[j],.4*row[j],0.])
        ptr.append(len(cols))
    return csr_matrix((data,cols,ptr),shape=a.shape)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);ap.add_argument('--limit',type=int)
    a=ap.parse_args();a.report.parent.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(a.executable)
    configs=list(cases())
    if a.limit:configs=configs[:a.limit]
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                 '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))]
            if a.limit:cmd+=['--limit',str(a.limit)]
            proc=subprocess.run(cmd,stdin=subprocess.DEVNULL);r=json.loads(report.read_text())
            assert proc.returncode==bool(r['failures']);return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==binary_hash and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        report=dict(parts[0],records=records,configurations=len(records),accepted=sum(p['accepted'] for p in parts),
                    paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==binary_hash
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('Silhouette:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        x,labels=fixture(c);n,p=x.shape;metric=c.get('metric',0);storage=c.get('storage',0);kind=c.get('kind',0)
        operation=c.get('operation',0);label_kind=c.get('label_kind',0);memory=c.get('memory',1024.)
        sample=c.get('sample',-99);seed=c.get('random_state',0);seed_kind=c.get('seed_kind',0)
        ef,ff=c.get('ensure',-99),c.get('force',-99);opts={};mask=0;power=c.get('power',2.);missing=c.get('missing',np.nan)
        w=v=vi=nx=ny=None
        if 'power' in c:opts['p']=power;mask|=1
        if 'squared' in c:opts['squared']=c['squared'];mask|=2
        if 'missing' in c:opts['missing_values']=missing;mask|=32
        if 'parameter' in c:
            param=c['parameter'];paramvec=np.array([.5,1.,2.])
            if param=='zero':paramvec[:]=0
            if param=='negative':paramvec[:]=-paramvec
            if param=='nan':paramvec[0]=np.nan
            if param=='inf':paramvec[0]=np.inf
            if param=='short':paramvec=paramvec[:2]
            if metric==7:w=paramvec;opts['w']=w;mask|=4
            if metric==23:v=paramvec;opts['V']=v;mask|=8
            if metric==24:vi=np.diag(paramvec);opts['VI']=vi;mask|=16
        if 'norms' in c:
            nx=(x*x).sum(axis=1);ny=nx.copy()
            if c['norms']=='wrong':nx=nx[:2]
            if c['norms']=='nonfinite':nx[0]=np.nan
            if c['norms']=='column':nx=nx[:,None];ny=ny[:,None]
            else:nx=nx[None,:];ny=ny[None,:]
            opts.update(X_norm_squared=nx,Y_norm_squared=ny);mask|=192
        finite={0:False,1:True,2:'allow-nan',3:'bad',4:1,5:'deprecated'}
        if ef!=-99:opts['ensure_all_finite']=finite[ef]
        if ff!=-99:opts['force_all_finite']=finite[ff]
        shape=lambda z:(0,0) if z is None else z.shape
        text=f'{n} {p} {storage} {kind} {metric} {mask} {ef} {ff} {int(c.get("squared",False))} {operation} {label_kind} {len(labels)} {seed_kind}\n'
        text+=' '.join(map(str,[0 if w is None else len(w),0 if v is None else len(v),*shape(vi),*shape(nx),*shape(ny)]))+'\n'
        text+=f'{memory:.17g} {power:.17g} {missing:.17g} {sample} {seed}\n'
        text+='\n'.join(' '.join(f'{q:.17g}' for q in row) for row in x)+'\n'+' '.join(map(str,labels))+'\n'
        for z in [w,v,vi,nx,ny]:
            if z is not None:text+='\n'.join(' '.join(f'{q:.17g}' for q in row) for row in np.atleast_2d(z))+'\n'
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        y=labels
        if label_kind==1:y=9007199254740991+labels.astype(np.int64)
        if label_kind==2:y=labels*.5+3.25
        if label_kind==3:y=labels.astype(np.float32)*np.float32(.5)
        if label_kind==4:y=labels!=0
        if label_kind==5:y=np.array([f'cluster{i}' for i in labels])
        if label_kind==6:y=np.array(['a'*(1+abs(i)%4) for i in labels])
        if label_kind==7:y=labels[:,None]
        if label_kind==8:y=labels.astype(float);y[0]=np.nan
        if label_kind==9:y=labels.astype(complex)
        if label_kind==10:y=np.column_stack([labels,labels])
        def callback(u,v):
            u=np.asarray(u.toarray() if issparse(u) else u).ravel();v=np.asarray(v.toarray() if issparse(v) else v).ravel()
            if metric==100:return np.abs(u-v).sum()
            if metric==101:return np.abs(u-v).sum()+.1*u.sum()
            if metric==102:return -0.
            if metric==103:return np.inf
            if metric==104:return np.nan
            if metric==105:return -np.abs(u-v).sum()
            if metric==106:return -1. if np.array_equal(u,v) else 0.
            if metric==107:return -1.
            raise AssertionError(metric)
        expected=None;error=None;native=None;diff=[]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                train=raw(x,kind) if storage else x
                if operation:
                    rs=float(seed) if seed_kind==1 else bool(seed) if seed_kind==2 else seed
                    expected=np.atleast_1d(silhouette_score(train,y,metric=callback if metric>=100 else NAMES[metric],
                        sample_size=None if sample==-99 else sample,random_state=rs,working_memory=memory,**opts))
                else:expected=silhouette_samples(train,y,metric=callback if metric>=100 else NAMES[metric],working_memory=memory,**opts)
        except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            lines=out.read_text().splitlines();native=np.fromstring(lines[1],sep=' ')
            if int(lines[0])!=len(expected) or native.shape!=expected.shape:diff.append('shape')
            elif not np.allclose(native,expected,rtol=3e-12,atol=3e-12,equal_nan=True):diff.append('values')
            elif not np.array_equal(np.signbit(native[(native==0)&(expected==0)]),np.signbit(expected[(native==0)&(expected==0)])):
                diff.append('zero_signs')
        elif (proc.returncode==0)!=(error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=None if expected is None else expected.tolist(),source_error=error,
            native=None if native is None else native.tolist(),returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=diff))
        if index%1000==0:print(index,'/',len(configs),'silhouette fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;scroot=Path(scipy.__file__).parent;nproot=Path(np.__file__).parent
    sources=[skroot/'metrics/cluster/_unsupervised.py',skroot/'metrics/pairwise.py',skroot/'utils/validation.py',
             skroot/'preprocessing/_label.py',scroot/'spatial/distance.py',*scroot.glob('spatial/_distance*.pyd'),
             *nproot.glob('_core/_multiarray_umath*.pyd'),*nproot.parent.glob('numpy.libs/*.dll')]
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,records=records,
        accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in sources})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Silhouette:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
