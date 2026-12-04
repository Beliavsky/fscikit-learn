"""MissingIndicator dense/CSR policies, raw storage and metadata against sklearn 1.6.1."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.impute import MissingIndicator


def cases():
    for i,(seed,p,fs,qs,kind,features,error,policy) in enumerate(itertools.product(
            [3,81],[1,5,17],[0,1],[0,1],[0,1,2],[0,1],[0,1],[0,1,2])):
        yield dict(seed=seed,p=p,fit_storage=fs,query_storage=qs,kind=kind,features=features,error=error,policy=policy,
                   marker=[np.nan,-9.,0.,.5][(i//2+seed)%4],operation=i%2,names=i%2)
    for features,mutate,fs,qs,policy,marker in itertools.product([0,1],[0,1],[0,1],[0,1],[0,1,2],[np.nan,-9.]):
        yield dict(p=5,features=features,mutate=mutate,fit_storage=fs,query_storage=qs,policy=policy,marker=marker,kind=2,error=0)
    for marker,qmarker,fs,qs,policy in itertools.product([np.nan,-9.],[np.nan,0.,-9.],[0,1],[0,1],[0,1,2]):
        yield dict(p=5,marker=marker,query_marker=qmarker,change=1,fit_storage=fs,query_storage=qs,policy=policy,kind=2,error=0)
    for marker,nonfinite,fs,qs in itertools.product([np.nan,-9.,np.inf,-np.inf],['none','nan','inf'],[0,1],[0,1]):
        yield dict(p=3,marker=marker,nonfinite=nonfinite,fit_storage=fs,query_storage=qs,error=0)
    for fs,qs,policy in itertools.product([0,1],[0,1],[0,1,2]):
        yield dict(p=5,fit_storage=fs,query_storage=qs,policy=policy,names=2)
        yield dict(p=5,fit_storage=fs,query_storage=qs,policy=policy,features=-1)


def fixture(c):
    p=c['p'];rng=np.random.RandomState(c.get('seed',3))
    x=np.round(rng.normal(size=(9,p)),1);y=np.round(rng.normal(size=(4,p)),1)
    x[rng.uniform(size=x.shape)<.25]=np.nan;y[rng.uniform(size=y.shape)<.3]=np.nan
    x[:,0]=1;y[0]=np.nan
    if p>1:x[:,-1]=np.nan
    marker=c.get('marker',np.nan)
    if not np.isnan(marker):x[np.isnan(x)]=marker;y[np.isnan(y)]=marker
    nonfinite=c.get('nonfinite','none')
    if nonfinite!='none':x[-1,0]=np.nan if nonfinite=='nan' else np.inf
    return x,y


def raw(a,kind):
    data=[];indices=[];ptr=[0]
    for row in a:
        for j in range(len(row)-1,-1,-1):
            v=row[j]
            if kind==0 and v==0:continue
            data.append(v);indices.append(j)
            if kind==2:data.extend([-v,0.]);indices.extend([j,j])
        ptr.append(len(data))
    return csr_matrix((np.array(data),np.array(indices,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=a.shape)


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
            p=subprocess.run(cmd,stdin=subprocess.DEVNULL);r=json.loads(report.read_text());assert p.returncode==bool(r['failures'])
            return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['executable_sha256']==binary_hash and p['source_sha256']==parts[0]['source_sha256'] for p in parts)
        report=dict(parts[0],configurations=len(records),records=records,accepted=sum(p['accepted'] for p in parts),
                    paired_rejections=sum(p['paired_rejections'] for p in parts),failures=[r['index'] for r in records if r['differences']])
        assert sha(a.executable)==binary_hash
        a.report.write_text(json.dumps(report,indent=2)+'\n');print('MissingIndicator:',len(records),report['failures'],flush=True)
        raise SystemExit(bool(report['failures']))
    records=[]
    for index,c in enumerate(configs[a.start:a.stop],a.start):
        x,y=fixture(c);n,p=x.shape;m=len(y);fs=c.get('fit_storage',0);qs=c.get('query_storage',0);kind=c.get('kind',0)
        features=c.get('features',0);error=c.get('error',1);policy=c.get('policy',0);operation=c.get('operation',0)
        marker=c.get('marker',np.nan);qmarker=c.get('query_marker',marker);mutate=c.get('mutate',-1)
        change=c.get('change',0);names=c.get('names',0)
        text=f'{n} {p} {m} {fs} {qs} {kind} {features} {error} {policy} {operation} {mutate} {change} {names}\n'
        text+=f'{marker:.17g} {qmarker:.17g}\n'+'\n'.join(' '.join(f'{v:.17g}' for v in row) for b in [x,y] for row in b)+'\n'
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
        proc=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        expected=None;source_error=None;native=None;diff=[]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                train=raw(x,kind) if fs else x;query=raw(y,kind) if qs else y
                model=MissingIndicator(missing_values=marker,features='all' if features==1 else 'invalid' if features<0 else 'missing-only',
                    sparse=['auto',False,True][policy],error_on_new=bool(error))
                if operation==1:result=model.fit_transform(train)
                else:
                    model.fit(train)
                    if mutate>=0:model.features='all' if mutate else 'missing-only'
                    if change:model.missing_values=qmarker
                    result=model.transform(query)
                labels=model.get_feature_names_out(None if names==0 else [f'z{i}' for i in range(p+(names==2))]).tolist()
                expected=dict(sparse=issparse(result),shape=list(result.shape),features=(model.features_+1).tolist(),names=labels)
                if issparse(result):
                    # Native storage is canonical numeric CSR; Source returns boolean CSC.
                    result=result.tocsr(copy=True);result.sum_duplicates();result.eliminate_zeros();result.sort_indices()
                    expected.update(indptr=(result.indptr+1).tolist(),indices=(result.indices+1).tolist(),data=result.data.astype(float).tolist())
                else:expected['data']=result.astype(float).ravel(order='F').tolist()
        except Exception as exc:source_error=f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and source_error is None:
            lines=out.read_text().splitlines();head=np.fromstring(lines[0],sep=' ',dtype=int).tolist()
            native=dict(sparse=bool(head[0]),shape=head[1:]);offset=2
            if native['sparse']:
                native['indptr']=np.fromstring(lines[1],sep=' ',dtype=int).tolist()
                native['indices']=np.fromstring(lines[2],sep=' ',dtype=int).tolist();offset=4
                native['data']=np.fromstring(lines[3],sep=' ').tolist()
            else:native['data']=np.fromstring(lines[1],sep=' ').tolist()
            meta=np.fromstring(lines[offset],sep=' ',dtype=int).tolist()
            native['features']=np.fromstring(lines[offset+1],sep=' ',dtype=int).tolist()
            native['names']=lines[offset+2:]
            for field in ['sparse','shape','data','features','names']:
                if native[field]!=expected[field]:diff.append(field)
            if meta!=[p,len(expected['features'])]:diff.append('metadata')
            if native['sparse'] and expected['sparse']:
                for field in ['indptr','indices']:
                    if native[field]!=expected[field]:diff.append(field)
        elif (proc.returncode==0)!=(source_error is None):diff.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:diff.append('abnormal_exit')
        records.append(dict(index=index,config=c,input=text,expected=expected,source_error=source_error,native=native,
                            differences=diff,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
        if index%250==0:print(index,'/',len(configs),'indicator fixtures',flush=True)
    skroot=Path(sklearn.__file__).parent;scroot=Path(scipy.__file__).parent
    files=[skroot/'impute/_base.py',skroot/'utils/_mask.py',scroot/'sparse/_compressed.py',scroot/'sparse/_csr.py',
           scroot/'sparse/_csc.py',*scroot.glob('sparse/_sparsetools*.pyd')]
    assert sha(a.executable)==binary_hash
    report=dict(configurations=len(records),sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,
        records=records,accepted=sum(r['source_error'] is None for r in records),
        paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
        failures=[r['index'] for r in records if r['differences']],executable=str(a.executable.resolve()),executable_sha256=binary_hash,
        source_sha256={str(p):sha(p) for p in files})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('MissingIndicator:',len(records),report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':main()
