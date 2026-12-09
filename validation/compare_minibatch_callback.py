"""MiniBatchKMeans callable initialization, subsets, restarts and partial-fit lifecycle."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, tempfile, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from compare_kmeans_callback import initializer

FIELDS = ['metadata','centers','counts','labels','inertia','predict','transform',
          'score','fit_predict','fit_transform','trace','state_normal','state_raw']
EXACT = {'metadata','labels','predict','fit_predict','state_normal','state_raw'}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    keys=['method','sequence','layout','compute','runs','initial_size','seed','prime']
    for values in itertools.product(range(3),range(3),range(4),range(2),[0,1,3],[0,7],[7,4294967295],range(2)):
        yield dict(zip(keys,values),batch=8)
    for method,sequence,layout in itertools.product(range(3),[0,1],[0,1]):
        yield dict(method=method,sequence=sequence,layout=layout,compute=1,runs=0,initial_size=7,seed=7,prime=1,batch=8,zero_weight=True)

def arrays(c):
    r=np.random.RandomState((991+c['seed'])%2**32)
    x=r.normal(size=(48,3))+np.arange(48)[:,None]%3*3
    x[np.abs(x)<.35]=0
    w=np.linspace(.2,2,48) if c['prime'] else np.ones(48)
    if c['prime']:w[::7]=0
    if c.get('zero_weight'):w[:]=0
    return x,r.normal(size=(5,3))+.5,w,np.linspace(.5,1.5,5)

def request(c):
    return ' '.join(str(c[k]) for k in ['method','sequence','layout','compute','runs','batch','initial_size','seed','prime'])+'\n'+''.join(
        ' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in arrays(c))

def source(c):
    base,q,w,qw=arrays(c);r=np.random.RandomState(c['seed'])
    if c['prime']:r.normal()
    trace=[];callback=initializer(c['method'],trace)
    def initialize(x,n_clusters,random_state):
        centers=callback(x,n_clusters,random_state)
        trace[-1]=np.r_[x.shape[0],trace[-1]]
        return centers
    model=MiniBatchKMeans(n_clusters=3,max_iter=2,batch_size=c['batch'],n_init='auto' if c['runs']==0 else c['runs'],
        init_size=c['initial_size'] or None,init=initialize,
        reassignment_ratio=.5 if c['sequence']==0 else .1,max_no_improvement=None,
        compute_labels=bool(c['compute']),random_state=r,tol=0.)
    result=[]
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        for stage in range(1,6):
            trace.clear()
            operation=0
            if c['sequence']==1:operation={1:1,3:2,5:3 if c['compute'] else 1}.get(stage,0)
            elif c['sequence']==2:operation={2:1,4:2}.get(stage,0)
            ids=np.arange((stage-1)*9%37,(stage-1)*9%37+12) if operation==0 else np.arange(48)
            x=base[ids]*(1+(stage-1)*.07);weights=w[ids]
            storage=0 if c['layout']==0 else 1 if c['layout']==1 else (stage+1)%2 if c['layout']==2 else stage%2
            if storage:x=csr_matrix(x)
            query=csr_matrix(q) if (stage+c['layout'])%2 else q
            ep=[];et=[]
            if operation==0:model.partial_fit(x,sample_weight=weights)
            elif operation==1:model.fit(x,sample_weight=weights)
            elif operation==2:et=model.fit_transform(x,sample_weight=weights).ravel(order='F').tolist()
            else:ep=model.fit_predict(x,sample_weight=weights).tolist()
            labels=getattr(model,'labels_',np.array([],dtype=int))
            copy=np.random.RandomState();copy.set_state(r.get_state())
            row=dict(metadata=[model.n_features_in_,model.n_steps_,getattr(model,'n_iter_',0),int(hasattr(model,'inertia_')),len(labels),len(trace)],
                centers=model.cluster_centers_.ravel(order='F').tolist(),counts=model._counts.tolist(),labels=labels.tolist(),
                inertia=[model.inertia_] if hasattr(model,'inertia_') else [],predict=model.predict(query).tolist(),
                transform=model.transform(query).ravel(order='F').tolist(),score=[model.score(query,sample_weight=qw)],
                fit_predict=ep,fit_transform=et,trace=np.array(trace).ravel(order='F').tolist(),state_normal=copy.normal(size=5).tolist(),
                state_raw=copy.randint(0,2**32,size=630,dtype=np.uint32).tolist())
            result.append(row)
    return result,len(notes)

def source_guards():
    records=[]
    cases=[(s,b,False) for s,b in itertools.product([False,True],['shape','nonfinite'])]+[(False,'shape',True),(True,'nonfinite',True)]
    for sparse,bad,partial in cases:
        def invalid(x,n_clusters,random_state):
            x=x.toarray() if hasattr(x,'toarray') else x
            centers=x[:n_clusters].copy()
            if bad=='shape':return centers[:-1]
            centers[0,0]=np.nan;return centers
        x=np.arange(30,dtype=float).reshape(10,3)
        model=MiniBatchKMeans(n_clusters=3,n_init=1,init=invalid,random_state=7)
        try:
            (model.partial_fit if partial else model.fit)(csr_matrix(x) if sparse else x)
        except ValueError:records.append(dict(sparse=sparse,invalid=bad,partial=partial,rejected=True))
        else:raise AssertionError(('Source accepted invalid MiniBatch initializer',sparse,bad,partial))
    return records

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
    ap.add_argument('--limit',type=int);args=ap.parse_args();assert sklearn.__version__=='1.6.1'
    guards=source_guards();cases=list(fixtures());cases=cases[:args.limit] if args.limit else cases
    requests=[request(c) for c in cases];expected=[];warns=0
    for i,c in enumerate(cases):
        value,count=source(c);expected.append(value);warns+=count
        if (i+1)%200==0:print('Source MiniBatch callback',i+1,flush=True)
    records=[];output_hash=hashlib.sha256();state_checks=0
    for start in range(0,len(cases),8):
        with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as output:
            p=subprocess.run([args.executable],input=''.join(requests[start:start+8]),text=True,stdout=output,stderr=subprocess.PIPE)
            output.seek(0);text=output.read()
        assert p.returncode==0,(start,p.stderr,text[-1500:])
        output_hash.update(text.encode());rows=iter(text.splitlines())
        for i in range(start,min(start+8,len(cases))):
            actual=[];diff=[]
            for stage,want in enumerate(expected[i],1):
                row={k:np.fromstring(next(rows),sep=' ').tolist() for k in FIELDS};actual.append(row)
                for key in FIELDS:
                    a,b=row[key],want[key];state_checks+=key.startswith('state_')
                    equal=a==b if key in EXACT else len(a)==len(b) and np.allclose(a,b,atol=3e-8,rtol=3e-8)
                    if not equal:diff.append(dict(stage=stage,field=key))
            records.append(dict(case=cases[i],native=actual,source=expected[i],differences=diff))
        assert next(rows,None) is None
    failures=[i for i,r in enumerate(records) if r['differences']]
    report=dict(cases=len(cases),fits=5*len(cases),state_checks=state_checks,failures=failures,records=records,source_guards=guards,
        callback_calls=sum(row['metadata'][5] for case in expected for row in case),
        source_warnings=warns,input_sha256=hashlib.sha256(''.join(requests).encode()).hexdigest(),
        native_output_sha256=output_hash.hexdigest(),executable_sha256=sha(args.executable),validator_sha256=sha(__file__))
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('MiniBatch callback:',len(cases),'cases;',len(failures),'strict cases;',sum(d['field'].startswith('state_') for r in records for d in r['differences']),'state fields',flush=True)
    return bool(failures)

if __name__=='__main__':raise SystemExit(main())
