"""Source SGD averaging thresholds, disable/re-enable and buffer publication lifetimes."""
from pathlib import Path
import argparse,atexit,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.linear_model import SGDRegressor,SGDClassifier
from scipy.sparse import csr_matrix
from compare_image_graph import fields


PATTERNS={'threshold':[1,500,7,1000,3,1],'toggle':[1,0,0,7,0,1],
          'delayed':[7,1,500,3,5000,1],'toggle_delayed':[500,0,1,0,500,1]}


def fixtures():
    for kind in [0,2,3]:
        losses=['squared_error','huber','epsilon_insensitive','squared_epsilon_insensitive']
        if kind:losses=['hinge','squared_hinge','perceptron','log_loss','modified_huber',*losses]
        for loss,pattern,workflow,fmt,seed in itertools.product(losses,PATTERNS,['partial','warm','mixed','public','cold','public_resume'],range(3),[0,42]):
            pi=list(PATTERNS).index(pattern);wi=['partial','warm','mixed','public','cold','public_resume'].index(workflow)
            yield dict(kind=kind,loss=loss,pattern=pattern,workflow=workflow,fmt=fmt,seed=seed,
                penalty=['none','l1','l2','elasticnet'][(pi+wi+fmt)%4],
                rate=['constant','invscaling','optimal','adaptive'][(pi+2*wi+seed+fmt)%4],
                shuffle=bool(seed),bias=True,early=workflow=='mixed' and fmt==2)


def fixture(c,index):
    rng=np.random.RandomState(c['seed']+13*index);n,p=17,8
    dense=rng.normal(scale=.15,size=(n,p));dense[rng.uniform(size=dense.shape)<.75]=0;dense[0]=0
    x=csr_matrix(dense);layout=index%5
    if layout==1:x=csr_matrix((dense.ravel(),np.tile(np.arange(p),n),np.arange(0,n*p+1,p)),shape=(n,p))
    elif layout==2:
        for row in range(n):
            lo,hi=x.indptr[row:row+2];order=rng.permutation(hi-lo)
            x.indices[lo:hi]=x.indices[lo:hi][order];x.data[lo:hi]=x.data[lo:hi][order]
    elif layout==3:
        data=[];columns=[];ptr=[0]
        for row in range(n):
            for k in range(x.indptr[row],x.indptr[row+1]):
                columns.extend([int(x.indices[k])]*2);data.extend([x.data[k]/3,2*x.data[k]/3])
            columns.extend([p-1,p-1]);data.extend([.17,-.17]);ptr.append(len(data))
        x=csr_matrix((np.array(data),np.array(columns),np.array(ptr)),shape=(n,p))
    elif layout==4:x=csr_matrix((n,p))
    dense=x.toarray();kind=c['kind'];heads=1 if kind in [0,2] else kind
    y=dense@rng.normal(size=p)+.3 if not kind else np.array([3+7*(i%kind) for i in range(n)])
    w=rng.uniform(.1,2,n);w[0]=0
    if not c['early']:w[1::5]*=-.25
    model=(SGDClassifier if kind else SGDRegressor)(loss=c['loss'],penalty=None if c['penalty']=='none' else c['penalty'],
        learning_rate=c['rate'],alpha=.04,eta0=.02,power_t=.3,l1_ratio=.37,epsilon=.23,random_state=c['seed'],
        tol=None,n_iter_no_change=2,shuffle=c['shuffle'],fit_intercept=c['bias'],average=PATTERNS[c['pattern']][0])
    payload=vector([n,p,kind,6,c['seed'],x.nnz])+f"{c['loss']} {c['penalty']} {c['rate']}\n"+vector([.04,.02,.3,.37,.23,-1])
    payload+=vector(x.indptr+1)+vector(x.indices+1)+vector(x.data)+vector(y)+vector(w)
    expected=[];spec=[]
    for stage,average in enumerate(PATTERNS[c['pattern']]):
        op=1 if c['workflow'] in ['partial','public_resume'] and stage else 0
        if c['workflow']=='mixed':op=stage%2
        warm=stage>0 and c['workflow']!='cold'
        if c['workflow']=='public' and stage in [1,2]:op=2
        if c['workflow']=='public_resume' and stage==1:op=2
        mask=3 if stage==0 else stage%4 if c['workflow']=='mixed' else 0
        epochs=1 if op==1 else 2+(stage%2)
        train=c['fmt'] if c['fmt']<2 else stage%2;query=stage%2
        early=c['early'] and op!=1
        initial=rng.normal(scale=.12,size=(heads,p));bias=rng.normal(scale=.2,size=heads)
        payload+=vector([op,epochs,average,int(c['shuffle']),int(c['bias']),int(warm),mask,train,query,int(early),.3])+vector(initial)+vector(bias)
        model.average=average or False;model.max_iter=epochs;model.warm_start=warm
        model.early_stopping=early;model.validation_fraction=.3
        if op==2:model.coef_=initial.copy() if kind else initial[0].copy();model.intercept_=bias.copy()
        design=x if train else dense;output=x if query else dense
        before=[x.data.copy(),x.indices.copy(),x.indptr.copy(),dense.copy(),initial.copy(),bias.copy()]
        if op==1:model.partial_fit(design,y,sample_weight=w,**({'classes':np.unique(y)} if kind else {}))
        else:
            kwargs={}
            if mask&1:kwargs['coef_init']=initial.copy() if kind else initial[0].copy()
            if mask&2:kwargs['intercept_init']=bias.copy()
            model.fit(design,y,sample_weight=w,**kwargs)
        after=[x.data,x.indices,x.indptr,dense,initial,bias]
        assert all(np.array_equal(a,b) for a,b in zip(before,after))
        spec.append(dict(op=op,average=average,warm=warm,early=early,train=train,query=query,mask=mask))
        expected.append(dict(coefficients=np.atleast_2d(model.coef_).tolist(),intercepts=model.intercept_[:,None].tolist(),
            decision_or_prediction=(model.decision_function(output).reshape(n,-1) if kind else model.predict(output)[:,None]).tolist(),
            labels=model.predict(output)[:,None].tolist() if kind else np.empty((0,1)).tolist(),
            probabilities=model.predict_proba(output).tolist() if kind and c['loss'] in ['log_loss','modified_huber'] else [],
            log_probabilities=model.predict_log_proba(output).tolist() if kind and c['loss'] in ['log_loss','modified_huber'] else [],
            clock=[[model.n_iter_],[model.t_],[model.n_features_in_]],
            validation_mask=model._make_validation_split(y,w>0).astype(int)[:,None].tolist()))
    return payload,expected,spec


def vector(a):return ' '.join(format(v,'.17g') for v in np.asarray(a).ravel(order='F'))+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--limit',type=int);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),args.executable,root/'src/sklearn_sgd.f90',root/'app/reference_sgd_average_controls_driver.f90',
        root/'validation/compare_image_graph.py',*[Path(sklearn.__file__).parent/p for p in ['linear_model/_stochastic_gradient.py',
        'linear_model/_sgd_fast.pyx.tp','utils/_weight_vector.pyx.tp','utils/_seq_dataset.pyx.tp']]]
    hashes={str(p):sha(p) for p in paths};cases=list(fixtures())[:args.limit]
    process=subprocess.Popen([str(args.executable.resolve()),'batch'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=1)
    atexit.register(lambda:process.terminate() if process.poll() is None else None)
    checks=[];actual=[];expected=[];specs=[]
    for index,c in enumerate(cases):
        with warnings.catch_warnings():warnings.simplefilter('ignore');payload,want,spec=fixture(c,index)
        process.stdin.write(payload);process.stdin.flush();lines=[]
        while True:
            line=process.stdout.readline();assert line,process.stderr.read()
            if line.strip()=='END':break
            lines.append(line)
        values=fields(''.join(lines));assert len(values)==48;got=[]
        for stage in range(6):
            item={key:values[8*stage+j].tolist() for j,key in enumerate(want[stage])};got.append(item)
            for key,value in item.items():
                a=np.asarray(value);e=np.asarray(want[stage][key]);exact=key in ['labels','clock','validation_mask']
                passed=a.shape==e.shape and (np.array_equal(a,e) if exact else np.allclose(a,e,atol=3e-10,rtol=3e-9,equal_nan=True))
                finite=np.isfinite(a)&np.isfinite(e) if a.shape==e.shape else np.array([],dtype=bool)
                checks.append(dict(case=index,step=stage,field=key,passed=bool(passed),max_abs_error=float(np.max(np.abs(a[finite]-e[finite]),initial=0)) if a.shape==e.shape else None))
        actual.append(got);expected.append(want);specs.append(spec)
    process.stdin.close();assert process.wait(timeout=30)==0,process.stderr.read()
    assert hashes=={p:sha(p) for p in hashes};gaps=[c for c in checks if not c['passed']]
    args.report.write_text(json.dumps(dict(cases=cases,specs=specs,actual=actual,expected=expected,checks=checks,gaps=gaps,
        hashes=hashes,sklearn=sklearn.__version__,strict_parity=not gaps),indent=2)+'\n')
    print(len(cases),'sequences;',len(checks),'groups;',len(gaps),'gaps',flush=True)
    if gaps:print(gaps[:20])
    raise SystemExit(bool(gaps))


if __name__=='__main__':main()
