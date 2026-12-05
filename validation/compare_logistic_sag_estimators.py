"""Logistic class weighting and explicit OvR/multinomial contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning


def fixtures():
    base=dict(k=3,multi='auto',cw='none',intercept=1,storage=0,weighted=1,maxiter=200,kind='ordinary')
    for k,multi,cw,intercept,storage,maxiter in itertools.product([2,3,5],['auto','ovr','multinomial'],['none','balanced','custom'],range(2),[0,3],[0,2,200]):
        yield {**base,**dict(k=k,multi=multi,cw=cw,intercept=intercept,storage=storage,maxiter=maxiter)}
    for multi,cw,storage in itertools.product(['ovr','multinomial'],['partial','empty','unknown_complete','unknown_partial','zero','negative','nan','inf'],[0,3]):
        yield {**base,**dict(multi=multi,cw=cw,storage=storage)}
    for k,multi,cw,storage in itertools.product([2,3],['auto','ovr','multinomial'],['balanced','custom'],[0,3]):
        yield {**base,**dict(k=k,multi=multi,cw=cw,storage=storage,weighted=0)}
    yield {**base,**dict(multi='bad')}


def run(executable,report,start=0,limit=None,solver='sag',penalty='l2',dual=False,seed=17,scaling=1.,ratio=-1.):
    import sklearn.linear_model._logistic as source,sklearn.utils.class_weight as class_weight
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__),Path(class_weight.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-controls-inputs-') as temporary:
        path=Path(temporary)/'input.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n=61;p=5;k=c['k'];rng=np.random.RandomState(4810+k)
            x=rng.normal(size=(n,p));x[abs(x)<.4]=0;query=rng.normal(size=(11,p));query[abs(query)<.4]=0
            classes=np.array([-7,4,19,30,45])[:k];probabilities=np.arange(k,0,-1,dtype=float)**2;probabilities/=probabilities.sum()
            index=rng.choice(k,n,p=probabilities);index[:k]=np.arange(k);y=classes[index];weight=rng.uniform(.1,2,n);weight[::13]=0
            choice=c['cw'];mapping=None
            if choice=='custom':mapping=dict(zip(map(int,classes),np.linspace(.4,2.,k)))
            elif choice=='partial':mapping={int(classes[0]):.4}
            elif choice=='empty':mapping={}
            elif choice=='unknown_complete':mapping={**dict(zip(map(int,classes),np.linspace(.4,2.,k))),999:3.}
            elif choice=='unknown_partial':mapping={int(classes[0]):.4,999:3.}
            elif choice in ['zero','negative','nan','inf']:
                mapping={int(classes[0]):{'zero':0.,'negative':-.1,'nan':float('nan'),'inf':float('inf')}[choice]}
            cw=None if choice=='none' else 'balanced' if choice=='balanced' else mapping
            train=csr_matrix(x) if c['storage']%2 else x;test=csr_matrix(query) if c['storage']>=2 else query
            error=None
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model=LogisticRegression(solver=solver,C=.7,tol=1e-9,max_iter=c['maxiter'],fit_intercept=bool(c['intercept']),
                        multi_class=c['multi'],class_weight=cw,penalty=None if penalty=='none' else penalty,dual=dual,random_state=seed,intercept_scaling=scaling,l1_ratio=None if ratio<0 else ratio).fit(train,y,sample_weight=weight if c['weighted'] else None)
                    z=model.decision_function(test)
                    if z.ndim==1:z=z[:,None]
                    proba=model.predict_proba(test);pred=model.predict(test)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            mode=0 if cw is None else 1 if choice=='balanced' else 2;mapping={} if mapping is None else mapping
            rows=[' '.join(map(str,[n,p,len(query),c['intercept'],c['storage'],c['weighted'],mode,len(mapping),.7,1e-9,c['maxiter']])),c['multi']]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x);rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,y)),' '.join(format(t,'.17g') for t in weight)]
            if mapping:rows+=[' '.join(map(str,mapping)),' '.join(format(t,'.17g') for t in mapping.values())]
            path.write_text('\n'.join(rows)+'\n');native=subprocess.run([str(executable),str(path),solver,penalty,str(dual).lower(),str(seed),str(scaling),str(ratio)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};source_model=None
            if error is not None:
                if native.returncode==0 or 'fscikit-learn:' not in native.stdout+native.stderr:differences.append('controlled rejection')
            elif native.returncode:differences.append('native execution')
            else:
                lines=native.stdout.splitlines();meta=list(map(int,lines[0].split()));iterations=np.fromstring(lines[2],sep=' ',dtype=int)
                expected_used='ovr' if solver=='liblinear' else 'multinomial' if c['multi']=='multinomial' or c['multi']=='auto' and k>2 else 'ovr'
                if lines[1].strip()!=expected_used:differences.append('actual mode')
                if not np.array_equal(iterations,model.n_iter_):differences.append('n_iter')
                if meta[0]!=max(iterations):differences.append('maximum iteration accounting')
                if meta[1]!=int(not any(isinstance(t.message,ConvergenceWarning) for t in caught)):differences.append('converged')
                if not np.array_equal(np.fromstring(lines[3],sep=' ',dtype=int),model.classes_):differences.append('classes')
                # Source LIBLINEAR publishes scalar 0.0 when intercept fitting
                # is disabled; the native interface owns one zero per head.
                source_bias=np.broadcast_to(model.intercept_,(model.coef_.shape[0],))
                for name,line,wanted in [('coefficients',4,model.coef_),('intercept',5,source_bias),('decision',6,z),('probability',7,proba)]:
                    value=np.fromstring(lines[line],sep=' ').reshape(wanted.shape,order='F')
                    if not np.allclose(value,wanted,rtol=3e-7,atol=3e-9,equal_nan=True):differences.append(name)
                    with np.errstate(invalid='ignore'):metrics[name]=float(np.nanmax(abs(value-wanted))) if np.any(np.isfinite(value)&np.isfinite(wanted)) else None
                if not np.array_equal(np.fromstring(lines[8],sep=' ',dtype=int),pred):differences.append('prediction')
                source_model=dict(coefficients=model.coef_.tolist(),intercept=source_bias.tolist(),source_intercept_scalar=bool(np.ndim(model.intercept_)==0),decision=z.tolist(),probability=proba.tolist(),prediction=pred.tolist(),iterations=model.n_iter_.tolist())
            records.append(dict(case=number,config=c,source_error=error,source_warnings=[str(t.message) for t in caught],source_model=source_model,
                class_weight=mapping if mode==2 else cw,effective_class_masses={str(int(label)):float(np.sum((weight if c['weighted'] else np.ones(n))[y==label]))*(mapping.get(int(label),1.) if mode==2 else 1.) for label in classes},differences=differences,metrics=metrics,stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(solver=solver,penalty=penalty,dual=dual,seed=seed,scaling=scaling,ratio=ratio,configurations=len(records),failures=failures,paired_rejections=sum(t['source_error'] is not None and not t['differences'] for t in records),records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic controls:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int)
    ap.add_argument('--solver',choices=['sag','saga'],default='sag');ap.add_argument('--penalty',choices=['l1','l2','none','elasticnet'],default='l2')
    ap.add_argument('--seed',type=int,default=17);ap.add_argument('--ratio',type=float,default=-1.)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit,a.solver,a.penalty,False,a.seed,1.,a.ratio))
