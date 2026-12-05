"""Full class-indexed LogisticRegressionCV paths, scoring and C selection."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegressionCV
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfMultinomialLoss


def fixtures():
    for (k,multi),intercept,weighted,refit,maxiter in itertools.product([(2,'auto'),(2,'multinomial'),(3,'ovr'),(3,'multinomial')],range(2),range(2),range(2),[0,2,300]):
        yield dict(k=k,multi=multi,intercept=intercept,weighted=weighted,refit=refit,scoring='neg_log_loss',maxiter=maxiter,tol=1e-7)


def run(executable,report,start=0,limit=None,solver='saga',penalty='elasticnet',dual=False,seed=17,scaling=1.):
    import sklearn.linear_model._logistic as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-cv-layout-inputs-') as temporary:
        inp=Path(temporary)/'input.txt';out=Path(temporary)/'output.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n=83;p=4;k=c['k'];rng=np.random.RandomState(1731+k)
            x=rng.normal(size=(n,p));query=rng.normal(size=(13,p));classes=np.arange(k)*13-7
            latent=x@rng.normal(size=(p,k))+rng.normal(size=(n,k))*1.5
            index=latent.argmax(axis=1);index[:6*k]=np.tile(rng.permutation(k),6)
            y=classes[index];truth=np.resize(classes,len(query));weight=rng.uniform(.2,2,n);weight[::17]=0;test_weight=np.ones(len(query))
            balanced=(number//3)%3==0;custom=(number//3)%3==1
            cw='balanced' if balanced else dict(zip(map(int,classes),np.linspace(.4,2.,k))) if custom else None
            # sklearn 1.6.1 refit=False indexes l1_ratios with a NumPy array.
            # Supply an ndarray so the reference exercises that supported route.
            ratios=np.array([0.,.37,1.] if number%2 else [.2,.2,.8])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=LogisticRegressionCV(Cs=[1.,.03,.3,.3],cv=3,max_iter=c['maxiter'],tol=c['tol'],solver=solver,fit_intercept=bool(c['intercept']),
                    refit=bool(c['refit']),scoring=c['scoring'],class_weight=cw,multi_class=c['multi'],penalty=penalty,dual=dual,random_state=seed,intercept_scaling=scaling,l1_ratios=ratios).fit(csr_matrix(x) if (number//9)%2 else x,y,sample_weight=weight if c['weighted'] else None)
            rows=[f'{n} {p} {len(query)} 4 0 {c["weighted"]} {1 if balanced else 2 if custom else 0}',
                  f'4 3 {c["maxiter"]} {c["tol"]} {c["intercept"]} {c["refit"]} {c["scoring"]}','1 .03 .3 .3']
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x);rows+=[' '.join(map(str,y))]
            if c['weighted']:rows+=[' '.join(format(t,'.17g') for t in weight)]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,truth)),' '.join(map(str,test_weight))]
            if custom:rows+=[str(k),' '.join(map(str,cw.values()))]
            inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp),str(out),solver,'typed',c['multi'],penalty,str(dual).lower(),str(seed),str(scaling),'csr' if (number//9)%2 else 'dense',str(len(ratios)),' '.join(map(str,ratios))],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};actual={};stopping_diagnostics=[]
            path_classes=model.classes_[1:] if k==2 else model.classes_
            paths=np.stack([model.coefs_paths_[label] for label in path_classes])
            scores=np.stack([model.scores_[label] for label in path_classes])
            flat_scores=scores.transpose(0,1,3,2).reshape(len(path_classes),3,-1)
            best=np.repeat(flat_scores.sum(axis=1).argmax(axis=1)[:,None],3,axis=1) if c['refit'] else flat_scores.argmax(axis=2)
            expected=dict(classes=model.classes_,selected=model.C_,selected_ratio=model.l1_ratio_,grid=model.Cs_,
                elastic_paths=paths,elastic_scores=scores,elastic_iterations=model.n_iter_,coef=model.coef_,bias=model.intercept_,
                proba=model.predict_proba(query),predict=model.predict(query),class_best=best%len(model.Cs_)+1,
                best_ratio=best//len(model.Cs_)+1)
            if native.returncode:differences.append('native execution')
            else:
                for line in out.read_text().splitlines():
                    name,*values=line.split();actual[name]=np.array(list(map(float,values)))
                for name,wanted in expected.items():
                    wanted=np.asarray(wanted).ravel(order='F');value=actual[name]
                    if value.shape!=wanted.shape:differences.append(name+' shape');continue
                    if name in ['classes','predict','elastic_iterations','class_best','best_ratio']:
                        if not np.array_equal(value,wanted):differences.append(name)
                    elif not np.allclose(value,wanted,rtol=3e-7,atol=3e-9,equal_nan=True):differences.append(name)
                    metrics[name]=float(np.max(abs(value-wanted)))
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,source_warnings=[str(t.message) for t in caught],
                stopping_diagnostics=stopping_diagnostics,ratios=ratios.tolist(),source_expected={name:np.asarray(value).tolist() for name,value in expected.items()},native_output=out.read_text() if out.exists() else '',stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(solver=solver,penalty=penalty,dual=dual,seed=seed,scaling=scaling,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic CV class layouts:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);ap.add_argument('--seed',type=int,default=17)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit,'saga','elasticnet',False,a.seed,1.))
