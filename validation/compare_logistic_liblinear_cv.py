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
    for k,multi,intercept,weighted,refit,scoring,maxiter in itertools.product([2,3,5],['auto','ovr'],range(2),range(2),range(2),['accuracy','neg_log_loss'],[0,2,200]):
        yield dict(k=k,multi=multi,intercept=intercept,weighted=weighted,refit=refit,scoring=scoring,maxiter=maxiter,tol=1e-7)


def run(executable,report,start=0,limit=None,solver='liblinear',penalty='l2',dual=False,seed=17,scaling=1.):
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
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=LogisticRegressionCV(Cs=[1.,.03,.3,.3],cv=3,max_iter=c['maxiter'],tol=c['tol'],solver=solver,fit_intercept=bool(c['intercept']),
                    refit=bool(c['refit']),scoring=c['scoring'],class_weight=cw,multi_class=c['multi'],penalty=penalty,dual=dual,random_state=seed,intercept_scaling=scaling).fit(csr_matrix(x) if (number//9)%2 else x,y,sample_weight=weight if c['weighted'] else None)
            rows=[f'{n} {p} {len(query)} 4 0 {c["weighted"]} {1 if balanced else 2 if custom else 0}',
                  f'4 3 {c["maxiter"]} {c["tol"]} {c["intercept"]} {c["refit"]} {c["scoring"]}','1 .03 .3 .3']
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x);rows+=[' '.join(map(str,y))]
            if c['weighted']:rows+=[' '.join(format(t,'.17g') for t in weight)]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,truth)),' '.join(map(str,test_weight))]
            if custom:rows+=[str(k),' '.join(map(str,cw.values()))]
            inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp),str(out),solver,'typed',c['multi'],penalty,str(dual).lower(),str(seed),str(scaling),'csr' if (number//9)%2 else 'dense'],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};actual={};stopping_diagnostics=[]
            path_classes=model.classes_[1:] if k==2 else model.classes_
            paths=np.stack([model.coefs_paths_[label] for label in path_classes])
            scores=np.stack([model.scores_[label] for label in path_classes])
            best=np.repeat(scores.sum(axis=1).argmax(axis=1)[:,None],3,axis=1) if c['refit'] else scores.argmax(axis=2)
            expected=dict(classes=model.classes_,selected=model.C_,grid=model.Cs_,paths=paths,coef=model.coef_,bias=model.intercept_,
                proba=model.predict_proba(query),predict=model.predict(query),class_scores=scores,class_iterations=model.n_iter_,class_best=best+1,
                native_iterations=np.max(model.n_iter_,axis=0))
            if native.returncode:differences.append('native execution')
            else:
                for line in out.read_text().splitlines():
                    name,*values=line.split();actual[name]=np.array(list(map(float,values)))
                for name,wanted in expected.items():
                    wanted=np.asarray(wanted).ravel(order='F');value=actual[name]
                    if value.shape!=wanted.shape:differences.append(name+' shape');continue
                    if name in ['classes','predict','class_iterations','class_best','native_iterations']:
                        if not np.array_equal(value,wanted):differences.append(name)
                    elif not np.allclose(value,wanted,rtol=3e-7,atol=3e-9,equal_nan=True):differences.append(name)
                    metrics[name]=float(np.max(abs(value-wanted)))
            if 'class_iterations' in differences and k==2 and c['multi']=='multinomial' and not c['intercept']:
                # Evaluate primary Source loss/gradient at the anti-symmetric
                # reconstruction of the preceding compressed public path row.
                actual_iterations=actual['class_iterations'].reshape(model.n_iter_.shape,order='F')
                actual_paths=actual['paths'].reshape(paths.shape,order='F')
                effective=weight.copy() if c['weighted'] else np.ones(n)
                factors=np.array([n/(k*np.sum(y==label)) if balanced else cw.get(int(label),1.) if custom else 1. for label in classes])
                effective*=factors[index]
                objective=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=2),fit_intercept=False)
                for head,fold,column in np.argwhere(actual_iterations!=model.n_iter_):
                    if column==0:continue
                    train=actual['train'+str(fold+1)].astype(int)-1;alpha=1/(model.Cs_[column]*effective[train].sum())
                    diagnostic=dict(head=int(head),fold=int(fold),column=int(column),duplicate_C=bool(model.Cs_[column]==model.Cs_[column-1]),
                        tolerance=c['tol'],reconstruction='negative and positive public coefficient rows; intercept absent')
                    for name,path_values in [('source',paths),('native',actual_paths)]:
                        row=path_values[0,fold,column-1];point=np.stack([-row,row]).ravel(order='F')
                        value,g=objective.loss_gradient(point,x[train],index[train].astype(float),effective[train],alpha)
                        diagnostic[name]=dict(loss=float(value),gradient_infinity_norm=float(abs(g).max()))
                    stopping_diagnostics.append(diagnostic)
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,source_warnings=[str(t.message) for t in caught],
                stopping_diagnostics=stopping_diagnostics,source_expected={name:np.asarray(value).tolist() for name,value in expected.items()},native_output=out.read_text() if out.exists() else '',stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(solver=solver,penalty=penalty,dual=dual,seed=seed,scaling=scaling,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Logistic CV class layouts:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int)
    ap.add_argument('--penalty',choices=['l1','l2'],default='l2');ap.add_argument('--dual',action='store_true')
    ap.add_argument('--seed',type=int,default=17);ap.add_argument('--scaling',type=float,default=1.)
    a=ap.parse_args();raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit,'liblinear',a.penalty,a.dual,a.seed,a.scaling))
