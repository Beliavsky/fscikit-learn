"""CSR LogisticRegressionCV, raw stored entries and mixed query storage."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegressionCV,LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfMultinomialLoss


def raw_matrix(x):
    data=[];indices=[];indptr=[0]
    for i,row in enumerate(x):
        for j in range(len(row)-1,-1,-1):
            if row[j]!=0:data.extend([1.25*row[j],-.25*row[j]]);indices.extend([j,j])
            elif (i+j+2)%3==0:data.append(0.);indices.append(j)
        indptr.append(len(data))
    return csr_matrix((np.array(data),np.array(indices,dtype=np.int32),np.array(indptr,dtype=np.int32)),shape=x.shape)


def fixtures():
    for (k,multi),intercept,weighted,refit,scoring,raw in itertools.product(
            [(2,'auto'),(2,'multinomial'),(3,'ovr'),(3,'multinomial'),(5,'ovr')],range(2),range(2),range(2),
            ['accuracy','balanced_accuracy','neg_log_loss'],range(2)):
        yield dict(k=k,multi=multi,intercept=intercept,weighted=weighted,refit=refit,scoring=scoring,maxiter=200,tol=1e-9,storage=3,raw=raw,explicit=False)
    for storage,maxiter in itertools.product([1,2,3],[0,2]):
        yield dict(k=3,multi='ovr',intercept=1,weighted=1,refit=1,scoring='accuracy',maxiter=maxiter,tol=0.,storage=storage,raw=1,explicit=False)
    for k,multi,refit in itertools.product([2,3],['ovr','multinomial'],range(2)):
        if k>2 and multi!='ovr':continue
        yield dict(k=k,multi=multi,intercept=1,weighted=1,refit=refit,scoring='roc_auc',maxiter=200,tol=1e-9,storage=3,raw=1,explicit=True)


def run(executable,report,start=0,limit=None,solver='lbfgs'):
    import sklearn.linear_model._logistic as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-cv-layout-inputs-') as temporary:
        inp=Path(temporary)/'input.txt';out=Path(temporary)/'output.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n=83;p=4;k=c['k'];rng=np.random.RandomState(1731+k)
            x=rng.normal(size=(n,p));query=rng.normal(size=(13,p));x[abs(x)<.6]=0;query[abs(query)<.6]=0;classes=np.arange(k)*13-7
            latent=x@rng.normal(size=(p,k))+rng.normal(size=(n,k))*1.5
            index=latent.argmax(axis=1);index[:6*k]=np.tile(rng.permutation(k),6)
            y=classes[index];truth=np.resize(classes,len(query));weight=rng.uniform(.2,2,n);weight[::17]=0;test_weight=np.ones(len(query))
            balanced=number%3==0;custom=number%3==1
            cw='balanced' if balanced else dict(zip(map(int,classes),np.linspace(.4,2.,k))) if custom else None
            folds=list(StratifiedKFold(3).split(x,y))
            if c['explicit']:
                folds=[(np.r_[train[::-1],train[:2]],np.r_[test[::-1],test[:1]]) for train,test in folds]
            sparse_x=raw_matrix(x) if c['raw'] else csr_matrix(x)
            sparse_query=raw_matrix(query) if c['raw'] else csr_matrix(query)
            train_operand=sparse_x if c['storage']%2 else x;query_operand=sparse_query if c['storage']>=2 else query
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=LogisticRegressionCV(Cs=[1.,.03,.3,.3],cv=folds,max_iter=c['maxiter'],tol=c['tol'],solver=solver,fit_intercept=bool(c['intercept']),
                    refit=bool(c['refit']),scoring=c['scoring'],class_weight=cw,multi_class=c['multi']).fit(train_operand,y,sample_weight=weight if c['weighted'] else None)
            rows=[f'{n} {p} {len(query)} 4 {len(folds)} {c["weighted"]} {1 if balanced else 2 if custom else 0}',
                  f'4 3 {c["maxiter"]} {c["tol"]} {c["intercept"]} {c["refit"]} {c["scoring"]}','1 .03 .3 .3']
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in x);rows+=[' '.join(map(str,y))]
            if c['weighted']:rows+=[' '.join(format(t,'.17g') for t in weight)]
            rows.extend(' '.join(format(t,'.17g') for t in row) for row in query)
            rows+=[' '.join(map(str,truth)),' '.join(map(str,test_weight))]
            if custom:rows+=[str(k),' '.join(map(str,cw.values()))]
            for train,test in folds:rows += [f'{len(train)} {len(test)}',' '.join(map(str,train+1)),' '.join(map(str,test+1))]
            inp.write_text('\n'.join(rows)+'\n')
            native=subprocess.run([str(executable),str(inp),str(out),solver,'typed',c['multi'],str(c['storage']),'raw' if c['raw'] else 'canonical'],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            differences=[];metrics={};actual={};stopping_diagnostics=[];replay=None;gradient_certificate=None
            path_classes=model.classes_[1:] if k==2 else model.classes_
            paths=np.stack([model.coefs_paths_[label] for label in path_classes])
            scores=np.stack([model.scores_[label] for label in path_classes])
            best=np.repeat(scores.sum(axis=1).argmax(axis=1)[:,None],3,axis=1) if c['refit'] else scores.argmax(axis=2)
            expected=dict(classes=model.classes_,selected=model.C_,grid=model.Cs_,paths=paths,coef=model.coef_,bias=model.intercept_,
                proba=model.predict_proba(query_operand),predict=model.predict(query_operand),class_scores=scores,class_iterations=model.n_iter_,class_best=best+1,
                native_iterations=np.max(model.n_iter_,axis=0))
            if c['scoring']!='roc_auc' or k==2:
                expected['score']=np.array([model.score(query_operand,truth)])
                expected['weighted_score']=np.array([model.score(query_operand,truth,sample_weight=test_weight)])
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
            if not native.returncode:
                native_paths=actual['paths'].reshape(paths.shape,order='F')
                joint=c['multi']=='multinomial' or c['multi']=='auto' and k>2
                heads=1 if joint or k==2 else k
                replay_scores=np.empty_like(scores);predictor=LogisticRegression(solver=solver,multi_class='multinomial' if joint else 'ovr')
                scorer=get_scorer(c['scoring'])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    for head in range(heads):
                        predictor.classes_=model.classes_ if joint else np.array([-1,1])
                        positive=1 if k==2 else head
                        for fold,(train,test) in enumerate(folds):
                            wanted=y[test] if joint else np.where(index[test]==positive,1,-1)
                            for column in range(len(model.Cs_)):
                                selected=native_paths[:,fold,column] if joint else native_paths[head:head+1,fold,column]
                                predictor.coef_=selected[:,:p];predictor.intercept_=selected[:,p] if c['intercept'] else np.zeros(len(selected))
                                value=scorer(predictor,train_operand[test],wanted,sample_weight=weight[test] if c['weighted'] else None)
                                if joint:replay_scores[:,fold,column]=value
                                else:replay_scores[head,fold,column]=value
                replay_best=np.repeat(replay_scores.sum(axis=1).argmax(axis=1)[:,None],3,axis=1) if c['refit'] else replay_scores.argmax(axis=2)
                native_best=actual['class_best'].reshape(best.shape,order='F')-1
                assert np.all(np.isfinite(native_best)) and np.all(native_best==np.floor(native_best))
                native_best=native_best.astype(np.intp)
                replay=dict(source_best_same_C=bool(np.array_equal(model.Cs_[native_best],model.Cs_[best])),exact_selection=bool(np.array_equal(native_best,replay_best)),
                    max_score_error=float(np.max(abs(replay_scores-actual['class_scores'].reshape(scores.shape,order='F')))),
                    best_indices=(replay_best+1).tolist())
                if 'paths' in differences and joint and k>2:
                    location=np.unravel_index(np.argmax(abs(native_paths-paths)),paths.shape);_,fold,column,_=location
                    train=folds[fold][0];effective=weight.copy() if c['weighted'] else np.ones(n)
                    factors=np.array([n/(k*np.sum(y==label)) if balanced else cw.get(int(label),1.) if custom else 1. for label in classes])
                    effective*=factors[index];alpha=1/(model.Cs_[column]*effective[train].sum())
                    objective=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=k),fit_intercept=bool(c['intercept']))
                    gradient_certificate=dict(fold=int(fold),column=int(column),full_public_multinomial_point=True)
                    for name,values in [('source',paths),('native',native_paths)]:
                        point=values[:,fold,column,:].ravel(order='F')
                        value,g=objective.loss_gradient(point,train_operand[train],index[train].astype(float),effective[train],alpha)
                        gradient_certificate[name]=dict(loss=float(value),gradient_infinity_norm=float(abs(g).max()))
            records.append(dict(case=number,config=c,differences=differences,metrics=metrics,source_warnings=[str(t.message) for t in caught],
                stopping_diagnostics=stopping_diagnostics,assignment_replay=replay,gradient_certificate=gradient_certificate,source_expected={name:np.asarray(value).tolist() for name,value in expected.items()},native_output=out.read_text() if out.exists() else '',stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[t['case'] for t in records if t['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(solver=solver,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Sparse logistic CV:',len(records),'cases; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);ap.add_argument('--solver',choices=['lbfgs','newton-cg','newton-cholesky'],default='lbfgs');a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit,a.solver))
