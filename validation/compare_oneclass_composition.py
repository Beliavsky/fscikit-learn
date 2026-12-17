"""Sklearn OneClassSVM Pipeline, clone, parameter and scoring contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.base import clone,is_outlier_detector
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from scipy.sparse import csr_matrix
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for job in range(2):
        for kind,storage,method,weighted,setting,prefit,boot,scorer in itertools.product(
            range(4),range(2) if not job else [0],range(3) if not job else [0],range(2),range(6),range(2),[0],range(4) if job else [0]):
            if setting==4 and (storage==1 or kind==2):continue
            yield dict(kind=kind,storage=storage,method=method,weighted=weighted,setting=setting,prefit=prefit,seed=42 if boot==0 else 7,job=job,scorer=scorer,boot=boot)


def last(model):
    while isinstance(model,Pipeline):model=model.steps[-1][1]
    return model


def custom_kernel(x,y):
    a=x.toarray() if hasattr(x,'toarray') else x;b=y.toarray() if hasattr(y,'toarray') else y
    return a@b.T+.2


def mean_score(model,x,y=None):return float(np.mean(model.score_samples(x)))


def reference(c):
    n=48;p=4;g=np.random.RandomState(715);x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0
    y=np.arange(n)%2;x[y==0,0]+=3
    if c['scorer']==3:y=2*y-1
    query=x[:7].copy();w=g.uniform(.2,2,n) if c['weighted'] else None
    if w is not None:w[:2]=0
    setting=c['setting']
    controls=dict(nu=.4,tol=.001,max_iter=1000,kernel=['linear','rbf','poly','sigmoid','precomputed',custom_kernel][setting],gamma=['scale','auto',.3][setting%3],degree=2,coef0=.2,shrinking=bool(setting%2))
    if setting==4:
        query=query@x.T+.2;x=x@x.T+.2;p=x.shape[1]
    e=OneClassSVM(**controls)
    if c['prefit']:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');e.fit(x)
    if c['kind']==0:model=e;prefix=''
    else:
        model=Pipeline(([('scale',StandardScaler(with_mean=False))] if c['kind']!=1 and setting!=4 else [])+[('detector',e)]);prefix='detector__'
        if c['kind']==3:model=Pipeline([('inner',model)]);prefix='inner__'+prefix
    model.set_params(**{prefix+k:v for k,v in controls.items()})
    original=int(hasattr(last(model),'support_'))
    design=csr_matrix(x) if c['storage'] else x;queries=csr_matrix(query) if c['storage'] else query
    fit={} if w is None else {prefix+'sample_weight':w};result={}
    def emit(key,v):result[key]=np.asarray(v,dtype=float).ravel(order='F')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['job']:
            scoring=[mean_score,'roc_auc','average_precision','accuracy'][c['scorer']]
            search=GridSearchCV(model,{prefix+'gamma':['auto',.3],prefix+'nu':[.3,.6],prefix+'shrinking':[False,True]},cv=3,scoring=scoring,return_train_score=True,error_score='raise')
            search.fit(x,None if c['scorer']==0 else y,**fit);model=search.best_estimator_;cv=search.cv_results_
            emit('search_meta',[search.best_index_+1,search.n_splits_,len(cv['params'])]);emit('best_score',[search.best_score_])
            emit('mean_test',cv['mean_test_score']);emit('std_test',cv['std_test_score']);emit('ranks',cv['rank_test_score'])
            for role in ['test','train']:emit('split_'+role,np.column_stack([cv[f'split{i}_{role}_score'] for i in range(3)]))
            emit('prototype_fitted',[int(hasattr(last(search.estimator),'support_'))])
            emit('search_prediction',search.predict(query));emit('search_labels',search.predict(query));emit('search_decision',search.decision_function(query));emit('search_scores',search.score_samples(query))
        else:
            if c['prefit']:model=clone(model)
            if c['method']==1:emit('fit_predict',model.fit_predict(design,**fit))
            elif c['method']==2:model.fit(design,y,**fit)
            else:model.fit(design,**fit)
            emit('prototype_fitted',[original])
        emit('scores',model.score_samples(queries));emit('train',model.score_samples(design));emit('prediction',model.predict(queries));emit('decision',model.decision_function(queries))
        if c['kind']:
            emit('labels',model.predict(queries));emit('capabilities',[is_outlier_detector(model),hasattr(model,'score'),hasattr(model,'predict_proba'),hasattr(model,'decision_function'),hasattr(model,'score_samples'),hasattr(model,'fit_predict')])
        e=last(model);emit('meta',[float(e.offset_[0]),e.fit_status_,len(e.support_)])
        if hasattr(e,'n_features_in_'):emit('n_features',[e.n_features_in_])
        emit('support',e.support_+1);emit('dual',e.dual_coef_.toarray() if hasattr(e.dual_coef_,'toarray') else e.dual_coef_)
    data=' '.join(map(str,[n,p,*[c[k] for k in ['kind','storage','method','weighted','setting','prefit','seed','job','scorer','boot']]]))+'\n'
    data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y]))
    if w is not None:data+=' '.join(format(v,'.17g') for v in w)+'\n'
    data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
    return result,data


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    records=[];groups=0;maximum={};digest=sha(a.executable) if a.executable else None;ih=hashlib.sha256();oh=hashlib.sha256()
    for index,c in enumerate(fixtures()):
        want,data=reference(c);diff=[];got={}
        if a.executable:
            inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
            run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
            if run.returncode:
                records.append(dict(index=index,config=c,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr));continue
            raw=out.read_bytes();oh.update(raw);got={k:np.asarray(v,dtype=float) for k,*v in map(str.split,raw.decode().splitlines())}
            if got.keys()!=want.keys():diff.append('fields')
            for key in got.keys()&want.keys():
                v=got[key];expected=want[key];groups+=1
                exact=key in ['prediction','labels','fit_predict','capabilities','prototype_fitted','search_meta','ranks','search_prediction','search_labels','support']
                if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-10,equal_nan=True):diff.append(key)
                if v.shape==expected.shape:maximum[key]=max(maximum.get(key,0),float(np.max(abs(v-expected),initial=0)))
        record=dict(index=index,config=c,differences=sorted(diff))
        if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in want and k in got}
        records.append(record)
        if index%48==0:print(index+1,'outlier composition configurations checked',flush=True)
    assert len(records)==884
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,configurations=len(records),searches=sum(r['config']['job']==1 for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'svm/_classes.py',root/'svm/_base.py',root/'pipeline.py',root/'base.py',root/'metrics/_scorer.py',root/'model_selection/_search.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
