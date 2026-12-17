"""Frozen outlier live targets, clones, ignored fits, storage and CV contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings,os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",LOKY_MAX_CPU_COUNT="1")
import numpy as np
import sklearn
from sklearn.base import clone,is_outlier_detector
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.frozen import FrozenEstimator
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.metrics import DistanceMetric
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from scipy.sparse import csr_matrix
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
REJECTIONS={}


def fixtures():
    for job in range(2):
        for family,topology,storage,seed,pre,scorer in itertools.product(range(6),range(5),range(2),[7,42] if not job else [42],range(2),range(5) if job else [0]):
            if family==3 and storage:continue
            if family==2 and storage and pre:continue
            if pre and family not in [2,4,5]:continue
            if pre and scorer:continue
            if scorer and family==5:continue
            if scorer==4 and family!=3:continue
            yield dict(family=family,topology=topology,storage=storage,seed=seed,pre=pre,job=job,scorer=scorer)


def last(owner):
    while isinstance(owner,(Pipeline,FrozenEstimator)):
        owner=owner.steps[-1][1] if isinstance(owner,Pipeline) else owner.estimator
    return owner


def state(owner):
    e=last(owner);n=e.n_features_in_
    if isinstance(e,IsolationForest):return [n,len(e.estimators_),e.offset_,np.sum(np.where(e.estimators_[0].tree_.children_left<0,0.,e.estimators_[0].tree_.threshold))]
    if isinstance(e,SGDOneClassSVM):return [n,e.t_,float(e.offset_[0]),np.sum(e.coef_)]
    if isinstance(e,OneClassSVM):return [n,len(e.support_),float(e.offset_[0]),np.sum(e.dual_coef_)]
    if isinstance(e,EllipticEnvelope):return [n,np.sum(e.support_),e.offset_,np.sum(e.covariance_)]
    return [n,e.n_neighbors_,e.offset_,np.sum(e.negative_outlier_factor_)]


def statistic(owner,x,y=None):return float(state(owner)[3]+.001*x.shape[1])


def stored(a,full):
    if not full:return csr_matrix(a)
    n,p=a.shape
    return csr_matrix((a.ravel(),np.tile(np.arange(p),n),np.arange(n+1)*p),shape=a.shape)


def reference(c):
    n=48;p=4;g=np.random.RandomState(715);x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0
    x[np.arange(n)%2==0,0]+=3;q=x[:7].copy();x2=x*np.array([1.3,.7,1.1,2.])+np.array([.5,-.2,.3,1.]);x2[:6]+=1.2
    f=c['family'];seed=c['seed']
    if f==0:e=IsolationForest(n_estimators=3,max_samples=16,random_state=seed)
    elif f==1:e=SGDOneClassSVM(nu=.4,eta0=.03,max_iter=8,tol=None,average=5,random_state=seed)
    elif f==2:e=OneClassSVM(nu=.4,gamma=.4,kernel='precomputed' if c['pre'] else 'rbf')
    elif f==3:e=EllipticEnvelope(random_state=seed,contamination=.2,support_fraction=.7)
    else:e=LocalOutlierFactor(n_neighbors=5,contamination=.2,novelty=f==4,metric='precomputed' if c['pre'] else 'minkowski',algorithm='brute' if c['pre'] else 'auto')
    if c['pre']:
        if f==2:
            query=rbf_kernel(q,x,gamma=.4);x=rbf_kernel(x,gamma=.4);x2=rbf_kernel(x2,gamma=.4)
        else:
            query=np.linalg.norm(q[:,None]-x[None,:],axis=2);x=np.linalg.norm(x[:,None]-x[None,:],axis=2);x2=np.linalg.norm(x2[:,None]-x2[None,:],axis=2)
        q=query;p=x.shape[1]
    base=Pipeline([('scale',StandardScaler(with_mean=False)),('detector',e)]) if c['topology']==2 else e
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');base.fit(stored(x,bool(c['pre'])) if c['storage'] and (f==2 or f>=4) else x)
    view=FrozenEstimator(base)
    if c['topology']==3:view=FrozenEstimator(view)
    model=Pipeline([('frozen',view)]) if c['topology'] in [1,4] else view
    if c['topology']==4:model=Pipeline([('inner',model)])
    y=2*(np.arange(7)%2)-1;w=np.array([0.,.5,-.2,1.,2.,.3,1.]);result={}
    queries=stored(q,bool(c['pre'])) if c['storage'] else q
    def emit(key,value):result[key]=np.asarray(value,dtype=float).ravel(order='F')
    def snapshot(owner,prefix):
        check_is_fitted(owner);emit(prefix+"state",state(owner))
        emit(prefix+'caps',[True,is_outlier_detector(owner),hasattr(owner,'predict'),hasattr(owner,'decision_function'),hasattr(owner,'score_samples'),hasattr(owner,'score'),hasattr(owner,'fit_predict'),hasattr(owner,'fit_transform'),get_tags(owner).input_tags.pairwise,owner.n_features_in_,0])
        if hasattr(owner,'predict'):
            emit(prefix+'predict',owner.predict(queries));emit(prefix+'mutable_predict',owner.predict(queries));emit(prefix+'decision',owner.decision_function(queries));emit(prefix+'mutable_decision',owner.decision_function(queries));emit(prefix+'scores',owner.score_samples(queries));emit(prefix+'mutable_scores',owner.score_samples(queries))
        if hasattr(owner,'score'):
            emit(prefix+'score',[owner.score(queries,y,sample_weight=w)]);emit(prefix+'mutable_score',[owner.score(queries,y,sample_weight=w)])
    def fit_view(owner,data):
        prefix='inner__frozen__' if c['topology']==4 else 'frozen__' if c['topology']==1 else ''
        owner.fit(data,2*(np.arange(n)%2)-1,**{prefix+'sample_weight':2*(np.arange(n)%2)-1})
    data=' '.join(map(str,[n,p,*[c[k] for k in ['family','topology','storage','job','scorer','seed','pre']]]))+'\n'
    for a in [x,x2,q]:data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in a)
    data+=' '.join(map(str,y))+'\n'+' '.join(map(str,w))+'\n'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        emit('identity',[clone(view) is view]);fit_view(model,x);copied=clone(model)
        emit('base_before',state(base));snapshot(model,'before_');snapshot(copied,'copy_before_')
        view.fit('ignored',None,sample_weight=np.nan);fit_view(model,x2)
        emit('base_ignored',state(base));snapshot(model,'ignored_')
        if c['job']:
            search=GridSearchCV(model,{},cv=3,scoring=[statistic,'roc_auc','average_precision','accuracy',None][c['scorer']],return_train_score=True,error_score='raise')
            try:search.fit(x,None if c['scorer']==0 else 2*(np.arange(n)%2)-1)
            except AttributeError as err:
                assert c['topology'] in [0,2,3] and str(err)=="'NoneType' object has no attribute 'fit'",(c,str(err))
                REJECTIONS[json.dumps(c,sort_keys=True)]=dict(type='AttributeError',message=str(err),native_diagnostic='set_params return bug')
                return result,data
            cv=search.cv_results_
            emit('cv_meta',[search.best_index_+1,search.n_splits_]);emit('cv_best',[search.best_score_]);emit('cv_mean',cv['mean_test_score']);emit('cv_std',cv['std_test_score']);emit('cv_ranks',cv['rank_test_score'])
            for role in ['train','test']:emit('cv_'+role,[cv[f'split{i}_{role}_score'][0] for i in range(3)])
            snapshot(search.best_estimator_,'best_before_')
        base.fit(stored(x2,bool(c['pre'])) if c['storage'] and (f==2 or f>=4) else x2);emit('base_after',state(base));snapshot(model,'after_');snapshot(copied,'copy_after_')
        if c['job']:snapshot(search.best_estimator_,'best_after_')
    return result,data


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    records=[];groups=0;maximum={};digest=sha(a.executable) if a.executable else None;ih=hashlib.sha256();oh=hashlib.sha256()
    for index,c in enumerate(fixtures()):
        want,data=reference(c);diff=[];got={}
        source_error=REJECTIONS.get(json.dumps(c,sort_keys=True))
        if a.executable:
            inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
            run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
            if source_error:
                message=run.stdout+run.stderr
                passed=run.returncode!=0 and 'set_params return bug' in message and not any(v in message for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
                records.append(dict(index=index,config=c,source_error=source_error,differences=[] if passed else ['source_rejection'],returncode=run.returncode,native_message=message));continue
            if run.returncode:
                records.append(dict(index=index,config=c,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr));continue
            raw=out.read_bytes();oh.update(raw);got={k:np.asarray(v,dtype=float) for k,*v in map(str.split,raw.decode().splitlines())}
            if got.keys()!=want.keys():diff.append('fields')
            for key in got.keys()&want.keys():
                v=got[key];expected=want[key];groups+=1
                exact=key=='identity' or key.endswith(('caps','predict')) or key in ['cv_meta','cv_ranks']
                if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-10,equal_nan=True):diff.append(key)
                if v.shape==expected.shape:maximum[key]=max(maximum.get(key,0),float(np.max(abs(v-expected),initial=0)))
        record=dict(index=index,config=c,source_error=source_error,differences=sorted(diff))
        if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in want and k in got}
        records.append(record)
        if index%48==0:print(index+1,'outlier composition configurations checked',flush=True)
    assert len(records)==380
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,source_rejections=len(REJECTIONS),configurations=len(records),searches=sum(r['config']['job']==1 for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'frozen/_frozen.py',root/'neighbors/_lof.py',root/'ensemble/_iforest.py',root/'linear_model/_stochastic_gradient.py',root/'svm/_classes.py',root/'covariance/_elliptic_envelope.py',root/'pipeline.py',root/'base.py',root/'metrics/_scorer.py',root/'model_selection/_search.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
