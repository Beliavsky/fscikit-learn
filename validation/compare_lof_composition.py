"""Sklearn LocalOutlierFactor Pipeline, clone, parameter and scoring contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings,os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",LOKY_MAX_CPU_COUNT="1")
import numpy as np
import sklearn
from sklearn.base import clone,is_outlier_detector
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import DistanceMetric
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from scipy.sparse import csr_matrix
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for job in range(2):
        for kind,storage,method,setting,prefit,novel,scorer in itertools.product(range(4),range(2) if not job else [0],range(3) if not job else [0],range(6),range(2),range(2),range(4) if job else [0]):
            if storage==1 and setting in [2,5]:continue
            if setting==4 and kind==2:continue
            if novel and method==1:continue
            if job and not novel and scorer!=0:continue
            yield dict(kind=kind,storage=storage,method=method,setting=setting,prefit=prefit,novel=novel,job=job,scorer=scorer)


def last(model):
    while isinstance(model,Pipeline):model=model.steps[-1][1]
    return model


def mean_score(model,x,y=None):
    e=last(model)
    return float(np.mean(model.score_samples(x))) if e.novelty else float(np.mean(e.negative_outlier_factor_))


def stored(x,full):
    if not full:return csr_matrix(x)
    n,p=x.shape
    return csr_matrix((x.ravel(),np.tile(np.arange(p),n),np.arange(n+1)*p),shape=x.shape)


def reference(c):
    n=48;p=4;g=np.random.RandomState(715);x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0
    y=2*(np.arange(n)%2)-1;x[y==-1,0]+=3;query=x[:7].copy();setting=c['setting'];novel=bool(c['novel'])
    controls=dict(n_neighbors=[5,7,3,9,5,5][setting],algorithm=['auto','kd_tree','ball_tree','brute','brute','ball_tree'][setting],leaf_size=3,metric=['euclidean','manhattan','minkowski','cosine','precomputed',DistanceMetric.get_metric('euclidean')][setting],p=3 if setting==2 else 2,metric_params=dict(p=3.,w=1+.25*np.arange(1,p+1)) if setting==2 else None,contamination=['auto',.2,.35,.5,'auto',.2][setting],novelty=novel)
    if setting==4:
        query=np.linalg.norm(query[:,None]-x[None,:],axis=2);x=np.linalg.norm(x[:,None]-x[None,:],axis=2);p=x.shape[1]
    e=LocalOutlierFactor(**controls)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['prefit']:e.fit(x)
    if c['kind']==0:model=e;prefix=''
    else:
        model=Pipeline(([('scale',StandardScaler(with_mean=False))] if c['kind']!=1 and setting!=4 else [])+[('detector',e)]);prefix='detector__'
        if c['kind']==3:model=Pipeline([('inner',model)]);prefix='inner__'+prefix
    model.set_params(**{prefix+k:v for k,v in controls.items()});original=int(hasattr(last(model),'negative_outlier_factor_'))
    design=stored(x,setting==4) if c['storage'] else x;queries=stored(query,setting==4) if c['storage'] else query
    result={}
    def emit(key,v):result[key]=np.asarray(v,dtype=float).ravel(order='F')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['job']:
            search=GridSearchCV(model,{prefix+'contamination':['auto',.2],prefix+'leaf_size':[2,5],prefix+'n_neighbors':[3,7]},cv=3,scoring=[mean_score,'roc_auc','average_precision','accuracy'][c['scorer']],return_train_score=True,error_score='raise')
            search.fit(x,None if c['scorer']==0 else y);model=search.best_estimator_;cv=search.cv_results_
            emit('search_meta',[search.best_index_+1,search.n_splits_,len(cv['params'])]);emit('best_score',[search.best_score_])
            emit('mean_test',cv['mean_test_score']);emit('std_test',cv['std_test_score']);emit('ranks',cv['rank_test_score'])
            for role in ['test','train']:emit('split_'+role,np.column_stack([cv[f'split{i}_{role}_score'] for i in range(3)]))
            emit('prototype_fitted',[int(hasattr(last(search.estimator),'negative_outlier_factor_'))])
            if novel:
                emit('search_prediction',search.predict(query));emit('search_labels',search.predict(query));emit('search_decision',search.decision_function(query));emit('search_scores',search.score_samples(query))
        else:
            if c['prefit']:model=clone(model)
            if c['method']==1:emit('fit_predict',model.fit_predict(design))
            elif c['method']==2:model.fit(design,y)
            else:model.fit(design)
            emit('prototype_fitted',[original])
        e=last(model);emit('meta',[e.offset_,e.n_neighbors_,e.n_features_in_,e.n_samples_fit_]);emit('negative',e.negative_outlier_factor_);emit('distances',e._distances_fit_X_)
        emit('capabilities',[is_outlier_detector(model),hasattr(model,'predict'),hasattr(model,'decision_function'),hasattr(model,'score_samples'),hasattr(model,'fit_predict')])
        if novel:
            emit('scores',model.score_samples(queries));emit('train',model.score_samples(design));emit('prediction',model.predict(queries));emit('decision',model.decision_function(queries))
            if c['kind']:emit('labels',model.predict(queries))
            if not c['job']:
                emit('mutable_prediction',model.predict(queries));emit('mutable_decision',model.decision_function(queries))
    data=' '.join(map(str,[n,p,*[c[k] for k in ['kind','storage','method','setting','prefit','novel','job','scorer']]]))+'\n'
    data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y]))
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
                exact=key in ['prediction','labels','fit_predict','capabilities','prototype_fitted','search_meta','ranks','search_prediction','search_labels','mutable_prediction']
                if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-10,equal_nan=True):diff.append(key)
                if v.shape==expected.shape:maximum[key]=max(maximum.get(key,0),float(np.max(abs(v-expected),initial=0)))
        record=dict(index=index,config=c,differences=sorted(diff))
        if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in want and k in got}
        records.append(record)
        if index%48==0:print(index+1,'outlier composition configurations checked',flush=True)
    assert len(records)==610
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,configurations=len(records),searches=sum(r['config']['job']==1 for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'neighbors/_lof.py',root/'neighbors/_base.py',root/'pipeline.py',root/'base.py',root/'metrics/_scorer.py',root/'model_selection/_search.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
