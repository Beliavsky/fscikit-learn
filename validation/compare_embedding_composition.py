"""Actual sklearn embedding pipelines, unions, columns and clone/search contracts."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for kind in range(6):
        for storage,output,method,weighted,setting,prefit,seed,threshold in itertools.product(
            range(2) if kind<4 else [0],range(2),range(2) if kind<3 else [0],
            [0] if kind in [1,2] else range(2),range(2),range(2) if kind in [2,4,5] else [0],[0,42],
            [0.,.3,1.] if kind==2 else [.3]):
            yield dict(kind=kind,storage=storage,output=output,method=method,weighted=weighted,setting=setting,prefit=prefit,seed=seed,threshold=threshold)


def width_score(model,x,y=None):return -float(model.transform(x).shape[1])


def reference(c):
    g=np.random.RandomState(981);n=37;p=4;x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0
    y=np.resize([-7,9,42],n);x[:,0]+=np.searchsorted([-7,9,42],y)*2
    query=x[:7].copy();w=g.uniform(.2,2,n) if c['weighted'] else None
    if w is not None:w[:2]=0
    e=RandomTreesEmbedding(n_estimators=3,max_depth=3,random_state=c['seed'],sparse_output=bool(c['output']),warm_start=bool(c['prefit']),n_jobs=1)
    if c['setting']:e.set_params(max_depth=None,max_leaf_nodes=5,min_samples_leaf=.1,min_samples_split=.2)
    if c['prefit']:e.set_params(n_estimators=5);e.fit(x[:,:3] if c['kind']==2 else x);e.set_params(n_estimators=3)
    clf=DecisionTreeClassifier(max_depth=3,random_state=7)
    kind=c['kind']
    if kind in [0,3,4]:m=Pipeline([('embed',e)]+([('clf',clf)] if kind else []))
    elif kind==1:m=FeatureUnion([('embed',e),('raw','passthrough')],transformer_weights={'embed':.7,'raw':1.25})
    elif kind==2:m=ColumnTransformer([('embed',e,[0,1,2])],remainder='passthrough',sparse_threshold=c['threshold'])
    else:m=e
    prefix='embed__' if kind!=5 else ''
    controls=dict(n_estimators=3,max_depth=None if c['setting'] else 3,max_leaf_nodes=5 if c['setting'] else None,
                  min_samples_leaf=.1 if c['setting'] else 1,min_samples_split=.2 if c['setting'] else 2,
                  min_weight_fraction_leaf=.05 if c['setting'] else 0.,min_impurity_decrease=.001 if c['setting'] else 0.,
                  random_state=c['seed'],sparse_output=bool(c['output']),warm_start=bool(c['prefit']))
    m.set_params(**{prefix+k:v for k,v in controls.items()})
    design=csr_matrix(x) if c['storage'] else x;queries=csr_matrix(query) if c['storage'] else query
    result={}
    def emit(key,v):result[key]=np.asarray(v).ravel(order='F')
    fit={} if w is None else {('clf__sample_weight' if kind in [3,4] else 'embed__sample_weight' if kind==0 else 'sample_weight'):w}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if kind>=4:
            search=GridSearchCV(m,{prefix+'max_depth':[None,2],prefix+'n_estimators':[2,3],prefix+'sparse_output':[False,True]},cv=3,return_train_score=True,scoring='accuracy' if kind==4 else width_score,error_score='raise')
            search.fit(x,y if kind==4 else None,**fit);m=search.best_estimator_;cv=search.cv_results_
            emit('search_meta',[search.best_index_+1,search.n_splits_,len(cv['params'])]);emit('best_score',[search.best_score_])
            emit('mean_test',cv['mean_test_score']);emit('std_test',cv['std_test_score']);emit('ranks',cv['rank_test_score'])
            for role in ['test','train']:emit('split_'+role,np.column_stack([cv[f'split{i}_{role}_score'] for i in range(3)]))
            original=search.estimator.named_steps['embed'] if kind==4 else search.estimator
            emit('prototype_trees',[len(original.estimators_) if hasattr(original,'estimators_') else 0])
        elif kind==3:m.fit(design,y,**fit)
        elif c['method']==0:m.fit_transform(design,**fit)
        else:m.fit(design,**fit)
        if kind in [3,4]:
            emit('prediction',m.predict(queries));emit('proba',m.predict_proba(queries));feature=m.named_steps['embed']
            z=feature.transform(design);qz=feature.transform(queries);names=feature.get_feature_names_out()
        else:z=m.transform(design);qz=m.transform(queries);names=m.get_feature_names_out()
        emit('storage',[issparse(z),issparse(qz)]);emit('shape',[*z.shape,*qz.shape])
        emit('train',z.toarray() if issparse(z) else z);emit('query',qz.toarray() if issparse(qz) else qz);emit('names',names)
    header=[n,p,*[c[k] for k in ['kind','storage','output','method','weighted','setting','prefit','seed','threshold']]]
    data=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y]))
    if w is not None:data+=' '.join(format(v,'.17g') for v in w)+'\n'
    data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
    return result,data


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    records=[];groups=0;maximum={};digest=sha(a.executable) if a.executable else None;ih=hashlib.sha256();oh=hashlib.sha256()
    for index,c in enumerate(fixtures()):
        want,data=reference(c);differences=[];got={}
        if a.executable:
            inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
            run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
            if run.returncode:
                records.append(dict(index=index,config=c,differences=['native_failed'],stdout=run.stdout,stderr=run.stderr,returncode=run.returncode));continue
            raw=out.read_bytes();oh.update(raw);got={k:np.asarray(v,dtype=str if k=='names' else float) for k,*v in map(str.split,raw.decode().splitlines())}
            if got.keys()!=want.keys():differences.append('fields')
            for key in got.keys()&want.keys():
                v=got[key];expected=want[key];groups+=1
                if key=='names':equal=np.array_equal(v,expected)
                else:
                    exact=key in ['storage','shape','prediction','ranks','search_meta','prototype_trees']
                    equal=v.shape==expected.shape and np.allclose(v,expected,rtol=0 if exact else 2e-10,atol=0 if exact else 2e-12,equal_nan=True)
                    if v.shape==expected.shape:maximum[key]=max(maximum.get(key,0),float(np.max(abs(v-expected),initial=0)))
                if not equal:differences.append(key)
        record=dict(index=index,config=c,differences=sorted(differences))
        if differences:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in differences if k in want and k in got}
        records.append(record)
        if index%32==0:print(index+1,'embedding composition configurations checked',flush=True)
    assert len(records)==384
    if a.executable:assert sha(a.executable)==digest
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,configurations=len(records),searches=sum(r['config']['kind']>=4 for r in records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),source_sha256={str(p):sha(p) for p in [root/'ensemble/_forest.py',root/'pipeline.py',root/'compose/_column_transformer.py',root/'model_selection/_search.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
