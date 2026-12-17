"""Typed None controls through public adapters, sparse fits, Pipeline and CV."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor, ExtraTreesRegressor, AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn_tree_runtime import tree_runtime_provenance
TYPES = [DecisionTreeClassifier, ExtraTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor, RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor, ExtraTreesRegressor, AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor]
NAMES = ['max_depth', 'max_features', 'max_leaf_nodes']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for job, kind, nested in itertools.product(range(2), range(12), range(2)):
        for mask, storage in itertools.product(range(8) if job == 0 else [7], range(2 if nested else 3) if job == 0 else [0]):
            weighted = (mask + kind + nested) % 2
            n = 37; p = 4; g = np.random.RandomState(571)
            x = g.normal(size=(n,p)); x[g.uniform(size=x.shape)<.15] = 0
            cls = kind < 8 and kind % 4 < 2 or kind in [8,10]
            if cls:
                y = np.resize([-7,9,42],n); x[:,0] += np.searchsorted([-7,9,42],y)*2
            else: y = .4*x[:,0] + np.sin(x[:,1]) + .05*g.normal(size=n)
            w = g.uniform(.3,2,n) if weighted else None
            if w is not None: w[:2] = 0
            yield dict(n=n,p=p,job=job,kind=kind,storage=storage,nested=nested,mask=mask,weighted=weighted,seed=42), x,y,w,x[:7]+.137


def reference(c,x,y,w,query):
    kind = c['kind']; cls = kind < 8 and kind % 4 < 2 or kind in [8,10]
    kw = dict(random_state=c['seed'])
    if 4 <= kind < 8: kw.update(n_estimators=3,bootstrap=False,n_jobs=1)
    if kind in [8,9]: kw.update(n_estimators=3,learning_rate=.7,estimator=(DecisionTreeClassifier if cls else DecisionTreeRegressor)())
    if kind in [10,11]: kw.update(n_estimators=3,learning_rate=.2)
    m = TYPES[kind](**kw)
    prefix = 'estimator__' if kind in [8,9] else ''
    if c['nested']: m = Pipeline([('model',m)]); prefix = 'model__'+prefix
    names = [prefix+n for n in NAMES]
    m.set_params(**dict(zip(names,[2,1,2])))
    result = {}
    def emit(key,v): result[key] = np.asarray(v,dtype=float).ravel()
    fit = {} if w is None else {('model__sample_weight' if c['nested'] else 'sample_weight'):w}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if c['job']:
            search = GridSearchCV(m,dict(zip(names,[[None,2],[None,1],[None,4]])),cv=3,scoring='accuracy' if cls else 'neg_mean_squared_error',return_train_score=True,error_score='raise')
            search.fit(x,y,**fit); m = search.best_estimator_; cv = search.cv_results_
            emit('search_meta',[search.best_index_+1,search.n_splits_,len(cv['params'])]); emit('best_score',[search.best_score_])
            emit('mean_test',cv['mean_test_score']); emit('std_test',cv['std_test_score']); emit('ranks',cv['rank_test_score'])
            for role in ['test','train']: emit('split_'+role,np.column_stack([cv[f'split{i}_{role}_score'] for i in range(3)]))
            emit('candidate_none',[[p[n] is None for n in names] for p in cv['params']])
        else:
            m.set_params(**{n:None if c['mask'] & (1<<i) else [2,1,4][i] for i,n in enumerate(names)})
            m.fit([x,csr_matrix(x),csc_matrix(x)][c['storage']],y,**fit)
        emit('prediction',m.predict(query))
        if cls: emit('proba',m.predict_proba(query))
    if c['nested']: m = m.named_steps['model']
    controls = m.estimator if kind in [8,9] else m
    depth = lambda e: np.iinfo(np.int32).max if e.max_depth is None else e.max_depth
    leaves = lambda e: 0 if e.max_leaf_nodes is None else e.max_leaf_nodes
    emit('controls',[depth(controls),leaves(controls)])
    if kind < 4: members = [m]
    elif kind < 10: members = m.estimators_
    else: members = m.estimators_.ravel()
    if kind in [8,9]: emit('weights',m.estimator_weights_); emit('errors',m.estimator_errors_)
    if kind in [10,11]: emit('train_score',m.train_score_)
    for i,e in enumerate(members,1):
        pre = f'member{i}_' if kind >= 4 else ''; t = e.tree_; leaf = t.children_left < 0
        emit(pre+'meta',[t.node_count,e.get_depth(),e.get_n_leaves(),e.max_features_,depth(e),leaves(e)])
        fields = dict(feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,threshold=np.where(leaf,0,t.threshold),impurity=t.impurity,mass=t.weighted_n_node_samples,importance=e.feature_importances_,values=t.value[:,0,:] if cls and kind != 10 else t.value[:,0,0])
        for key,v in fields.items(): emit(pre+key,v)
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable',type=Path); ap.add_argument('--report',required=True,type=Path); a = ap.parse_args()
    records = []; groups = 0; maximum = {}; ih = hashlib.sha256(); oh = hashlib.sha256()
    digest = sha(a.executable) if a.executable else None
    for index,(c,x,y,w,query) in enumerate(fixtures()):
        want = reference(c,x,y,w,query); differences = []; got = {}
        if a.executable:
            data = ' '.join(str(c[k]) for k in ['n','p','job','kind','storage','nested','mask','weighted','seed'])+'\n'
            data += ''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y]))
            if w is not None: data += ' '.join(format(v,'.17g') for v in w)+'\n'
            data += ''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
            inp = a.report.with_suffix('.in'); out = a.report.with_suffix('.out'); inp.write_text(data); ih.update(data.encode())
            run = subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
            if run.returncode:
                records.append(dict(index=index,config=c,differences=['native_failed'],returncode=run.returncode,stdout=run.stdout,stderr=run.stderr))
                print(index+1,'native diagnostic failure',c,flush=True)
                continue
            raw = out.read_bytes(); oh.update(raw); got = {k:np.asarray(v,dtype=float) for k,*v in map(str.split,raw.decode().splitlines())}
            if got.keys() != want.keys(): differences.append('fields')
            for key in got.keys() & want.keys():
                v = got[key]; expected = want[key]; field = key.split('_',1)[1] if key.startswith('member') else key; groups += 1
                exact = field in ['meta','controls','feature','left','right','ranks','candidate_none','search_meta'] or field == 'prediction' and (c['kind'] < 8 and c['kind'] % 4 < 2 or c['kind'] in [8,10])
                if v.shape != expected.shape or not np.allclose(v,expected,rtol=0 if exact else 2e-10,atol=0 if exact else 2e-12,equal_nan=True): differences.append(key)
                if v.shape == expected.shape:
                    finite = np.isfinite(v) & np.isfinite(expected); maximum[field] = max(maximum.get(field,0),float(np.max(abs(v[finite]-expected[finite]),initial=0)))
        record = dict(index=index,config=c,differences=sorted(differences))
        if differences: record['failed_fields'] = {k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in differences if k in want and k in got}
        records.append(record)
        if index % 48 == 0: print(index+1,'typed None configurations checked',flush=True)
    assert len(records) == 504 and sum(r['config']['job']==0 for r in records) == 480
    if a.executable: assert sha(a.executable) == digest
    root = Path(sklearn.__file__).parent
    report = dict(status='failed' if any(r['differences'] for r in records) else 'passed',source_only=a.executable is None,configurations=len(records),direct=sum(r['config']['job']==0 for r in records),searches=sum(r['config']['job']==1 for r in records),groups=groups,max_absolute_errors=maximum,records=records,failures=[r['index'] for r in records if r['differences']],sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'tree/_classes.py',root/'ensemble/_forest.py',root/'ensemble/_gb.py',root/'ensemble/_weight_boosting.py',root/'model_selection/_search.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n'); print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True); assert not report['failures'],report['failures'][:10]


if __name__ == '__main__': main()
