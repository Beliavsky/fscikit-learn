"""Actual sklearn SAMME/R2 shared streams, stopping and fitted-tree responses."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn_tree_runtime import tree_runtime_provenance
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    index = 0
    for role, profile, splitter, weighted, depth, seed in itertools.product(range(2), range(3), range(2), range(2), [1, 3], [0, 42, 2**32-1]):
        for loss in range(3) if role else [0]:
            n = 30 if profile == 2 and role == 0 else 31 if weighted else 29
            p = 4; g = np.random.RandomState(431+n+role)
            x = g.normal(size=(n,p)); x[g.uniform(size=x.shape)<.2] = 0
            if role == 0:
                y = np.resize([-7,9,42],n)
                x[:,0] += np.searchsorted([-7,9,42],y)*2
                if profile == 1: y = np.where(x[:,0]>1,9,-7)
            else:
                y = np.sin(x[:,0]) + .1*x[:,1]**2 + .03*g.normal(size=n)
                if profile == 1: y[:] = 3
            if profile == 2:
                x[:] = 0
                if role: y = np.where(np.arange(n)%2,1.,-1.)
            w = g.uniform(.2,2,n) if weighted else np.ones(n)
            if weighted: w[:2] = 0
            cfg = dict(n=n,p=p,role=role,splitter=splitter,weighted=weighted,profile=profile,loss=loss,depth=depth,seed=seed,cache=index%2,start=(index//2)%3,pattern=index%2)
            index += 1
            yield cfg,x,y,w,x[:7]+.137


def steps(c):
    selected = [1,2,0,1] if c['pattern'] else [1,1,2,1]
    return [(nt,(i+c['start'])%3,selected[i]) for i,nt in enumerate([2,5,3,7])]


def reference(c,x,y,w,query):
    r = np.random.RandomState(c['seed']); other = np.random.RandomState(123)
    if c['cache']: r.normal()
    cls = c['role'] == 0
    tree = (DecisionTreeClassifier if cls else DecisionTreeRegressor)(max_depth=c['depth'],max_features=2,splitter=['best','random'][c['splitter']],random_state=37)
    m = (AdaBoostClassifier if cls else AdaBoostRegressor)(estimator=tree,learning_rate=.7)
    if not cls: m.set_params(loss=['linear','square','exponential'][c['loss']])
    designs = [x,csr_matrix(x),csc_matrix(x)]; result = {}; failure = None; members = []
    for step,(nt,storage,selected) in enumerate(steps(c),1):
        m.set_params(n_estimators=nt,random_state=[7,r,other][selected])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); m.fit(designs[storage],y,sample_weight=w if c['weighted'] else None)
        except ValueError as exc:
            assert cls and 'worse than random' in str(exc), (c,str(exc))
            failure = dict(stage=step,message=str(exc)); break
        members.append(len(m.estimators_))
        def emit(key,a): result[f'{step}_'+key] = np.asarray(a,dtype=float).ravel()
        emit('meta',[len(m.estimators_),m.n_features_in_,len(m.classes_) if cls else 0])
        emit('weights',m.estimator_weights_); emit('errors',m.estimator_errors_)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); emit('importance',m.feature_importances_)
        emit('prediction',m.predict(query)); emit('staged',np.asarray(list(m.staged_predict(query))).T)
        if cls:
            emit('classes',m.classes_); emit('proba',m.predict_proba(query)); emit('log_proba',m.predict_log_proba(query)); emit('decision',m.decision_function(query))
        for i,e in enumerate(m.estimators_,1):
            t=e.tree_; leaf=t.children_left<0
            fields=dict(meta=[e.random_state,t.node_count,e.get_depth(),e.get_n_leaves()],threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,count=t.n_node_samples,mass=t.weighted_n_node_samples,impurity=t.impurity,importance=e.feature_importances_,values=t.value[:,0,:] if cls else t.value[:,0,0])
            if cls: fields['classes']=e.classes_
            for key,value in fields.items(): emit(f'member{i}_'+key,value)
        for j in range(1,4):
            emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))])
            emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
    return result,failure,members


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--executable',required=True,type=Path); ap.add_argument('--report',required=True,type=Path); a=ap.parse_args()
    digest=sha(a.executable); records=[]; groups=rng_values=accepted=rejections=0; forms={}; maximum={}; ih=hashlib.sha256(); oh=hashlib.sha256()
    for index,(c,x,y,w,query) in enumerate(fixtures()):
        want,failure,members=reference(c,x,y,w,query)
        header=[c[k] for k in ['n','p','role','splitter','weighted','profile','loss','depth','seed','cache']]+[4]
        data=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y,w]))+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)+''.join(' '.join(map(str,v))+'\n' for v in steps(c))
        ih.update(data.encode()); inp=a.report.with_suffix('.in'); out=a.report.with_suffix('.out'); inp.write_text(data)
        run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
        if failure:
            assert run.returncode!=0 and 'AdaBoost weak learner is no better than random guessing' in run.stdout+run.stderr,(c,run.stdout,run.stderr)
            assert 'SIGFPE' not in run.stderr and 'Fortran runtime error' not in run.stderr
            rejections+=1
        else: assert run.returncode==0,(c,run.stdout,run.stderr)
        raw=out.read_bytes(); oh.update(raw); got={key:np.asarray(values,dtype=float) for key,*values in map(str.split,raw.decode().splitlines())}; diff=[]
        if got.keys()!=want.keys(): diff.append('fields')
        for key in got.keys()&want.keys():
            actual=got[key]; expected=want[key]; field=key.split('_',1)[1]; groups+=1; rng=field.startswith(('tail','other'))
            exact=rng or field in ['meta','classes'] or field.endswith(('_meta','_classes','_feature','_left','_right','_count')) or field in ['prediction','staged'] and c['role']==0
            if rng: rng_values+=actual.size
            if actual.shape!=expected.shape or not np.allclose(actual,expected,rtol=0 if exact else 2e-11,atol=0 if exact else 2e-12,equal_nan=True): diff.append(key)
            if actual.shape==expected.shape:
                finite=np.isfinite(actual)&np.isfinite(expected); name=field.split('_',1)[-1] if field.startswith('member') else field
                maximum[name]=max(maximum.get(name,0),float(np.max(abs(actual[finite]-expected[finite]),initial=0)))
        accepted+=len(members)
        for _,storage,_ in steps(c)[:len(members)]:
            form=f"{c['role']}_{storage}"; forms[form]=forms.get(form,0)+1
        record=dict(index=index,config=c,source_failure=failure,retained_members=members,differences=sorted(diff))
        if diff: record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in got and k in want}
        records.append(record)
        if index%24==0: print(index+1,'AdaBoost stream workflows checked',flush=True)
    assert sha(a.executable)==digest and len(forms)==6
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),accepted_fits=accepted,paired_rejections=rejections,groups=groups,rng_values=rng_values,forms=forms,max_absolute_errors=maximum,records=records,failures=[r['index'] for r in records if r['differences']],sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),source_sha256={str(p):sha(p) for p in [root/'ensemble/_weight_boosting.py',root/'ensemble/_base.py',root/'tree/_classes.py',root/'utils/_random.pyx']},input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
    a.report.write_text(json.dumps(report,indent=2)+'\n'); print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True); assert not report['failures'],report['failures'][:10]


if __name__=='__main__': main()
