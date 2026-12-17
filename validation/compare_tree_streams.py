"""Public CART/ExtraTree streams and cloned pruning streams versus sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier,DecisionTreeRegressor,ExtraTreeRegressor
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    index=0
    for role,kind,form,scenario,weighted,seed in itertools.product(range(2),range(2),range(3),range(4),range(2),[0,42,2**32-1]):
        if scenario==2 and kind or scenario==3 and form==2:continue
        n=37 if weighted else 31;p=4;q=2 if form==2 else 1;g=np.random.RandomState(178+n+role)
        x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.2]=0
        if role==0:
            y=np.resize([-7,9,42],n).reshape(n,1);x[:,0]+=np.searchsorted([-7,9,42],y[:,0])*2
            if q==2:y=np.column_stack([y[:,0],np.where(x[:,1]>.1,3,17)])
            if scenario==3:y=np.where(x[:,0]+.3*x[:,2]>np.median(x[:,0]),9,-7).reshape(n,1)
        else:
            y=(.7*x[:,0]-.2*x[:,2]+np.sin(x[:,1])+.03*g.normal(size=n)).reshape(n,1)
            if q==2:y=np.column_stack([y[:,0],np.sin(x[:,2])+.3*x[:,3]])
            if scenario==3:y=np.abs(y)+.2
        query=g.normal(size=(7,p))
        if scenario==2:
            x[::9,0]=np.nan;x[::11,2]=np.nan;query[0,0]=np.nan;query[1,2]=np.nan
        w=g.uniform(.2,2,n) if weighted else np.ones(n)
        if weighted:w[:2]=0
        c=dict(n=n,p=p,role=role,kind=kind,form=form,scenario=scenario,weighted=weighted,seed=seed,cache=index%2,start=(index//2)%3,pattern=index%2)
        index+=1;yield c,x,y,w,query


def steps(c):
    fits=[1,2,0,1] if c['pattern'] else [1,1,2,1]
    paths=[1,0,2,2] if c['pattern'] else [2,1,0,1]
    return [(0 if c['scenario']==2 else (i+c['start'])%3,fits[i],paths[i]) for i in range(4)]


def reference(c,x,y,w,query):
    r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
    if c['cache']:r.normal()
    cls=c['role']==0;q=y.shape[1]
    ctor=([DecisionTreeClassifier,ExtraTreeClassifier] if cls else [DecisionTreeRegressor,ExtraTreeRegressor])[c['kind']]
    options=dict(max_depth=4,max_features=2)
    if c['scenario']==1:
        options.update(criterion='entropy' if cls else 'absolute_error',max_leaf_nodes=6,ccp_alpha=.005)
        if cls and c['weighted']:options['class_weight']='balanced'
    if c['scenario']==3:options.update(criterion='log_loss' if cls else 'poisson',monotonic_cst=[1,0,-1,0])
    m=ctor(**options);design=[x,csr_matrix(x),csc_matrix(x)];target=y[:,0] if c['form']==0 else y;result={}
    for step,(storage,selected,path_selected) in enumerate(steps(c),1):
        m.set_params(random_state=[7,r,other][selected])
        with warnings.catch_warnings():warnings.simplefilter('ignore');m.fit(design[storage],target,sample_weight=w if c['weighted'] else None)
        def emit(key,a):result[f'{step}_'+key]=np.asarray(a,dtype=float).ravel()
        t=m.tree_;leaf=t.children_left<0
        emit('meta',[t.node_count,m.n_features_in_,m.n_outputs_,m.max_features_,m.get_depth(),m.get_n_leaves()]);emit('prediction',m.predict(query))
        fields=dict(threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),left=t.children_left+1,right=t.children_right+1,count=t.n_node_samples,mass=t.weighted_n_node_samples,impurity=t.impurity,missing=t.missing_go_to_left,importance=m.feature_importances_,apply=m.apply(query)+1)
        graph=m.decision_path(query);fields.update(path_indptr=graph.indptr+1,path_indices=graph.indices+1,path_data=graph.data)
        if cls:
            classes=m.classes_ if q>1 else [m.classes_];prob=m.predict_proba(query)
            with np.errstate(divide='ignore'):logs=m.predict_log_proba(query)
            if q==1:prob=[prob];logs=[logs]
            emit('nclasses',[len(v) for v in classes])
            for k in range(q):emit('classes'+str(k+1),classes[k]);emit('proba'+str(k+1),prob[k]);emit('log_proba'+str(k+1),logs[k])
            fields['values']=np.concatenate([t.value[:,k,:len(classes[k])] for k in range(q)],axis=1)
        else:fields['values']=t.value[:,:,0]
        for key,value in fields.items():emit(key,value)
        m.set_params(random_state=[7,r,other][path_selected]);before=[s.get_state() for s in [r,other]]
        path=m.cost_complexity_pruning_path(design[storage],target,sample_weight=w if c['weighted'] else None)
        assert all(all(np.array_equal(a,b) for a,b in zip(old,state.get_state())) for old,state in zip(before,[r,other]))
        emit('alphas',path.ccp_alphas);emit('impurities',path.impurities);emit('after_prediction',m.predict(query));emit('after_meta',[t.node_count,m.n_outputs_])
        for j in range(1,4):
            emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
    return result


def invalid_targets(exe):
    records=[]
    for kind,form,storage,bad,stream in itertools.product(range(2),range(3),range(3),range(3),range(2)):
        x=np.ones((13,4));y=np.full((13,2 if form==2 else 1),2.);y[0,0]=[np.nan,np.inf,-np.inf][bad]
        target=y[:,0] if form==0 else y;design=[x,csr_matrix(x),csc_matrix(x)][storage]
        try:(DecisionTreeRegressor if kind==0 else ExtraTreeRegressor)(random_state=np.random.RandomState(42) if stream else 42).fit(design,target)
        except ValueError as e:message=str(e);assert 'NaN' in message or 'infinity' in message
        else:raise AssertionError('source accepted nonfinite tree target')
        run=subprocess.run([str(exe),'invalid',*map(str,[kind,form,storage,bad,stream])],capture_output=True,text=True)
        assert run.returncode!=0 and 'X contains NaN or infinity' in run.stdout+run.stderr,(kind,form,storage,bad,stream,run.stdout,run.stderr)
        assert 'SIGFPE' not in run.stderr and 'Fortran runtime error' not in run.stderr
        records.append(dict(kind=kind,form=form,storage=storage,bad=bad,stream=stream,source_error=message))
    return records


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    digest=sha(a.executable);records=[];groups=rng_values=0;forms={};maximum={};ih=hashlib.sha256();oh=hashlib.sha256()
    for index,(c,x,y,w,query) in enumerate(fixtures()):
        want=reference(c,x,y,w,query)
        header=[c[k] for k in ['n','p','role','kind','form','scenario','weighted','seed','cache']]+[4]
        data=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y,w]))+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)+''.join(' '.join(map(str,s))+'\n' for s in steps(c))
        ih.update(data.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data)
        run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(c,run.stdout,run.stderr)
        raw=out.read_bytes();oh.update(raw);got={key:np.asarray(values,dtype=float) for key,*values in map(str.split,raw.decode().splitlines())};diff=[]
        if got.keys()!=want.keys():diff.append('fields')
        for key in got.keys()&want.keys():
            v=got[key];expected=want[key];field=key.split('_',1)[1];groups+=1;rng=field.startswith(('tail','other'))
            exact=rng or field in ['meta','after_meta','nclasses','feature','left','right','count','missing','apply','path_indptr','path_indices','path_data'] or field.startswith('classes') or field in ['prediction','after_prediction'] and c['role']==0
            if rng:rng_values+=v.size
            if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 2e-10,atol=0 if exact else 2e-12,equal_nan=True):diff.append(key)
            if v.shape==expected.shape:
                mask=np.isfinite(v)&np.isfinite(expected);maximum[field]=max(maximum.get(field,0),float(np.max(abs(v[mask]-expected[mask]),initial=0)))
        for storage,_,_ in steps(c):
            form=f"{c['role']}_{c['kind']}_{int(c['form']>0)}_{storage}";forms[form]=forms.get(form,0)+1
        record=dict(index=index,config=c,differences=sorted(diff))
        if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in got and k in want}
        records.append(record)
        if index%24==0:print(index+1,'tree fit/pruning workflows checked',flush=True)
    invalid=invalid_targets(a.executable);assert sha(a.executable)==digest and len(forms)==24
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),fits=4*len(records),pruning_queries=4*len(records),groups=groups,rng_values=rng_values,forms=forms,records=records,failures=[r['index'] for r in records if r['differences']],invalid_targets=invalid,max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'tree/_classes.py',root/'tree/_splitter.pyx',root/'tree/_tree.pyx',root/'base.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
