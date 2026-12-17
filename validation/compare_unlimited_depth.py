"""Default/typed-None tree depth and explicit caps against installed sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier,DecisionTreeRegressor,ExtraTreeRegressor
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,RandomForestRegressor,ExtraTreesRegressor
from sklearn_tree_runtime import tree_runtime_provenance
TYPES=[DecisionTreeClassifier,ExtraTreeClassifier,DecisionTreeRegressor,ExtraTreeRegressor,RandomForestClassifier,ExtraTreesClassifier,RandomForestRegressor,ExtraTreesRegressor]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for kind,form,storage,mode,seed in itertools.product(range(8),range(3),range(3),range(4),[0,42]):
        if kind%2:
            v=np.exp2(np.arange(-20,128,dtype=float));n=2*len(v);x=np.zeros((n,2));x[:len(v),0]=v;x[len(v):,1]=v
        else:n=257;x=np.arange(n,dtype=float).reshape(-1,1)
        y=(np.arange(n)%2).reshape(n,1)
        if form==2:y=np.column_stack([y[:,0],1-y[:,0]])
        w=None if seed==0 else np.r_[0.,0.,np.ones(n-2)]
        query=x[np.linspace(0,n-1,7).astype(int)].copy()
        alpha=1e-15 if mode==2 else 0.
        yield dict(kind=kind,form=form,storage=storage,mode=mode,seed=seed,n=n,p=x.shape[1],weighted=int(w is not None),alpha=alpha),x,y,w,query


def reference(c,x,y,w,query):
    kind=c['kind'];cls=kind%4<2;q=y.shape[1];target=y[:,0] if c['form']==0 else y
    kw=dict(random_state=c['seed'],ccp_alpha=c['alpha'])
    if kind>=4:kw.update(n_estimators=2,bootstrap=False,n_jobs=1)
    m=TYPES[kind](**kw)
    if c['mode']:
        m.set_params(max_depth=7)
        if c['mode']==1:m.set_params(max_depth=100)
        elif c['mode']==2:m.set_params(max_depth=None)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');m.fit([x,csr_matrix(x),csc_matrix(x)][c['storage']],target,sample_weight=w)
    result={}
    def emit(key,v):result[key]=np.asarray(v,dtype=float).ravel()
    members=m.estimators_ if kind>=4 else [m]
    if kind>=4:
        emit('ensemble_meta',[len(members),m.n_features_in_,m.n_outputs_,np.iinfo(np.int32).max if m.max_depth is None else m.max_depth])
        emit('prediction',m.predict(query));emit('training',m.predict(x));emit('importance',m.feature_importances_)
    depths=[]
    for i,e in enumerate(members,1):
        prefix=f'member{i}_' if kind>=4 else '';t=e.tree_;leaf=t.children_left<0;depths.append(e.get_depth())
        emit(prefix+'meta',[t.node_count,e.n_features_in_,e.n_outputs_,np.iinfo(np.int32).max if e.max_depth is None else e.max_depth,e.random_state,e.get_depth(),e.get_n_leaves()])
        fields=dict(prediction=e.predict(query),training=e.predict(x),left=t.children_left+1,right=t.children_right+1,feature=np.where(leaf,0,t.feature+1),count=t.n_node_samples,threshold=np.where(leaf,0,t.threshold),mass=t.weighted_n_node_samples,impurity=t.impurity,importance=e.feature_importances_,apply=e.apply(query)+1)
        if cls:
            classes=e.classes_ if q>1 else [e.classes_]
            fields['values']=np.concatenate([t.value[:,k,:len(classes[k])] for k in range(q)],axis=1)
        else:fields['values']=t.value[:,:,0]
        graph=e.decision_path(query);fields.update(path_indices=graph.indices+1,path_indptr=graph.indptr+1)
        for key,value in fields.items():emit(prefix+key,value)
    return result,depths


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
    digest=sha(a.executable);records=[];maximum={};groups=0;forms={};deep={};ih=hashlib.sha256();oh=hashlib.sha256()
    for index,(c,x,y,w,query) in enumerate(fixtures()):
        want,depths=reference(c,x,y,w,query)
        header=[c[k] for k in ['n','p','kind','form','storage','mode','seed','weighted','alpha']]
        data=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,y]))
        if w is not None:data+=' '.join(format(v,'.17g') for v in w)+'\n'
        data+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(data);ih.update(data.encode())
        run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(c,run.stdout,run.stderr)
        raw=out.read_bytes();oh.update(raw);got={key:np.asarray(values,dtype=float) for key,*values in map(str.split,raw.decode().splitlines())};diff=[]
        if got.keys()!=want.keys():diff.append('fields')
        for key in got.keys()&want.keys():
            v=got[key];expected=want[key];field=key.split('_',1)[1] if key.startswith('member') else key;groups+=1
            exact=field in ['meta','ensemble_meta','left','right','feature','count','apply','path_indices','path_indptr'] or field in ['prediction','training'] and c['kind']%4<2
            if v.shape!=expected.shape or not np.allclose(v,expected,rtol=0 if exact else 2e-10,atol=0 if exact else 2e-12,equal_nan=True):diff.append(key)
            if v.shape==expected.shape:
                mask=np.isfinite(v)&np.isfinite(expected);maximum[field]=max(maximum.get(field,0),float(np.max(abs(v[mask]-expected[mask]),initial=0)))
        form=f"{c['kind']}_{int(c['form']>0)}_{c['storage']}";forms[form]=forms.get(form,0)+1
        if c['mode'] in [0,2] and max(depths)>100:deep[str(c['kind'])]=deep.get(str(c['kind']),0)+1
        record=dict(index=index,config=c,source_depths=depths,differences=sorted(diff))
        if diff:record['failed_fields']={k:dict(source=want[k].tolist(),native=got[k].tolist()) for k in diff if k in got and k in want}
        records.append(record)
        if index%48==0:print(index+1,'unbounded/capped tree configurations checked',flush=True)
    assert sha(a.executable)==digest and len(forms)==48 and len(deep)==8
    root=Path(sklearn.__file__).parent
    report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',configurations=len(records),groups=groups,forms=forms,unbounded_depth_above_100=deep,max_absolute_errors=maximum,records=records,failures=[r['index'] for r in records if r['differences']],sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,validator_sha256=sha(__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest(),source_sha256={str(p):sha(p) for p in [root/'tree/_classes.py',root/'tree/_tree.pyx',root/'ensemble/_forest.py']})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]


if __name__=='__main__':main()
