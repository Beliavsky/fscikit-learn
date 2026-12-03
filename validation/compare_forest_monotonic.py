"""Forest monotonic controls, unchecked NaN fitting, OOB and warm prefix state vs sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
import sklearn.tree._utils as tree_utils
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,RandomForestClassifier,ExtraTreesClassifier
from sklearn_tree_runtime import tree_runtime_provenance
CRITERIA=[['squared_error','friedman_mse','poisson','absolute_error']]*2+[['gini','entropy','log_loss']]*2


def data(seed,criterion,kind,pattern=0):
    n,p=23,3;rng=np.random.RandomState(seed+17*pattern)
    x=rng.normal(size=(n,p));y=2*x[:,0]-x[:,1]+rng.normal(size=n)
    if kind>=2:y=np.where(y>np.median(y),9,-3)
    elif criterion=='poisson':y=np.exp(np.clip(y/3,-3,3))
    query=np.vstack([x[:4],rng.normal(size=(5,p))])
    if criterion!='absolute_error':
        if pattern==1:x[rng.uniform(size=x.shape)<.2]=np.nan
        if pattern==2:x[0,:]=np.nan;x[::3,0]=np.nan
    if pattern==3:x[:]=1
    if pattern==4:x[:]=1 if criterion=='absolute_error' else np.nan
    w=rng.uniform(.2,2,n);w[0]=0
    return x,y[:,None],query,w


def fixtures(quick=False):
    seeds=[7] if quick else [7,42]
    for kind in range(4):
        for criterion,seed,pattern,scheme,setting in itertools.product(
            CRITERIA[kind][:1] if quick else CRITERIA[kind],seeds,range(2 if quick else 5),range(3),range(3 if quick else 4)):
            x,y,q,w=data(seed,criterion,kind,pattern)
            if setting==3:w[::6]*=-.1
            c=dict(kind=kind,criterion=criterion,seed=seed,nt=4,depth=5,budget=6 if setting>=2 else 0,
                nf=1 if setting>=2 else 0,leaf=2 if setting>=2 else 1,boot=setting>0,ns=13 if setting>=2 else 0,
                oob=setting>0,cw=(pattern+setting)%4 if kind>=2 else 0,alpha=.01 if setting==2 else 0.,
                fraction=.05 if setting>=2 else 0.,decrease=0.,warm=False,reset=True,
                cst=(np.array([1,-1,0])*[0,1,-1][scheme]).tolist(),pattern=pattern)
            yield c,x,y,q,w
    for kind in range(4):
        for criterion,seed,path in itertools.product(CRITERIA[kind][:1] if quick else CRITERIA[kind],seeds,range(4)):
            for step in range(4):
                x,y,q,w=data(seed+step,criterion,kind,int(path in (1,2)))
                cst=[1,-1,0]
                if path==1:cst=[None,[1,-1,0],None,[-1,1,0]][step]
                if path==2:cst=[[1,-1,0],None,[2],[-1,1,0]][step]
                if path==0 and step==2:cst=[2]
                if path==3 and step>=2:cst=[-1,1,0]
                if path==1 and criterion!='absolute_error':q[-1,:]=np.nan
                c=dict(kind=kind,criterion=criterion,seed=seed,nt=([2,4,3,3] if path==3 else [2,4,4,6])[step],
                    depth=5,budget=5 if step%2 else 0,nf=1 if step==3 else 0,leaf=1,boot=True,ns=13 if step>1 else 0,
                    oob=True,cw=step%4 if kind>=2 else 0,alpha=.01 if step==3 else 0.,fraction=0.,decrease=0.,
                    warm=not(path==3 and step==2),reset=step==0,cst=cst,path=path,step=step)
                yield c,x,y,q,w
    if quick:return
    for kind in range(4):
        criterion=CRITERIA[kind][0]
        for step in range(2):
            x,y,q,w=data(42,criterion,kind)
            y=np.column_stack([y[:,0],y[::-1,0]])
            if step==1:x[0,0]=np.nan;q[-1,:]=np.nan
            c=dict(kind=kind,criterion=criterion,seed=42,nt=2,depth=5,budget=0,nf=0,leaf=1,boot=False,ns=0,
                oob=False,cw=0,alpha=0.,fraction=0.,decrease=0.,warm=True,reset=step==0,
                cst=None if step==0 else [0,0,0],path='multioutput_no_growth',step=step)
            yield c,x,y,q,w
    for kind in [0,1]:
        for step in range(2):
            x,y,q,w=data(7,'squared_error',kind)
            if step==1:q[-1,:]=np.nan
            c=dict(kind=kind,criterion='squared_error' if step==0 else 'absolute_error',seed=7,nt=2+2*step,
                depth=5,budget=0,nf=0,leaf=1,boot=False,ns=0,oob=False,cw=0,alpha=0.,fraction=0.,decrease=0.,
                warm=True,reset=step==0,cst=None if step==0 else [1,-1,0],path='mixed_criterion_query',step=step)
            yield c,x,y,q,w


def wire(c,x,y,q,w):
    n,p=x.shape;nc=-1 if c['cst'] is None else len(c['cst'])
    header=[c['kind'],n,p,y.shape[1],len(q),c['nt'],int(c['warm']),int(c['reset']),c['criterion'],c['seed'],
            c['depth'],c['budget'],c['nf'],c['leaf'],int(c['boot']),c['ns'],int(c['oob']),c['cw'],nc,
            c['alpha'],c['fraction'],c['decrease']]
    lines=[' '.join(map(str,header))]
    if nc>0:lines.append(' '.join(map(str,c['cst'])))
    for matrix in [x,y,q]:lines+=[' '.join(format(float(v),'.17g') for v in row) for row in matrix]
    lines.append(' '.join(map(str,w)))
    return '\n'.join(lines)+'\n'


def expected(model,c,x,y,q,w,cached_counts):
    weights=None
    if c['kind']>=2:
        if c['cw']==1:weights='balanced'
        if c['cw']==2:weights='balanced_subsample'
        if c['cw']==3:weights={int(v):i+1.25 for i,v in enumerate(np.unique(y))}
    params=dict(n_estimators=c['nt'],criterion=c['criterion'],random_state=c['seed'],max_depth=c['depth'],
        max_leaf_nodes=c['budget'] or None,max_features=c['nf'] or ('sqrt' if c['kind']>=2 else None),
        min_samples_leaf=c['leaf'],bootstrap=c['boot'],max_samples=c['ns'] or None,oob_score=c['oob'],
        ccp_alpha=c['alpha'],min_weight_fraction_leaf=c['fraction'],min_impurity_decrease=c['decrease'],
        warm_start=c['warm'],monotonic_cst=c['cst'],n_jobs=1)
    if c['kind']>=2:params['class_weight']=weights
    if model is None:
        model=[RandomForestRegressor,ExtraTreesRegressor,RandomForestClassifier,ExtraTreesClassifier][c['kind']](**params)
        old=0
    else:
        old=len(model.estimators_) if c['warm'] else 0;model.set_params(**params)
    recompute=c['oob'] and (c['nt']>old or not hasattr(model,'oob_score_'))
    model.fit(x,y[:,0] if y.shape[1]==1 else y,sample_weight=w)
    samples=np.asarray(model.estimators_samples_)
    out=dict(meta=[model.n_features_in_,model.n_outputs_,len(model.estimators_)],prediction=model.predict(q).ravel(),
             importance=model.feature_importances_,seeds=[t.random_state for t in model.estimators_],
             samples=(samples.T+1).ravel(),apply=(model.apply(q)+1).ravel())
    graph,ptr=model.decision_path(q)
    out.update(path_ptr=graph.indptr+1,path_indices=graph.indices+1,node_ptr=ptr)
    if c['kind']>=2:
        classes=[model.classes_] if model.n_outputs_==1 else model.classes_
        out['classes']=classes[0]
        prob=[model.predict_proba(q)] if model.n_outputs_==1 else model.predict_proba(q)
        for i,a in enumerate(prob):out[f'probability{i+1}']=a.ravel()
    if recompute:
        cached_counts=np.zeros(len(x),int)
        for sample in samples:cached_counts+=np.bincount(sample,minlength=len(x))==0
    if hasattr(model,'oob_score_'):
        out['oob_counts']=cached_counts;out['oob_score']=[model.oob_score_]
        out['oob']=(model.oob_decision_function_ if c['kind']>=2 else model.oob_prediction_).ravel()
    for j,t in enumerate(model.estimators_,1):
        name=f'tree{j}';tree=t.tree_;leaf=tree.children_left<0
        out[name+'_meta']=[tree.node_count,t.get_depth(),t.get_n_leaves(),t.n_features_in_,t.n_outputs_,t.max_features_]
        out[name+'_cst']=[] if t.monotonic_cst is None else t.monotonic_cst
        for i in range(tree.node_count):
            out[f'{name}_node{i+1}']=[0 if leaf[i] else tree.children_left[i]+1,0 if leaf[i] else tree.children_right[i]+1,
                0 if leaf[i] else tree.feature[i]+1,0 if leaf[i] else tree.threshold[i],tree.n_node_samples[i],
                tree.weighted_n_node_samples[i],tree.impurity[i],0 if leaf[i] else tree.missing_go_to_left[i]]
            out[f'{name}_value{i+1}']=tree.value[i].ravel()
        out[name+'_importance']=t.feature_importances_
    return model,cached_counts,{k:np.asarray(v).ravel() for k,v in out.items()}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable)
    cases=list(fixtures(a.quick));payload=str(len(cases))+'\n'+''.join(wire(*case) for case in cases)
    p=subprocess.run([str(a.executable.resolve())],input=payload,text=True,capture_output=True)
    a.report.with_suffix('.in').write_text(payload);a.report.with_suffix('.out').write_text(p.stdout)
    assert p.returncode==0,(p.returncode,p.stdout.count('END'),p.stderr[-3000:])
    chunks=p.stdout.split('END');assert len(chunks)==len(cases)+1
    model=None;counts=None;groups=values=0;records=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for index,((c,x,y,q,w),chunk) in enumerate(zip(cases,chunks)):
            if c['reset']:model=None;counts=None
            model,counts,want=expected(model,c,x,y,q,w,counts)
            rows=iter(chunk.strip().splitlines());actual={}
            for row in rows:
                key,n=row.split();v=np.fromstring(next(rows),sep=' ');assert len(v)==int(n)
                actual[key]=v
            assert actual.keys()==want.keys(),(index,c,actual.keys()-want.keys(),want.keys()-actual.keys())
            for key,ref in want.items():
                got=actual[key];groups+=1;values+=ref.size
                if '_node' in key:
                    np.testing.assert_array_equal(got[[0,1,2,4,7]],ref[[0,1,2,4,7]],err_msg=str((index,c,key)))
                exact=key in ('meta','classes','seeds','samples','apply','path_ptr','path_indices','node_ptr','oob_counts') or key.endswith(('_meta','_cst'))
                if exact:np.testing.assert_array_equal(got,ref,err_msg=str((index,c,key)))
                else:np.testing.assert_allclose(got,ref,rtol=5e-10,atol=5e-11,equal_nan=True,err_msg=str((index,c,key)))
            records.append(c)
    assert digest==sha(a.executable)
    source=Path(sklearn.__file__).parent
    paths=[source/'ensemble/_forest.py',source/'tree/_classes.py',source/'tree/_criterion.pyx',
           source/'tree/_splitter.pyx',source/'tree/_tree.pyx',source/'tree/_partitioner.pyx',
           source/'tree/_utils.pyx',Path(tree_utils.__file__)]
    a.report.write_text(json.dumps(dict(verification_complete=True,quick=a.quick,stages=len(cases),groups=groups,values=values,
        source_warnings=len(caught),executable_sha256=digest,validator_sha256=sha(__file__),
        source_sha256={str(p):sha(p) for p in paths},upstream=tree_runtime_provenance(),inventory=records),indent=2)+'\n')
    print('Monotonic forests:',len(cases),'stages,',groups,'groups,',values,'values PASS',flush=True)


if __name__=='__main__':main()
