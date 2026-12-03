"""Dense CART missing-value training, complete nodes, queries and pruning versus sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor
from sklearn_tree_runtime import tree_runtime_provenance

CRITERIA=[(0,'gini'),(0,'entropy'),(0,'log_loss'),(1,'squared_error'),(1,'friedman_mse'),(1,'poisson')]

def best_fixtures():
    for seed,(n,p,q),pattern,(kind,criterion),budget in itertools.product(
            [7,42],[(19,3,1),(23,4,2),(8,1,1)],range(6),CRITERIA,[0,6]):
        rng=np.random.RandomState(seed);x=rng.normal(size=(n,p));y=rng.randint(0,4,size=(n,q))
        if kind:y=y.astype(float)+1
        elif q==2:y[:,1]=rng.randint(0,2,size=n)*5-3
        x[rng.uniform(size=x.shape)<.2]=np.nan
        if pattern==1:x[:,0]=np.nan
        if pattern==2:x[:,0]=np.where(np.arange(n)%3==0,np.nan,1.)
        if pattern==3:x[:]=rng.normal(size=x.shape);x[0,:]=np.nan
        if pattern==4:x[y[:,0]>np.median(y[:,0]),0]=np.nan
        if pattern==5:x[2:,:]=np.nan
        w=rng.randint(1,4,size=n).astype(float)
        weighted=pattern%2==1
        if pattern==3:w[0]=0
        query=np.vstack([x[:4],np.full((1,p),np.nan),rng.normal(size=(3,p))])
        query[-1,0]=np.nan
        c=dict(seed=seed,n=n,p=p,q=q,pattern=pattern,kind=kind,criterion=criterion,budget=budget,
               leaf=2 if pattern==4 else 1,nf=max(1,p-1) if pattern==1 else 0,
               weighted=weighted,alpha=.01 if pattern==2 else 0.,fraction=.05 if pattern==5 else 0.)
        yield c,x,y,query,w

    # The pinned _any_isnan_axis0 mask stops after one new feature per row.
    # These layouts deliberately leave NaNs in an unmarked feature.
    for seed,layout,(kind,criterion),budget in itertools.product([7,42],range(2),CRITERIA,[0,6]):
        if layout==0:
            x=np.tile(np.arange(9.)[:,None],(1,3));x[0,:]=np.nan
            y=np.repeat([0,1,2],3)[:,None]
        else:
            x=np.full((2,5),np.nan);y=np.array([[0],[1]])
        if kind:y=y+1
        n,p=x.shape;query=np.vstack([x,np.zeros((1,p))]);w=np.ones(n)
        c=dict(seed=seed,n=n,p=p,q=1,pattern=6+layout,kind=kind,criterion=criterion,budget=budget,
               leaf=1,nf=0,weighted=False,alpha=0.,fraction=0.)
        yield c,x,y,query,w

def fixtures():
    for c,x,y,query,w in best_fixtures():
        for offset in [0,2,4]:
            yield dict(c,kind=c['kind']+offset),x,y,query,w

def wire(c,x,y,query,w):
    lines=lambda a:''.join(' '.join(format(float(v),'.17g') for v in row)+'\n' for row in a)
    controls=' '.join(map(str,c['monotonic']))+'\n' if 'monotonic' in c else ''
    if 'class_weight' in c:
        cw=c['class_weight'];mode=0 if cw is None else 1 if isinstance(cw,str) else 2 if isinstance(cw,dict) else 3
        if isinstance(cw,list) and not cw:mode=4
        controls=f"{len(c['monotonic']) if 'monotonic' in c else -1} {mode}\n"+controls
        if mode>=2:
            for mapping in ([cw] if mode==2 else cw):
                mapping={} if mapping is None else mapping
                controls+=str(len(mapping))+'\n'
                if mapping:controls+=' '.join(map(str,mapping))+'\n'+' '.join(map(str,mapping.values()))+'\n'
    return (f"{c['n']} {c['p']} {c['q']} {len(query)} {c['kind']} {c['criterion']} {c['seed']} {c.get('depth',5)} "
            f"{c['budget']} {c['leaf']} {c['nf']} {int(c['weighted'])} {c['alpha']} {c['fraction']}\n"+
            controls+
            lines(x)+lines(y)+lines(query)+' '.join(map(str,w))+'\n')

def source(c,x,y,query,w):
    cls=[DecisionTreeClassifier,DecisionTreeRegressor,DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor][c['kind']]
    model=cls(criterion=c['criterion'],
        random_state=c['seed'],max_depth=c.get('depth',5),max_leaf_nodes=c['budget'] or None,min_samples_leaf=c['leaf'],
        max_features=c['nf'] or ('sqrt' if c['kind']==4 else None),ccp_alpha=c['alpha'],min_weight_fraction_leaf=c['fraction'],
        monotonic_cst=c.get('monotonic'))
    if c['kind'] in [2,3]:model.set_params(splitter='random')
    if 'class_weight' in c:model.set_params(class_weight=c['class_weight'])
    target=y[:,0] if c['q']==1 else y
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(x,target,sample_weight=w if c['weighted'] else None)
        path=model.cost_complexity_pruning_path(x,target,sample_weight=w if c['weighted'] else None)
    tree=model.tree_;leaf=tree.children_left<0
    nodes=np.column_stack([np.where(leaf,0,tree.children_left+1),np.where(leaf,0,tree.children_right+1),
                           np.where(leaf,0,tree.feature+1),np.where(leaf,0,tree.threshold),tree.n_node_samples,
                           tree.weighted_n_node_samples,tree.impurity,np.where(leaf,0,tree.missing_go_to_left)])
    predicted=np.asarray(model.predict(query)).reshape(len(query),c['q'])
    graph=model.decision_path(query)
    result=dict(header=[tree.node_count,model.get_depth(),model.get_n_leaves()],nodes=nodes,
                prediction=predicted.ravel(),apply=model.apply(query)+1,importance=model.feature_importances_,
                ptr=graph.indptr+1,indices=graph.indices+1,alphas=path.ccp_alphas,impurities=path.impurities)
    if c['kind']%2==0:
        classes=[model.classes_] if c['q']==1 else model.classes_
        proba=[model.predict_proba(query)] if c['q']==1 else model.predict_proba(query)
        result['values']=np.concatenate([tree.value[:,k,:len(a)] for k,a in enumerate(classes)],axis=1)
        for k,a in enumerate(classes):result[f'classes{k}']=a;result[f'proba{k}']=proba[k].ravel()
    else:result['values']=tree.value[:,:,0]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    cases=list(fixtures());payload=str(len(cases))+'\n'+''.join(wire(*a) for a in cases)
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.with_suffix('.in').write_text(payload)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(args.executable)
    command=[str(args.executable.resolve())]
    if any('class_weight' in c for c,*_ in cases):command.append('class_weight')
    elif any('monotonic' in c for c,*_ in cases):command.append('monotonic')
    p=subprocess.run(command,input=payload,text=True,capture_output=True)
    args.report.with_suffix('.out').write_text(p.stdout)
    assert p.returncode==0,(p.returncode,p.stdout.count('END'),p.stdout[-1000:],p.stderr[-2000:])
    groups=p.stdout.split('END');assert len(groups)==len(cases)+1,len(groups)
    records=[];checked=0
    for i,((c,x,y,query,w),text) in enumerate(zip(cases,groups)):
        lines=iter(text.strip().splitlines());read=lambda:np.fromstring(next(lines),sep=' ')
        header=read().astype(int);nnode=header[0];native=dict(header=header)
        nodes=[];values=[]
        for j in range(nnode):nodes.append(read());values.append(read())
        native['nodes']=np.array(nodes);native['nodes'][native['nodes'][:,0]==0,7]=0
        native['values']=np.array(values)
        for key in ['prediction','apply','importance']:native[key]=read()
        if c['kind']%2==0:
            for k in range(c['q']):native[f'classes{k}']=read();native[f'proba{k}']=read()
        for key in ['ptr','indices','alphas','impurities']:native[key]=read()
        assert next(lines,None) is None
        expected=source(c,x,y,query,w);differences=[]
        for key,ref in expected.items():
            got=native[key];ref=np.asarray(ref);checked+=ref.size
            if got.shape!=ref.shape or not np.allclose(got,ref,rtol=5.e-11,atol=5.e-12,equal_nan=True):differences.append(key)
        if native['nodes'].shape==expected['nodes'].shape:
            discrete=[0,1,2,4,7]
            if not np.array_equal(native['nodes'][:,discrete],expected['nodes'][:,discrete]):differences.append('discrete_nodes')
        for key in ['header','apply','ptr','indices']:
            if not np.array_equal(native[key],expected[key]):differences.append('exact_'+key)
        r=dict(index=i,config=c,differences=differences)
        if differences:r.update(source={k:np.asarray(v).tolist() for k,v in expected.items()},native={k:v.tolist() for k,v in native.items()})
        records.append(r)
    assert sha(args.executable)==binary_hash
    import sklearn,sklearn.tree._utils as tree_utils
    root=Path(sklearn.__file__).parent
    source_files=[root/'tree'/name for name in ['_utils.pyx','_classes.py','_partitioner.pyx','_splitter.pyx','_criterion.pyx']]
    source_files.append(Path(tree_utils.__file__))
    result=dict(missing_source_sha256={str(p):sha(p) for p in source_files},verification_complete=not any(r['differences'] for r in records),fixtures=len(records),values=checked,
                failures=[r['index'] for r in records if r['differences']],records=records,
                executable_sha256=binary_hash,validator_sha256=sha(__file__),upstream=tree_runtime_provenance(),
                input_sha256=hashlib.sha256(payload.encode()).hexdigest())
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('CART missing training:',len(records),'fixtures,',checked,'values; failures:',result['failures'][:40],flush=True)
    raise SystemExit(not result['verification_complete'])

if __name__=='__main__':main()
