"""IsolationForest CSR queries, float32 duplicate arithmetic and sparse NaN routing."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn_tree_runtime import tree_runtime_provenance
from compare_isolation_missing import fixtures as base_fixtures
from scipy.sparse import csr_matrix

def fixtures():
    for c,x,w,q in base_fixtures():
        for layout,flip in itertools.product(range(3),range(2)):
            if layout==0:raw=csr_matrix(q)
            else:
                data=[];columns=[];pointer=[0]
                for row in q:
                    for col in range(q.shape[1]-1,-1,-1):
                        values=[16777216.,row[col],-16777216.,0.,0.,0.,0.] if layout==1 else [1e40,-1e40,row[col],0.,0.,0.,0.]
                        data.extend(values);columns.extend([col]*len(values))
                    pointer.append(len(data))
                raw=csr_matrix((np.array(data),np.array(columns),np.array(pointer)),shape=q.shape)
            with np.errstate(all='ignore'):dense=raw.toarray()
            yield dict(c,layout=layout,flip=flip),x,w,dense,raw


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    a.report.parent.mkdir(parents=True,exist_ok=True);work=a.report.parent/(a.report.stem+'_io');work.mkdir(exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();binary_hash=sha(a.executable)
    records=[];groups=0;forests={}
    for index,(c,x,w,query,raw) in enumerate(fixtures()):
        text=(f"{c['n']} {c['p']} {len(query)} {int(c['boot'])} {int(c['warm'])} {raw.nnz} {c['flip']}\n"+
              f"{c['nt']} {c['ms']} {c['mf']} {c['seed']}\n"+
              f"{c['msf']} {c['mff']} {c['contamination']}\n")
        text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,w]))
        text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in query)
        text+=''.join(' '.join(str(int(v)) for v in array)+'\n' for array in [raw.indptr+1,raw.indices+1])
        text+=' '.join(format(v,'.17g') for v in raw.data)+'\n'
        inp=work/'input.txt';out=work/'output.txt';inp.write_text(text)
        run=subprocess.run([str(a.executable.resolve()),str(inp.resolve()),str(out.resolve()),'--nodes'],capture_output=True,text=True)
        native={}
        for line in (out.read_text().splitlines() if run.returncode==0 else []):
            name,*data=line.split();native[name]=np.array(data,dtype=float)
        options=dict(n_estimators=c['nt'],max_samples=c['ms'] or c['msf'] or 'auto',
                     max_features=c['mf'] or c['mff'] or 1.,bootstrap=c['boot'],random_state=c['seed'],
                     contamination=c['contamination'] if c['contamination']!=-1 else 'auto')
        error=None
        try:
            with warnings.catch_warnings(),np.errstate(all='ignore'):
                warnings.simplefilter('ignore');model=IsolationForest(**options);old_bags=[]
                if c['warm']:
                    model.n_estimators=c['nt'] if c['warm']==4 else 3
                    if c['warm']==2:model.max_features=1
                    if c['warm']==3:model.max_features=c['p']
                    model.fit(x,sample_weight=w)
                    old_bags=[] if c['warm']==4 else [v.copy() for v in model.estimators_samples_]
                    model.max_features=options['max_features']
                    model.warm_start=True;model.n_estimators=c['nt']
                model.fit(x,sample_weight=w)
                bags=old_bags+model.estimators_samples_
                if c['flip']:
                    for estimator in model.estimators_:
                        tree=estimator.tree_;tree.missing_go_to_left[tree.children_left>=0]=1
                expected=dict(scores=model.score_samples(query),decision=model.decision_function(query),
                    predict=model.predict(query),train=model.score_samples(x),
                    meta=[model.offset_,len(model.estimators_),model.max_samples_,model._max_features,model.n_features_in_],
                    sparse_scores=model.score_samples(raw.copy()),sparse_decision=model.decision_function(raw.copy()),sparse_predict=model.predict(raw.copy()))
                for k,(est,features,bag) in enumerate(zip(model.estimators_,model.estimators_features_,bags),1):
                    t=est.tree_;empty=t.n_node_samples==0;leaf=t.children_left<0
                    fields=dict(features=features+1,samples=bag+1,meta=[est.random_state,est.get_depth(),est.get_n_leaves()],
                        threshold=np.where(leaf,0,t.threshold),feature=np.where(leaf,0,t.feature+1),count=t.n_node_samples,
                        value=np.where(empty,0,t.value[:,0,0]),impurity=np.where(empty,0,t.impurity),
                        importance=np.zeros_like(est.feature_importances_) if empty[0] else est.feature_importances_,left=t.children_left+1,right=t.children_right+1,
                        mass=t.weighted_n_node_samples,missing=np.where(leaf,0,t.missing_go_to_left))
                    expected.update({f'tree{k}_{name}':value for name,value in fields.items()})
        except ValueError as exc:
            error=str(exc)
        if error is not None:
            same=run.returncode==1 and 'fscikit-learn:' in run.stdout
            records.append(dict(index=index,config=c,differences=[] if same else ['paired_rejection'],source_error=error,
                                returncode=run.returncode,input_sha256=hashlib.sha256(text.encode()).hexdigest()))
            continue
        assert run.returncode==0,(index,c,run.stdout,run.stderr)
        assert native.keys()==expected.keys(),(index,native.keys()^expected.keys())
        differences=[]
        for name,ref in expected.items():
            groups+=1;ref=np.asarray(ref).ravel();got=native[name]
            integer=name in ['predict','sparse_predict'] or name.endswith(('_features','_samples','_meta','_feature','_count','_left','_right','_missing'))
            same=np.array_equal(got,ref) if integer else np.allclose(got,ref,atol=3.e-10,rtol=3.e-10,equal_nan=True)
            if not same:differences.append(name)
        r=dict(index=index,config=c,differences=differences,input_sha256=hashlib.sha256(text.encode()).hexdigest())
        keep=['scores','decision','predict','sparse_scores','sparse_decision','sparse_predict','meta']
        r.update(source={k:np.asarray(expected[k]).tolist() for k in keep},native={k:native[k].tolist() for k in keep})
        r['sparse_dense_differ']=not np.array_equal(expected['scores'],expected['sparse_scores'])
        forest_key=json.dumps({k:v for k,v in c.items() if k!='layout'},sort_keys=True)
        tree_fields=['features','threshold','feature','count','left','right','missing']
        forest=dict(meta=native['meta'].tolist(),trees=[{name:native[f'tree{k}_{name}'].tolist() for name in tree_fields} for k in range(1,c['nt']+1)])
        if forest_key in forests:assert json.dumps(forests[forest_key],sort_keys=True)==json.dumps(forest,sort_keys=True)
        else:forests[forest_key]=forest
        r['forest_key']=forest_key
        if differences:r['failed_fields']={k:dict(source=np.asarray(expected[k]).tolist(),native=native[k].tolist()) for k in differences}
        records.append(r)
    assert sha(a.executable)==binary_hash
    root=Path(sklearn.__file__).parent
    paths=[root/p for p in ['ensemble/_iforest.py','ensemble/_bagging.py','tree/_classes.py','tree/_tree.pyx','tree/_splitter.pyx','tree/_partitioner.pyx','tree/_criterion.pyx']]
    import scipy
    scipy_root=Path(scipy.__file__).parent
    paths.extend(scipy_root/p for p in ['sparse/_data.py','sparse/_compressed.py'])
    result=dict(forests=forests,verification_complete=not any(r['differences'] for r in records),fixtures=len(records),groups=groups,rejections=sum('source_error' in r for r in records),
                failures=[r['index'] for r in records if r['differences']],records=records,executable_sha256=binary_hash,
                validator_sha256=sha(__file__),sklearn=sklearn.__version__,runtime=tree_runtime_provenance(),
                source_sha256={str(p):sha(p) for p in paths})
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('CSR IsolationForest:',len(records),'fixtures,',groups,'groups; failures:',result['failures'][:30],flush=True)
    raise SystemExit(not result['verification_complete'])

if __name__=='__main__':main()
