"""Inspect sklearn 1.6.1 label diffusion storage, neighbor and disconnected-query contracts."""
import argparse,hashlib,itertools,json,os,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
from sklearn.semi_supervised import LabelPropagation,LabelSpreading
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    for n,p in [(9,3),(19,17)]:
        rng=np.random.default_rng(seed);x=rng.normal(size=(n,p));x[rng.random(x.shape)<.5]=0
        x[2]=x[0];x[-1]=0
        q=rng.normal(size=(3,p));q[0]=x[0];q[-1]=0
        y=np.full(n,-1,dtype=int);y[0]=-7;y[1]=11
        for family,kernel,storage,k,iterations in itertools.product([0,1],['rbf','knn'],range(4),[1,3,n],[1,100]):
            yield x,q,y,dict(seed=seed,n=n,p=p,family=family,kernel=kernel,storage=storage,k=k,max_iter=iterations,gamma=.4,alpha=.2,tol=1e-8)

    for family,kernel,storage,control in itertools.product([0,1],['rbf','knn'],[0,2],range(3)):
        if control==0:
            x=np.zeros((1,1));q=np.array([[0.],[1.],[-1.]]);y=np.array([-7])
        else:
            x=np.column_stack([np.array([-2.,-1.,0.,2.,3.,4.]),np.array([0.,1.,0.,0.,1.,0.])])
            q=x[[0,2,5]].copy();y=np.array([-7,-1,-1,11,-1,-1])
        n,p=x.shape
        yield x,q,y,dict(seed=seed,n=n,p=p,family=family,kernel=kernel,storage=storage,k=n,max_iter=4 if control==2 else 150,gamma=0. if control==1 else .4,alpha=.8,tol=0. if control==2 else 1e-10)


def storage(a):
    return [a.data.copy(),a.indices.copy(),a.indptr.copy()] if hasattr(a,'indptr') else [a.copy()]


def same(a,saved):
    return all(np.array_equal(x,y) for x,y in zip(storage(a),saved))


def array(a):
    a=np.asarray(a)
    if not np.issubdtype(a.dtype,np.floating):return a.tolist()
    def scalar(v):return float(v) if np.isfinite(v) else 'nan' if np.isnan(v) else 'inf' if v>0 else '-inf'
    return np.array([scalar(v) for v in a.ravel()],dtype=object).reshape(a.shape).tolist()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    assert sklearn.__version__=='1.6.1'
    records=[];queries=0;rejections=0;nonfinite=0
    for seed in [0,7]:
        for x,q,y,cfg in fixtures(seed):
            train=x.copy() if cfg['storage']==0 else sparse(x,cfg['storage']);saved=storage(train)
            options=dict(kernel=cfg['kernel'],gamma=cfg['gamma'],n_neighbors=cfg['k'],max_iter=cfg['max_iter'],tol=cfg['tol'])
            model=LabelPropagation(**options) if cfg['family']==0 else LabelSpreading(alpha=cfg['alpha'],**options)
            record=dict(cfg,queries=[])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');model.fit(train,y)
                record.update(classes=model.classes_.tolist(),n_features=model.n_features_in_,n_iter=model.n_iter_,distributions=array(model.label_distributions_),transduction=model.transduction_.tolist())
                graph=model._build_graph()
                record['graph_storage']='csr' if hasattr(graph,'indptr') else 'coo' if scipy.sparse.issparse(graph) else 'dense'
                record['graph']=array(graph.toarray() if scipy.sparse.issparse(graph) else graph)
                if cfg['kernel']=='knn':record['neighbor_method']=model.nn_fit._fit_method
                for query_storage in range(3):
                    test=q.copy() if query_storage==0 else sparse(q,query_storage)
                    result=dict(storage=query_storage)
                    try:
                        prob=model.predict_proba(test);pred=model.predict(test);queries+=1
                        count=int(np.count_nonzero(~np.isfinite(prob)));nonfinite+=count
                        result.update(probabilities=array(prob),predictions=pred.tolist(),nonfinite=count)
                    except ValueError as error:
                        rejections+=1;result['source_error']=str(error)
                    record['queries'].append(result)
                record['input_storage_unchanged']=same(train,saved)
                record['warnings']=[str(w.message) for w in caught]
            records.append(record)
    source=Path(sklearn.__file__).parent;sp=Path(scipy.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['semi_supervised/_label_propagation.py','neighbors/_base.py','metrics/pairwise.py']}
    sources[str(sp/'sparse/csgraph/_laplacian.py')]=sha(sp/'sparse/csgraph/_laplacian.py')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,fits=len(records),successful_queries=queries,query_rejections=rejections,nonfinite_probability_entries=nonfinite,source_sha256=sources,validator_sha256=sha(__file__),records=records),indent=2)+'\n')
    print(len(records),'Source fits;',queries,'successful queries;',rejections,'query rejections;',nonfinite,'nonfinite probability entries',flush=True)


if __name__=='__main__':main()
