"""CSR AffinityPropagation similarities, exemplars, mixed predictions and refits."""
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,scipy,sklearn
from scipy.sparse import issparse
from sklearn.cluster import AffinityPropagation
from sklearn.exceptions import ConvergenceWarning
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixtures():
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        rng=np.random.default_rng(seed);base=rng.normal(scale=.3,size=(19,p))+np.repeat([-2.,0.,3.],[6,6,7])[:,None];base[rng.random(base.shape)<.3]=0
        for case in range(19):
            a=base.copy();options=dict(damping=.5,max_iter=200,convergence_iter=15,random_state=seed,preference=None)
            operation=1;training=1;refit=0
            if case==1:options['preference']=np.linspace(-12,-1,len(a))
            if case==2:options['preference']=np.array([-5.])
            if case==3:options.update(damping=.8,max_iter=500)
            if case==4:options.update(max_iter=1,convergence_iter=5)
            if case==5:a[:]=2
            if case==6:options['preference']=1.
            if case==7:operation=2
            if case==8:refit=1
            if case==9:training=0
            if case==10:training=0;refit=2
            if case==11:a=a[:1]
            if case==12:a=rng.normal(size=(7,7));refit=3
            if case==13:options['preference']=np.array([-10.,-1.])
            if case==14:options['preference']=np.linspace(-8,0,len(a)+3)
            if case==15:a[:]=2;options['preference']=np.r_[np.full(len(a),-5.),1.]
            if case==16:a=a[:1];options['preference']=np.array([-5.,1.])
            if case in [17,18]:
                options.update(preference=-1.e9,max_iter=1);refit=4;training=case-17
            for layout,query in itertools.product([1,2,3],[0,1]):
                x=sparse(a,layout);q=sparse(np.full((5,len(a)),.137) if refit==4 else a[:5]+.137,layout)
                yield x,q,options,dict(seed=seed,p=a.shape[1],case=case,layout=layout,query=query,training=training,operation=operation,refit=refit)

def request(x,q,o,cfg):
    prefs=np.array([]) if o['preference'] is None else np.atleast_1d(o['preference'])
    lines=[' '.join(map(str,[*x.shape,q.shape[0],x.nnz,q.nnz,cfg['training'],cfg['query'],cfg['operation'],cfg['refit'],len(prefs)])), ' '.join(map(str,[o['damping'],o['max_iter'],o['convergence_iter'],o['random_state']]))]
    for a in [x,q]:lines+=[' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(float(v),'.17g') for v in a.data)]
    if len(prefs):lines+=[' '.join(format(float(v),'.17g') for v in prefs)]
    return '\n'.join(lines)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();digest=sha(args.executable)
    sources={}
    for name in ['sklearn.cluster._affinity_propagation','sklearn.metrics.pairwise','sklearn.neighbors._base','sklearn.metrics._pairwise_distances_reduction._argkmin','scipy.sparse._csr','scipy.sparse._sparsetools','numpy._core._multiarray_umath']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    inputs={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_affinity.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    texts=[];expected=[];inventory=[]
    for x,q,o,cfg in fixtures():
        model=AffinityPropagation(**o);extra={};train=x.toarray() if cfg['training']==0 else x.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if cfg['refit']==1:model.fit(x.toarray()+20)
            if cfg['refit']==2:model.fit(x.copy())
            caught.clear()
            if cfg['operation']==2:extra['fit_predict']=model.fit_predict(train)
            else:model.fit(train)
            if cfg['refit']>=3:
                sim=-np.ones((len(model.labels_),len(model.labels_)));np.fill_diagonal(sim,0);model.affinity='precomputed';caught.clear();model.fit(sim)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
            want=dict(affinity=model.affinity_matrix_,indices=np.asarray(model.cluster_centers_indices_)+1,labels=model.labels_,meta=[model.n_features_in_,model.n_iter_,int(converged)],**extra)
            centers=model.cluster_centers_
            if issparse(centers):want.update(storage=[1],shape=centers.shape,ptr=centers.indptr+1,col=centers.indices+1,data=centers.data)
            else:want.update(storage=[0],centers=centers)
            want['predict']=model.predict(q.toarray() if cfg['query']==0 else q.copy())
        texts.append(request(x,q,o,cfg));expected.append(want);inventory.append(cfg)
    print('Prepared sparse affinity fixtures',len(inventory),flush=True)
    run=subprocess.run([str(args.executable.resolve())],input=''.join(texts),text=True,capture_output=True);args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1000:])
    records=[];record={}
    for line in run.stdout.splitlines():
        if line=='END':records.append(record);record={};continue
        name,*values=line.split();assert name not in record;record[name]=np.array(values,float)
    assert not record and len(records)==len(expected)
    differences=[];groups=0
    for cfg,actual,want in zip(inventory,records,expected):
        assert actual.keys()==want.keys(),(cfg,actual.keys()^want.keys())
        for name,value in want.items():
            value=np.asarray(value).ravel(order='F');got=actual[name];groups+=1
            same=got.shape==value.shape and (np.allclose(got,value,rtol=5e-13,atol=5e-13) if name=='affinity' else np.array_equal(got,value))
            if not same:differences.append(dict(cfg,field=name,actual=got.tolist(),expected=value.tolist()))
    assert sha(args.executable)==digest and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in inputs.items())
    args.report.write_text(json.dumps(dict(verification_complete=not differences,fixtures=len(inventory),groups=groups,inventory=inventory,differences=differences,source_sha256=sources,inputs_sha256=inputs,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest),indent=2)+'\n')
    assert not differences,[(d['seed'],d['case'],d['layout'],d['query'],d['field']) for d in differences[:25]]
    print(len(inventory),'CSR affinity fixtures;',groups,'groups PASS')
if __name__=='__main__':main()
