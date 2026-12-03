"""CSR MiniBatchKMeans fitting, mixed queries and complete streaming-state comparisons."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans
from compare_minibatch_kmeans import snapshot
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cases(seed,n,p):
    rng=np.random.default_rng(seed);original=rng.normal(size=(n,p));original[rng.random(original.shape)<.35]=0
    w0=rng.uniform(.2,2,n);w0[::7]=0
    for case in range(34):
        n=len(original)
        x,w = original.copy(),np.ones(n)
        options = dict(n_clusters=4, max_iter=25, batch_size=17, random_state=seed)
        operation,chunk,initial = 1,19,None
        if case == 1: options.update(init="random")
        if case == 2: options.update(init="random",n_init=5)
        if case == 3: options.update(n_init=4,init_size=21)
        if case == 4: w=w0
        if case == 5: options.update(reassignment_ratio=.5); w=w0
        if case == 6: options.update(tol=.02,max_no_improvement=None)
        if case == 7: options.update(max_no_improvement=0)
        if case == 8: options.update(max_iter=1,batch_size=n)
        if case == 9: options.update(compute_labels=False)
        if case == 10: options.update(max_no_improvement=None,reassignment_ratio=0)
        # Test init-size fallback without an ambiguous equal-count cap tie.
        if case == 11: options.update(init_size=2,batch_size=3,reassignment_ratio=0)
        if case == 12: options.update(n_clusters=1); w=w0
        if case == 13: initial=x[[1,5,10,15]].copy(); w=w0
        if case == 14: operation=3
        if case == 15: operation=4
        if case == 16: operation=2
        if case == 17: operation=2; w=w0; options.update(init="random")
        if case == 18: operation=2; options.update(compute_labels=False)
        if case == 19: operation=2; initial=x[[1,5,10,15]].copy(); w=w0
        if case == 20: operation=2; options.update(reassignment_ratio=.8); w=w0
        if case == 21: operation=5; w=w0
        if case == 22: operation=6; w=w0
        if case == 23: options.update(batch_size=1024,n_clusters=8)
        if case == 24: options.update(n_clusters=3,init_size=7,batch_size=2,reassignment_ratio=0)
        if case == 25: x[:,0]=1; options.update(tol=.001)
        # Exact zero centers avoid BLAS-dependent near-ties after averaging.
        if case == 26: x[:]=0; options.update(n_clusters=3,reassignment_ratio=0)
        if case == 27: x+=100; options.update(n_init=3)
        if case == 28: operation=2; options.update(n_clusters=1,batch_size=1); w=w0
        if case == 29: options.update(init="random",init_size=20); w=w0
        if case == 30: initial=x[[1,5,10,15]].copy(); w[:]=0
        if case == 31: operation=2; initial=x[[1,5,10,15]].copy(); w[:]=0
        # Distinct weights force an unambiguous reassignment cap ranking.
        if case == 32:
            n=4; x=12*np.eye(4,p); w=np.arange(1,5,dtype=float)
            initial=x.copy(); operation=2; chunk=4; options.update(reassignment_ratio=.9)
        # A huge budget must not overflow before two-step early stopping.
        if case == 33: options.update(n_clusters=1,max_iter=1000000000,batch_size=n,max_no_improvement=0)
        yield x,w,options,operation,chunk,initial,case
    for case in [34,35,36]:
        x=original.copy();w=np.ones(n);w[::3]=-0.1
        if case==35:w=-np.ones(n)
        options=dict(n_clusters=4,max_iter=3,batch_size=17,random_state=seed,reassignment_ratio=0)
        initial=x[[1,5,10,15]].copy()
        yield x,w,options,2 if case==36 else 1,19,initial,case


def request(x,q,w,qw,options,op,chunk,initial,fit_storage,query_storage):
    text=[' '.join(map(str,[*x.shape,q.shape[0],op,chunk,int(initial is not None),x.nnz,q.nnz,fit_storage,query_storage])),
      ' '.join(map(str,[options['n_clusters'],options.get('n_init',0),options['max_iter'],options['random_state'],options.get('batch_size',1024),options.get('init_size',0)])),
      ' '.join(map(str,[options.get('tol',0),options.get('reassignment_ratio',.01),options.get('max_no_improvement',10) if options.get('max_no_improvement',10) is not None else -1,options.get('compute_labels',True),options.get('init','k-means++') if isinstance(options.get('init','k-means++'),str) else 'k-means++']))]
    for a,weight in [(x,w),(q,qw)]:
        text.extend([' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(float(v),'.17g') for v in a.data),' '.join(format(float(v),'.17g') for v in weight)])
    if initial is not None:text.extend(' '.join(format(float(v),'.17g') for v in row) for row in initial)
    return '\n'.join(text)+'\n'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--seed',action='append',type=int);args=ap.parse_args()
    args.report.parent.mkdir(parents=True,exist_ok=True);digest=sha(args.executable)
    source=Path(sklearn.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['cluster/_kmeans.py','cluster/_k_means_minibatch.pyx','cluster/_k_means_common.pyx','cluster/_k_means_lloyd.pyx','utils/sparsefuncs_fast.pyx','metrics/pairwise.py']}
    for module_name in ['sklearn.cluster._k_means_minibatch','sklearn.cluster._k_means_common','sklearn.cluster._k_means_lloyd','sklearn.utils.sparsefuncs_fast']:
        import importlib
        module=importlib.import_module(module_name);sources[module.__file__]=sha(module.__file__)
    validators={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_minibatch_kmeans.py','compare_minibatch_kmeans.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    inputs=[];expected=[];inventory=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for seed in args.seed or [0,7,42,2026,314159]:
            for dense,w,options,op,chunk,initial,case in cases(seed,*{0:(301,2),7:(65,3),42:(88,4),2026:(49,5),314159:(81,17)}.get(seed,(65,3))):
                for layout,query_storage in itertools.product([1,2,3],[0,1]):
                    x=sparse(dense,layout)
                    query=dense[:7]+.137;q=sparse(query,layout)
                    qw=np.arange(1,len(query)+1,dtype=float)
                    fit_storage=2 if op in [5,6] else 3 if case==19 else 1
                    option=dict(options)
                    if initial is not None:option['init']=initial
                    model=MiniBatchKMeans(**option)
                    train=x.toarray() if fit_storage in [0,2] else x.copy()
                    test=q.toarray() if query_storage==0 else q.copy()
                    want={}
                    if op in [2,5,6]:
                        if op==5:model.fit(train,sample_weight=w);want.update(snapshot(model,'prefit_'))
                        for step,i in enumerate(range(0,x.shape[0],chunk),1):
                            batch=x[i:i+chunk].copy()
                            if fit_storage==0 or (fit_storage==3 and step%2==1):batch=batch.toarray()
                            model.partial_fit(batch,sample_weight=w[i:i+chunk]);want.update(snapshot(model,f'step{step}_'))
                        if op==6:model.fit(train,sample_weight=w)
                    elif op==3:want['fit_predict']=model.fit_predict(train,sample_weight=w)
                    elif op==4:want['fit_transform']=model.fit_transform(train,sample_weight=w)
                    else:model.fit(train,sample_weight=w)
                    want.update(snapshot(model))
                    want.update(predict=model.predict(test),transform=model.transform(test),training_score=[model.score(train),model.score(train,sample_weight=w)],query_score=[model.score(test,sample_weight=qw)])
                    inputs.append(request(x,q,w,qw,option,op,chunk,initial,fit_storage,query_storage));expected.append(want)
                    inventory.append(dict(seed=seed,n=x.shape[0],p=x.shape[1],case=case,layout=layout,fit_storage=fit_storage,query_storage=query_storage))
            print('Prepared sparse MiniBatchKMeans Source seed',seed,flush=True)
    run=subprocess.run([str(args.executable.resolve())],input=''.join(inputs),text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr[-2000:])
    records=[];current={}
    for line in run.stdout.splitlines():
        if line=='END':records.append(current);current={};continue
        name,*values=line.split();assert name not in current;current[name]=np.array(values,dtype=float)
    assert not current and len(records)==len(expected),(len(records),len(expected))
    differences=[];passed=0
    for cfg,actual,want in zip(inventory,records,expected):
        assert actual.keys()==want.keys(),(cfg,actual.keys()^want.keys())
        for name,value in want.items():
            value=np.asarray(value).ravel(order='F');exact=name.endswith(('labels','meta','n_iter')) or name in ['predict','fit_predict']
            equal=actual[name].shape==value.shape and (np.array_equal(actual[name],value) if exact else np.allclose(actual[name],value,atol=3e-8,rtol=3e-8))
            if equal:passed+=1
            else:differences.append(dict(cfg,field=name,actual=actual[name].tolist(),expected=value.tolist()))
    assert sha(args.executable)==digest
    assert all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in validators.items())
    report=dict(verification_complete=not differences,fixtures=len(inventory),passed_groups=passed,inventory=inventory,differences=differences,sklearn=sklearn.__version__,numpy=np.__version__,executable_sha256=digest,validator_sha256=sha(__file__),source_sha256=sources,inputs_sha256=validators)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    assert not differences,[(d['seed'],d['case'],d['layout'],d['query_storage'],d['field']) for d in differences[:30]]
    print(len(inventory),'CSR MiniBatchKMeans fixtures;',passed,'groups PASS',flush=True)


if __name__=='__main__':main()
