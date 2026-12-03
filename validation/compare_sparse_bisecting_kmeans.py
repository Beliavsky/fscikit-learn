"""CSR BisectingKMeans exact hierarchy and mixed-storage query comparisons."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy
import sklearn
from sklearn.cluster import BisectingKMeans
from compare_bisecting_kmeans import tree_arrays
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cases(seed,n,p):
    rng=np.random.default_rng(seed);original=rng.normal(size=(n,p));original[rng.random(original.shape)<.3]=0
    w0=rng.uniform(.2,2,n);w0[0]=0
    for case in range(22):
        x, w = original.copy(), np.ones(n)
        options = dict(n_clusters=8, n_init=1, max_iter=300, random_state=seed, tol=1e-4,
                       init="random", bisecting_strategy="biggest_inertia", algorithm="lloyd")
        operation = 1
        if case == 1: options["init"] = "k-means++"
        if case == 2: options["bisecting_strategy"] = "largest_cluster"
        if case == 3: options["algorithm"] = "elkan"
        if case == 4: options.update(init="k-means++", algorithm="elkan", n_init=4)
        if case == 5: w = w0.copy()
        if case == 6: w = w0.copy(); options.update(init="k-means++", n_init=3, bisecting_strategy="largest_cluster")
        if case == 7: options.update(max_iter=1, init="k-means++")
        if case == 8: options.update(tol=100., algorithm="elkan", init="k-means++")
        if case == 9: options["n_clusters"] = 1; w = w0.copy()
        if case == 10: options.update(n_clusters=2, n_init=5); operation = 2
        if case == 11: options.update(n_clusters=4, init="k-means++"); operation = 3
        if case == 12: x[:] = 2
        if case == 13: x[:, 1:] = 0; options.update(init="k-means++", n_init=2)
        if case == 14: options.update(n_clusters=3, algorithm="elkan", bisecting_strategy="largest_cluster"); w = w0.copy()
        if case == 15: options.update(n_clusters=1); w[:] = 0
        if case == 16: x += 100
        if case == 17: options.update(max_iter=1, algorithm="elkan")
        if case == 18: options.update(n_clusters=2, init="k-means++"); w[:] = 0; w[-1] = 1
        if case == 19: options.update(init="k-means++", algorithm="elkan", tol=0.)
        if case == 20: x[:] = 2; options.update(init="k-means++", algorithm="elkan")
        if case == 21: options["n_clusters"] = n
        yield x,w,options,operation,case


def request(x,q,w,qw,options,operation,storage,query_storage,refit):
    rows=[' '.join(map(str,[*x.shape,q.shape[0],x.nnz,q.nnz,storage,query_storage,operation,refit])),
      ' '.join(map(str,[options['n_clusters'],options['n_init'],options['max_iter'],options['random_state'],options['tol']])),
      ' '.join([options['init'],options['bisecting_strategy'],options['algorithm']])]
    for a,weight in [(x,w),(q,qw)]:rows.extend([' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(float(v),'.17g') for v in a.data),' '.join(format(float(v),'.17g') for v in weight)])
    return '\n'.join(rows)+'\n'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--seed',action='append',type=int);args=ap.parse_args()
    args.report.parent.mkdir(parents=True,exist_ok=True);digest=sha(args.executable)
    source=Path(sklearn.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['cluster/_bisect_k_means.py','cluster/_kmeans.py','cluster/_k_means_common.pyx','cluster/_k_means_lloyd.pyx','cluster/_k_means_elkan.pyx']}
    import importlib
    for name in ['sklearn.cluster._k_means_common','sklearn.cluster._k_means_lloyd','sklearn.cluster._k_means_elkan']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    local={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_bisecting_kmeans.py','compare_bisecting_kmeans.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    requests=[];expected=[];inventory=[];rejected=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for seed in args.seed or [0,7,42,2026,314159]:
            n,p={0:(31,2),7:(27,3),42:(32,4),2026:(25,5),314159:(33,17)}.get(seed,(27,3))
            for dense,w,options,operation,case in cases(seed,n,p):
                for layout,qs,refit in itertools.product([1,2,3],[0,1],[0,1] if case in [0,4,9,11] else [0]):
                    train=sparse(dense,layout);query=sparse(dense[:7]+.137,layout);qw=np.arange(1,query.shape[0]+1,dtype=float)
                    model=BisectingKMeans(**options);extra={};cfg=dict(seed=seed,n=n,p=p,case=case,layout=layout,query_storage=qs,refit=refit)
                    text=request(train,query,w,qw,options,operation,1,qs,refit)
                    try:
                        if refit:model.fit(train.toarray()+100,sample_weight=w)
                        if operation==2:extra['fit_predict']=model.fit_predict(train.copy(),sample_weight=w)
                        elif operation==3:extra['fit_transform']=model.fit_transform(train.copy(),sample_weight=w)
                        else:model.fit(train.copy(),sample_weight=w)
                        test=query.toarray() if qs==0 else query.copy()
                        want=dict(centers=model.cluster_centers_,labels=model.labels_,inertia=[model.inertia_],predict=model.predict(test),transform=model.transform(test),query_score=[model.score(test,sample_weight=qw)],train_predict=model.predict(train.copy()),train_score=[model.score(train.copy()),model.score(train.copy(),sample_weight=w)],meta=[p,2*model.n_clusters-1],**tree_arrays(model,sparse_fit=True),**extra)
                    except (ValueError,IndexError) as error:
                        rejected.append((text,cfg,str(error)));continue
                    requests.append(text);expected.append(want);inventory.append(cfg)
            print('Prepared sparse bisecting Source seed',seed,flush=True)
    run=subprocess.run([str(args.executable.resolve())],input=''.join(requests),text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-1500:],run.stderr[-1500:])
    records=[];record={}
    for line in run.stdout.splitlines():
        if line=='END':records.append(record);record={};continue
        name,*values=line.split();assert name not in record;record[name]=np.array(values,dtype=float)
    assert not record and len(records)==len(expected),(len(records),len(expected))
    differences=[];passed=0
    exact_fields={'labels','predict','train_predict','children','tree_labels','tree_counts','meta','fit_predict'}
    for cfg,actual,want in zip(inventory,records,expected):
        assert actual.keys()==want.keys(),(cfg,actual.keys()^want.keys())
        for name,value in want.items():
            value=np.asarray(value).ravel(order='F');equal=actual[name].shape==value.shape and (np.array_equal(actual[name],value) if name in exact_fields else np.allclose(actual[name],value,rtol=3e-8,atol=3e-8))
            if equal:passed+=1
            else:differences.append(dict(cfg,field=name,actual=actual[name].tolist(),expected=value.tolist()))
    rejections=[]
    for text,cfg,error in rejected:
        run=subprocess.run([str(args.executable.resolve())],input=text,text=True,capture_output=True)
        output=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in output,(cfg,error,output[-1000:])
        assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(cfg,output)
        rejections.append(dict(cfg,source_error=error,passed=True))
    assert sha(args.executable)==digest and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in local.items())
    report=dict(verification_complete=not differences,fixtures=len(inventory),passed_groups=passed,inventory=inventory,differences=differences,rejections=rejections,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest,validator_sha256=sha(__file__),source_sha256=sources,inputs_sha256=local)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    assert not differences,[(d['seed'],d['case'],d['layout'],d['query_storage'],d['refit'],d['field']) for d in differences[:30]]
    print(len(inventory),'CSR bisecting fixtures;',passed,'groups;',len(rejections),'paired rejections PASS',flush=True)


if __name__=='__main__':main()
