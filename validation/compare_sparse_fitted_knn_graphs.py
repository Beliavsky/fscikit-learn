"""Strict cosine graphs for CSR-fitted NN/KNN estimators across storage modes."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
import scipy.sparse._sparsetools as sparse_binary
import sklearn.utils.sparsefuncs_fast as normalization_binary
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier,KNeighborsRegressor,kneighbors_graph
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    for n,p in [(1,1),(13,3),(33,5)]:
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(n,p));x[rng.random(x.shape)<.4]=0
        if n>4:x[4]=x[0]
        x[-1]=0
        for storage,k,same,mode in itertools.product([1,2,3],sorted({1,min(3,n),max(1,n-1),n}),[False,True],[0,1]):
            if not same and k==n:continue
            yield sparse(x,storage),dict(seed=seed,n=n,p=p,storage=storage,k=k,include_self=same,mode=mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--seed',type=int,action='append')
    args=parser.parse_args();args.report=args.report.resolve()
    work=args.report.parent;work.mkdir(parents=True,exist_ok=True)
    executable=args.executable.resolve();digest=sha(executable);validator_digest=sha(__file__)
    source=Path(sklearn.__file__).parent;scipy_source=Path(scipy.__file__).parent
    sources={str(source/name):sha(source/name) for name in ['neighbors/_base.py','neighbors/_graph.py','metrics/pairwise.py','preprocessing/_data.py','utils/sparsefuncs_fast.pyx']}
    sources.update({str(scipy_source/name):sha(scipy_source/name) for name in ['sparse/_compressed.py','sparse/_csr.py']})
    for module in [sparse_binary,normalization_binary]:sources[module.__file__]=sha(module.__file__)
    configurations=[];expected=[];text=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for seed in args.seed or [0,7,42,2026,314159]:
            for train,cfg in fixtures(seed):
                n,p=train.shape
                text.extend([' '.join(map(str,[n,p,train.nnz,cfg['k'],int(cfg['include_self']),cfg['mode']])),
                    ' '.join(map(str,train.indptr+1)),' '.join(map(str,train.indices+1)),
                    ' '.join(format(float(v),'.17g') for v in train.data)])
                for family,cls in enumerate([NearestNeighbors,KNeighborsClassifier,KNeighborsRegressor]):
                    model=cls(metric='cosine',algorithm='brute')
                    model.fit(train) if family==0 else model.fit(train,np.arange(n)%2 if family==1 else np.arange(n))
                    expected.append(kneighbors_graph(model,cfg['k'],mode='distance' if cfg['mode']==0 else 'connectivity',metric='cosine',include_self=cfg['include_self']))
                    configurations.append(dict(cfg,family=family))
            print('Prepared Source fitted CSR cosine graph fixtures for seed',seed,flush=True)
    input_path=work/'fitted_knn_input.txt';input_path.write_text('\n'.join(text)+'\n')
    run=subprocess.run([str(executable)],input=input_path.read_text(),capture_output=True,text=True)
    (work/'fitted_knn_output.txt').write_text(run.stdout);(work/'fitted_knn_stderr.txt').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-1000:],run.stderr[-1000:])
    lines=iter(run.stdout.splitlines());differences=[];passed=0
    for cfg,want in zip(configurations,expected):
        actual=[np.fromstring(next(lines),sep=' ',dtype=dtype) for dtype in [int,int,float]]
        for field,a,b in zip(['indptr','indices','data'],actual,[want.indptr+1,want.indices+1,want.data]):
            equal=np.array_equal(a,b) if field!='data' else np.allclose(a,b,rtol=3e-8,atol=3e-8)
            if not equal:differences.append(dict(cfg,field=field,actual=a.tolist(),expected=b.tolist()))
            else:passed+=1
    assert not list(lines)
    assert sha(executable)==digest and sha(__file__)==validator_digest
    assert all(sha(path)==value for path,value in sources.items())
    result=dict(verification_complete=not differences,fixtures=len(configurations),passed_groups=passed,
        inventory=configurations,differences=differences,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,
        executable_sha256=digest,validator_sha256=validator_digest,source_sha256=sources,input_sha256=sha(input_path))
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    assert not differences,[(item['seed'],item['storage'],item['k'],item['include_self'],item['family'],item['field']) for item in differences]
    print(len(configurations),'fitted CSR KNN graphs;',passed,'comparison groups; strict parity PASS',flush=True)


if __name__=='__main__':main()
