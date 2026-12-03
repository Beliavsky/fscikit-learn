"""CSR graph transformers: Source shapes, CSR storage, names and identity queries."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsTransformer,RadiusNeighborsTransformer
from compare_sparse_neighbors import sparse
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    rng=np.random.default_rng(seed)
    features=rng.normal(size=(13,3));features[rng.random(features.shape)<.4]=0;features[4]=features[0]
    queries=rng.normal(size=(5,3));queries[0]=features[0];queries[-1]=0
    layouts=[(1,2),(2,3),(2,1),(1,0),(1,5),(2,5),(0,3),(0,2),(3,4),(2,6),(1,6)]
    for family,metric,mode,(training,query) in itertools.product(range(2),range(10),range(2),layouts):
        x,q=features,queries
        if metric==3:
            x=np.linalg.norm(features[:,None]-features[None,:],axis=2)
            q=np.linalg.norm(queries[:,None]-features[None,:],axis=2)
        if query in [0,5,6]:q=x
        for boundary in ([1,3,len(x)] if family==0 else [0.,.6,1.5,np.inf]):
            yield x,q,dict(seed=seed,family=family,metric=metric,mode=mode,training=training,query=query,
                k=boundary if family==0 else 2,radius=boundary if family==1 else 1.2,mutate=False)
    for family,mode in itertools.product(range(2),range(2)):
        yield features,queries,dict(seed=seed,family=family,metric=1,mode=mode,training=2,query=1,k=2,radius=1.2,mutate=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,action='append')
    args=parser.parse_args();args.results_dir=args.results_dir.resolve();args.results_dir.mkdir(parents=True,exist_ok=True)
    executable=args.executable.resolve();digest=sha(executable);checks=[];rejections=[];count=0
    for seed in args.seed or [0,7,42,2026,314159]:
        for x,q,cfg in fixtures(seed):
            n,p=x.shape;m=len(q)
            data=args.results_dir/'transformer_input.txt';output=args.results_dir/'transformer_actual.txt'
            with data.open('w') as stream:
                stream.write(' '.join(map(str,[n,p,m,cfg['k'],cfg['family'],cfg['mode'],cfg['training'],cfg['query'],cfg['metric'],int(cfg['mutate'])]))+'\n')
                stream.write(str(cfg['radius'])+'\n')
                np.savetxt(stream,x,fmt='%.17g');np.savetxt(stream,q,fmt='%.17g')
            metric=['euclidean','manhattan','cosine','precomputed','minkowski','minkowski','minkowski','l2','l1','cityblock'][cfg['metric']]
            power={4:1,5:2,6:3}.get(cfg['metric'],2)
            train=x.copy() if cfg['training']==0 else sparse(x,cfg['training'])
            query=(None if cfg['query']==0 else q.copy() if cfg['query']==1 else sparse(q,cfg['query']-1)
                   if cfg['query'] in [2,3,4] else train)
            constructor=KNeighborsTransformer if cfg['family']==0 else RadiusNeighborsTransformer
            options=dict(metric=metric,p=power,mode='distance' if cfg['mode']==0 else 'connectivity',algorithm='brute')
            options.update(dict(n_neighbors=cfg['k']) if cfg['family']==0 else dict(radius=cfg['radius']))
            error=None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    model=constructor(**options);model.fit(train)
                    if cfg['mutate']:model.transform(csr_matrix((1,p)))
                    expected=model.fit_transform(train) if cfg['query']==5 else model.transform(query)
                    names=model.get_feature_names_out()
                except (ValueError,TypeError) as source_error:error=source_error
            run=subprocess.run([str(executable),str(data),str(output)],cwd=ROOT,text=True,capture_output=True)
            diagnostic=run.stdout+run.stderr
            if error is not None:
                assert run.returncode and 'fscikit-learn:' in diagnostic,(cfg,repr(error),diagnostic)
                assert not any(marker in diagnostic for marker in ['SIGFPE','SIGSEGV','Fortran runtime error']),(cfg,diagnostic)
                rejections.append(dict(cfg,error=type(error).__name__,message=str(error)))
            else:
                assert run.returncode==0,(cfg,diagnostic)
                lines=iter(output.read_text().splitlines())
                def vector(dtype=float):return np.fromstring(next(lines),sep=' ',dtype=dtype)
                def record(name):checks.append(dict(cfg,name=name,passed=True))
                np.testing.assert_array_equal(vector(int),[p,n,n],err_msg=str(cfg));record('metadata')
                actual_names=[next(lines) for _ in range(n)]
                np.testing.assert_array_equal(actual_names,names,err_msg=str(cfg));record('names')
                np.testing.assert_array_equal(vector(int),[m,n,expected.nnz],err_msg=str(cfg));record('shape')
                np.testing.assert_array_equal(vector(int),expected.indptr,err_msg=str(cfg));record('indptr')
                np.testing.assert_array_equal(vector(int),expected.indices,err_msg=str(cfg));record('indices')
                np.testing.assert_allclose(vector(),expected.data,rtol=3.e-8,atol=3.e-8,err_msg=str(cfg));record('distances')
                assert not list(lines)
            count+=1
        print('seed',seed,'CSR graph transformer fixtures passed',flush=True)
    assert sha(executable)==digest
    result=dict(verification_complete=True,fixtures=count,checks=checks,source_rejections=rejections,
                sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__))
    (args.results_dir/'sparse_neighbor_transformers.json').write_text(json.dumps(result,indent=2)+'\n')
    print(count,'fixtures;',len(checks),'groups;',len(rejections),'Source rejections')


if __name__=='__main__':main()
