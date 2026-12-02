"""CSR KNeighborsRegressor/Classifier targets, probabilities and mixed queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import warnings
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.sparse import csr_matrix
import sklearn
from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
from sklearn.metrics import r2_score,accuracy_score
from compare_sparse_neighbors import sparse

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    rng=np.random.default_rng(seed)
    features=rng.normal(size=(13,3));features[rng.random(features.shape)<.3]=0;features[4]=features[0]
    queries=rng.normal(size=(5,3));queries[0]=features[0];queries[-1]=0
    configs=[(1,2,0),(2,3,1),(2,1,2),(1,0,2),(0,3,2),(0,2,0),(2,2,0),(3,4,3)]
    for mode in [0,1]:
        for metric in range(8):
            for weights in [0,1]:
                for training,query,kind in configs:
                    x,q=features,queries
                    if metric==3:
                        x=np.linalg.norm(features[:,None]-features[None,:],axis=2)
                        q=np.linalg.norm(queries[:,None]-features[None,:],axis=2)
                    t=2 if kind>=2 else 1
                    if mode==0:
                        coefficients=rng.normal(size=(3,t))
                        y=features@coefficients+rng.normal(size=(13,t))*.05
                        truth=queries@coefficients
                    else:
                        labels=[np.array([-7,4,11]),np.array([-9,2])]
                        if kind==3:labels=[np.array([0,1])]*2
                        y=np.column_stack([labels[j][np.arange(13)%len(labels[j])] for j in range(t)])
                        truth=np.column_stack([labels[j][rng.integers(0,len(labels[j]),5)] for j in range(t)])
                    if query==0:q=x;truth=y
                    sw=rng.uniform(.1,2,len(q));sw[0]=0
                    yield x,q,y,truth,sw,dict(seed=seed,mode=mode,metric=metric,weights=weights,
                        training=training,query=query,kind=kind,matrix_target=kind!=0,k=3,
                        score=mode==0 or t==1 or kind==3,mutate=False)
        for weights in [0,1]:
            y=features[:,:2] if mode==0 else np.column_stack([np.arange(13)%2,(np.arange(13)//2)%2])
            truth=queries[:,:2] if mode==0 else np.zeros((5,2),dtype=int)
            yield features,queries,y,truth,np.ones(5),dict(seed=seed,mode=mode,metric=1,weights=weights,
                training=2,query=1,kind=3,matrix_target=True,k=3,score=True,mutate=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,action='append')
    args=parser.parse_args();args.results_dir.mkdir(parents=True,exist_ok=True)
    executable=args.executable.resolve();digest=sha(executable)
    checks=[];rejected=[];count=0
    for seed in args.seed or [0,7,42,2026,314159]:
        for x,q,y,truth,sw,cfg in fixtures(seed):
            n,p=x.shape;m=len(q);t=y.shape[1]
            data=args.results_dir/'knn_input.txt';output=args.results_dir/'knn_actual.txt'
            with data.open('w') as stream:
                stream.write(' '.join(map(str,[n,p,m,t,cfg['mode'],int(cfg['matrix_target']),cfg['k'],
                    cfg['training'],cfg['query'],cfg['metric'],cfg['weights'],int(cfg['score']),int(cfg['mutate'])]))+'\n')
                for a in [sw[None],x,q,y,truth]:np.savetxt(stream,a,fmt='%.17g')
            train=x.copy() if cfg['training']==0 else sparse(x,cfg['training'])
            query=None if cfg['query']==0 else q.copy() if cfg['query']==1 else sparse(q,cfg['query']-1)
            metric=['euclidean','manhattan','cosine','precomputed','minkowski','minkowski','minkowski','minkowski'][cfg['metric']]
            power={4:1,5:2,6:3,7:np.inf}.get(cfg['metric'],2)
            constructor=KNeighborsClassifier if cfg['mode'] else KNeighborsRegressor
            error=None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    model=constructor(n_neighbors=cfg['k'],metric=metric,p=power,
                        weights='distance' if cfg['weights'] else 'uniform',algorithm='brute')
                    model.fit(train,y if cfg['matrix_target'] else y[:,0])
                    if cfg['mutate']:model.predict(csr_matrix((1,p)))
                    predicted=model.predict(query).reshape(m,t)
                    if cfg['mode']:
                        proba=model.predict_proba(query)
                        if not isinstance(proba,list):proba=[proba]
                        classes=model.classes_ if model.outputs_2d_ else [model.classes_]
                    if cfg['score']:
                        expected_score=(accuracy_score(truth,predicted,sample_weight=sw) if cfg['mode']
                                        else r2_score(truth,predicted,sample_weight=sw))
                except (ValueError,TypeError) as source_error:error=source_error
            run=subprocess.run([str(executable),str(data),str(output)],cwd=ROOT,text=True,capture_output=True)
            diagnostic=run.stdout+run.stderr
            if error is not None:
                assert run.returncode and 'fscikit-learn:' in diagnostic,(cfg,repr(error),diagnostic)
                assert not any(marker in diagnostic for marker in ['SIGFPE','SIGSEGV','Fortran runtime error']),(cfg,diagnostic)
                rejected.append(dict(cfg,source_error=type(error).__name__,message=str(error)))
            else:
                assert run.returncode==0,(cfg,diagnostic)
                lines=iter(output.read_text().splitlines())
                def vector(dtype=float):return np.fromstring(next(lines),sep=' ',dtype=dtype)
                def matrix(rows,dtype=float):return np.array([vector(dtype) for _ in range(rows)])
                def record(name):checks.append(dict(cfg,name=name,passed=True))
                np.testing.assert_array_equal(vector(int),[p,n,t,int(cfg['matrix_target'] if not cfg['mode'] else t>1)])
                record('metadata')
                actual=matrix(m,int if cfg['mode'] else float)
                if cfg['mode']:np.testing.assert_array_equal(actual,predicted,err_msg=str(cfg))
                else:np.testing.assert_allclose(actual,predicted,rtol=3.e-8,atol=3.e-8,err_msg=str(cfg))
                record('prediction')
                if cfg['mode']:
                    for j in range(t):
                        assert vector(int)[0]==len(classes[j])
                        np.testing.assert_array_equal(vector(int),classes[j])
                        np.testing.assert_allclose(matrix(m),proba[j],rtol=3.e-8,atol=3.e-8,err_msg=str((cfg,j)))
                        record('probability_'+str(j))
                if cfg['score']:
                    np.testing.assert_allclose(vector(),[expected_score],rtol=3.e-8,atol=3.e-8,err_msg=str(cfg))
                    record('score')
                assert not list(lines)
            count+=1
        print('seed',seed,'CSR supervised KNN passed',flush=True)
    assert sha(executable)==digest
    report=dict(verification_complete=True,sklearn=sklearn.__version__,fixtures=count,checks=checks,
                source_rejections=rejected,executable_sha256=digest,validator_sha256=sha(__file__))
    (args.results_dir/'sparse_knn.json').write_text(json.dumps(report,indent=2)+'\n')
    print(count,'fixtures;',len(checks),'groups;',len(rejected),'source rejections')


if __name__=='__main__':main()
