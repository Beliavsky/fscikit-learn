"""CSR RadiusNeighborsRegressor/Classifier targets, probabilities and mixed queries."""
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
from sklearn.neighbors import RadiusNeighborsRegressor,RadiusNeighborsClassifier,radius_neighbors_graph
from sklearn.metrics import r2_score,accuracy_score
from compare_sparse_neighbors import sparse

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    from compare_sparse_knn import fixtures as base_fixtures
    for x,q,y,truth,sw,base in base_fixtures(seed):
        aliases=[base['metric']]
        if not base['mutate']:
            aliases={0:[0,9],1:[1,10,11],6:[6,8]}.get(base['metric'],aliases)
        for metric in aliases:
            cfg=dict(base,metric=metric)
            for radius in ([1.2] if cfg['mutate'] else [0.,.6,1.5,np.inf]):
                for outlier in ([0] if cfg['mode']==0 else [0,1,2]):
                    score=(cfg['mode']==0 and np.isinf(radius) and cfg['metric']!=3) or (
                        cfg['mode']==1 and (y.shape[1]==1 or cfg['kind']==3 and outlier!=2))
                    settings=dict(cfg,radius=radius,outlier=outlier,score=score)
                    settings.pop('k')
                    yield x,q,y,truth,sw,settings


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
            data=args.results_dir/'radius_input.txt';output=args.results_dir/'radius_actual.txt'
            with data.open('w') as stream:
                stream.write(' '.join(map(str,[n,p,m,t,cfg['mode'],int(cfg['matrix_target']),
                    cfg['training'],cfg['query'],cfg['metric'],cfg['weights'],int(cfg['score']),int(cfg['mutate']),cfg['outlier']]))+'\n')
                stream.write(str(cfg['radius'])+'\n')
                for a in [sw[None],x,q,y,truth]:np.savetxt(stream,a,fmt='%.17g')
            train=x.copy() if cfg['training']==0 else sparse(x,cfg['training'])
            query=None if cfg['query']==0 else q.copy() if cfg['query']==1 else sparse(q,cfg['query']-1)
            metric=['euclidean','manhattan','cosine','precomputed','minkowski','minkowski','minkowski','minkowski','minkowski','l2','l1','cityblock'][cfg['metric']]
            power={4:1,5:2,6:3,7:np.inf,8:.5}.get(cfg['metric'],2)
            constructor=RadiusNeighborsClassifier if cfg['mode'] else RadiusNeighborsRegressor
            error=None
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                try:
                    options={}
                    if cfg['mode']:
                        options['outlier_label']=[None,'most_frequent',([-99,99] if t>1 else -99)][cfg['outlier']]
                    model=constructor(radius=cfg['radius'],metric=metric,p=power,
                        weights='distance' if cfg['weights'] else 'uniform',algorithm='brute',**options)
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
            if error is None:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    graphs=[radius_neighbors_graph(model,cfg['radius'],mode='distance',metric=metric,p=power,
                        include_self=include_self) for include_self in [False,True]]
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
                for include_self,graph in enumerate(graphs):
                    np.testing.assert_array_equal(vector(int),[n,n,graph.nnz],err_msg=str(cfg))
                    np.testing.assert_array_equal(vector(int),graph.indptr,err_msg=str(cfg))
                    np.testing.assert_array_equal(vector(int),graph.indices,err_msg=str(cfg))
                    np.testing.assert_allclose(vector(),graph.data,rtol=3.e-8,atol=3.e-8,err_msg=str(cfg))
                    record('functional_graph_'+str(include_self))
                assert not list(lines)
            count+=1
        print('seed',seed,'CSR supervised radius passed',flush=True)
    assert sha(executable)==digest
    report=dict(verification_complete=True,sklearn=sklearn.__version__,fixtures=count,checks=checks,
                source_rejections=rejected,executable_sha256=digest,validator_sha256=sha(__file__))
    (args.results_dir/'sparse_radius.json').write_text(json.dumps(report,indent=2)+'\n')
    print(count,'fixtures;',len(checks),'groups;',len(rejected),'source rejections')


if __name__=='__main__':main()
