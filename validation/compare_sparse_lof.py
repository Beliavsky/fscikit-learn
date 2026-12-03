"""LOF reference comparisons for dense/CSR fits, mixed novelty queries and precomputed graphs."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse._sparsetools as sparse_binary
import sklearn.utils.sparsefuncs_fast as normalization_binary
import numpy._core._multiarray_umath as numpy_binary
from scipy.sparse import csr_matrix
import sklearn
from sklearn.neighbors import LocalOutlierFactor
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures(seed):
    for n,p in [(9,3),(23,17)]:
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(n,p));x[rng.random(x.shape)<.5]=0;x[3]=x[0];x[-1]=0
        q=rng.normal(size=(4,p));q[0]=x[0];q[-1]=0
        for metric,power in [('euclidean',2),('l2',2),('manhattan',2),('l1',2),('cosine',2),('minkowski',1),('minkowski',2),('precomputed',2)]:
            a,b=x,q
            if metric=='precomputed':
                a=np.linalg.norm(x[:,None]-x[None,:],axis=2)
                b=np.linalg.norm(q[:,None]-x[None,:],axis=2)
            for fit,query,k,cont,nov in itertools.product(range(4),range(3),[1,3,n-1,n+5],[-1.,.2,.5],[False,True]):
                if not nov and query:continue
                if metric=='precomputed' and fit==2:continue
                train=csr_matrix(a) if fit==0 else sparse(a,fit)
                test=csr_matrix(b) if query==0 else sparse(b,query)
                # A complete precomputed graph retains explicit zero edges.
                if metric=='precomputed':train=sparse(a,3);test=sparse(b,3)
                yield train,test,dict(seed=seed,n=n,p=train.shape[1],fit=fit,query=query,k=k,contamination=cont,novelty=nov,metric=metric,power=power,algorithm='brute')
        # Exercise the new dense query dispatch across both automatic tree selection and explicit trees.
        for algorithm,metric,k in itertools.product(['auto','kd_tree','ball_tree'],['euclidean','manhattan','minkowski'],[1,3,n-1]):
            yield csr_matrix(x),csr_matrix(q),dict(seed=seed,n=n,p=p,fit=0,query=0,k=k,contamination=.2,novelty=True,metric=metric,power=3 if metric=='minkowski' else 2,algorithm=algorithm)
    # Entirely empty feature storage and exact duplicate reachability.
    for metric,fit,query in itertools.product(['euclidean','manhattan','cosine'],[0,1,2,3],[0,1,2]):
        yield sparse(np.zeros((6,2)),max(1,fit)),sparse(np.zeros((2,2)),max(1,query)),dict(seed=seed,n=6,p=2,fit=fit,query=query,k=2,contamination=-1.,novelty=True,metric=metric,power=2,algorithm='brute')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
    ap.add_argument('--seed',action='append',type=int)
    args=ap.parse_args();args.report.parent.mkdir(parents=True,exist_ok=True)
    digest=sha(args.executable);validator=sha(__file__)
    source=Path(sklearn.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['neighbors/_lof.py','neighbors/_base.py','metrics/pairwise.py','preprocessing/_data.py']}
    scipy_source=Path(scipy.__file__).parent
    sources.update({str(scipy_source/p):sha(scipy_source/p) for p in ['sparse/_csr.py','sparse/_compressed.py']})
    for module in [sparse_binary,normalization_binary,numpy_binary]:sources[module.__file__]=sha(module.__file__)
    text=[];expected=[];inventory=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for seed in args.seed or [0,7,42,2026,314159]:
            for train,query,cfg in fixtures(seed):
                x=train.toarray() if cfg['fit']==0 else train.copy()
                q=query.toarray() if cfg['query']==0 else query.copy()
                model=LocalOutlierFactor(n_neighbors=cfg['k'],contamination='auto' if cfg['contamination']==-1 else cfg['contamination'],novelty=cfg['novelty'],metric=cfg['metric'],p=cfg['power'],algorithm=cfg['algorithm'])
                labels=None
                if cfg['novelty']:model.fit(x)
                else:labels=model.fit_predict(x)
                fields=[('metadata',np.array([model.n_neighbors_,model.n_features_in_,model.n_samples_fit_])),('negative_outlier_factor',model.negative_outlier_factor_.copy()),('lrd',model._lrd.copy()),('k_distance',model._distances_fit_X_[:,-1].copy()),('offset',np.array([model.offset_]))]
                if cfg['novelty']:
                    fields.extend([('training_labels',model.predict()),('score_samples',model.score_samples(q)),('decision_function',model.decision_function(q)),('predict',model.predict(q))])
                else:fields.append(('fit_predict',labels))
                text.append(' '.join(map(str,[train.shape[0],train.shape[1],query.shape[0],train.nnz,query.nnz,cfg['k'],int(cfg['fit']!=0),int(cfg['query']!=0),int(cfg['novelty']),cfg['power'],cfg['contamination'],cfg['metric'],cfg['algorithm']])))
                for matrix in [train,query]:
                    text.extend([' '.join(map(str,matrix.indptr+1)),' '.join(map(str,matrix.indices+1)),' '.join(format(float(v),'.17g') for v in matrix.data)])
                inventory.append(cfg);expected.append(fields)
            print('Prepared LOF Source seed',seed,flush=True)
    input_text='\n'.join(text)+'\n'
    run=subprocess.run([str(args.executable.resolve())],input=input_text,text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-1500:],run.stderr[-1500:])
    lines=iter(run.stdout.splitlines());differences=[];passed=0
    for cfg,fields in zip(inventory,expected):
        for name,want in fields:
            actual=np.fromstring(next(lines),sep=' ')
            exact=name in ['metadata','training_labels','predict','fit_predict']
            equal=actual.shape==want.shape and (np.array_equal(actual,want) if exact else np.allclose(actual,want,rtol=3e-8,atol=3e-8))
            if equal:passed+=1
            else:differences.append(dict(cfg,field=name,actual=actual.tolist(),expected=want.tolist()))
    assert not list(lines)
    assert sha(args.executable)==digest and sha(__file__)==validator
    assert all(sha(p)==v for p,v in sources.items())
    result=dict(verification_complete=not differences,fixtures=len(inventory),passed_groups=passed,inventory=inventory,differences=differences,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest,validator_sha256=validator,source_sha256=sources,input_sha256=hashlib.sha256(input_text.encode()).hexdigest())
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    assert not differences,[(d['seed'],d['n'],d['metric'],d['fit'],d['query'],d['k'],d['field']) for d in differences[:30]]
    print(len(inventory),'LOF fixtures;',passed,'comparison groups PASS',flush=True)


if __name__=='__main__':main()
