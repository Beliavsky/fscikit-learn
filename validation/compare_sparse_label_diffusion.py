"""Strict dense/CSR label diffusion reference checks, including NaN probability masks."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
from sklearn.semi_supervised import LabelPropagation,LabelSpreading
from probe_sparse_label_diffusion import fixtures
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def request(train,query,y,cfg,query_storage):
    text=[' '.join(map(str,[cfg['n'],cfg['p'],query.shape[0],train.nnz,query.nnz,cfg['family'],int(cfg['storage']!=0),int(query_storage!=0),cfg['k'],cfg['max_iter'],cfg['gamma'],cfg['alpha'],cfg['tol'],cfg['kernel']]))]
    for i,a in enumerate([train,query]):
        text.extend([' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(float(v),'.17g') for v in a.data)])
        if i==0:text.append(' '.join(map(str,y)))
    return '\n'.join(text)+'\n'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--seed',type=int,action='append');args=ap.parse_args()
    args.report.parent.mkdir(parents=True,exist_ok=True);digest=sha(args.executable)
    source=Path(sklearn.__file__).parent;sp=Path(scipy.__file__).parent
    sources={str(source/p):sha(source/p) for p in ['semi_supervised/_label_propagation.py','neighbors/_base.py','metrics/pairwise.py']}
    sources[str(sp/'sparse/csgraph/_laplacian.py')]=sha(sp/'sparse/csgraph/_laplacian.py')
    inputs={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_label_diffusion.py','probe_sparse_label_diffusion.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    requests=[];expected=[];rejected=[];inventory=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for seed in args.seed or [0,7,42,2026,314159]:
            for x,q,y,cfg in fixtures(seed):
                train=sparse(x,max(1,cfg['storage']));train_input=x.copy() if cfg['storage']==0 else train.copy()
                for qs in range(3):
                    query=sparse(q,max(1,qs));query_input=q.copy() if qs==0 else query.copy()
                    options=dict(kernel=cfg['kernel'],gamma=cfg['gamma'],n_neighbors=cfg['k'],max_iter=cfg['max_iter'],tol=cfg['tol'])
                    model=LabelPropagation(**options) if cfg['family']==0 else LabelSpreading(alpha=cfg['alpha'],**options)
                    model.fit(train_input.copy(),y)
                    text=request(train,query,y,cfg,qs);configuration=dict(cfg,query_storage=qs)
                    try:
                        prob=model.predict_proba(query_input);pred=model.predict(query_input)
                    except ValueError as e:
                        rejected.append((text,configuration,str(e)));continue
                    target=np.array([-7,11,-7]);weights=np.arange(1,4,dtype=float)
                    fields=[('metadata',np.array([model.n_features_in_,len(model.classes_),model.n_iter_,int(model.n_iter_<model.max_iter)])),('classes',model.classes_),('transduction',model.transduction_),('distributions',model.label_distributions_.ravel()),('probabilities',prob.ravel()),('predictions',pred),('weighted_score',np.array([model.score(query_input,target,sample_weight=weights)]))]
                    requests.append(text);inventory.append(configuration);expected.append(fields)
            print('Prepared label diffusion Source seed',seed,flush=True)
    run=subprocess.run([str(args.executable.resolve())],input=''.join(requests),text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-1200:],run.stderr[-1200:])
    lines=iter(run.stdout.splitlines());differences=[];passed=0;nan_entries=0
    for cfg,fields in zip(inventory,expected):
        for name,want in fields:
            actual=np.fromstring(next(lines),sep=' ')
            exact=name in ['metadata','classes','transduction','predictions']
            equal=actual.shape==want.shape and (np.array_equal(actual,want) if exact else np.allclose(actual,want,rtol=3e-8,atol=3e-8,equal_nan=True))
            if equal:passed+=1
            else:differences.append(dict(cfg,field=name,actual=actual.tolist(),expected=want.tolist()))
            if name=='probabilities':nan_entries+=int(np.count_nonzero(np.isnan(want)))
    assert not list(lines)
    rejections=[]
    for text,cfg,error in rejected:
        run=subprocess.run([str(args.executable.resolve())],input=text,text=True,capture_output=True)
        output=run.stdout+run.stderr
        assert run.returncode and 'tree label diffusion queries require dense input' in output,(cfg,output)
        assert not any(s in output for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(cfg,output)
        rejections.append(dict(cfg,source_error=error,passed=True))
    assert sha(args.executable)==digest
    assert all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in inputs.items())
    report=dict(verification_complete=not differences,fixtures=len(inventory),passed_groups=passed,source_rejections=rejections,nonfinite_probability_entries=nan_entries,inventory=inventory,differences=differences,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest,validator_sha256=sha(__file__),source_sha256=sources,inputs_sha256=inputs)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    assert not differences,[(d['seed'],d['n'],d['family'],d['kernel'],d['storage'],d['query_storage'],d['k'],d['max_iter'],d['field']) for d in differences[:30]]
    print(len(inventory),'label diffusion fixtures;',passed,'groups;',len(rejections),'paired query rejections;',nan_entries,'NaN probability entries PASS',flush=True)


if __name__=='__main__':main()
