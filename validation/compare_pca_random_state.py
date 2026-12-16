"""PCA shared RandomState results, solver dispatch and exact subsequent draws."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy, sklearn
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.decomposition import PCA
import sklearn.decomposition._pca as pca_source
import sklearn.utils.extmath as randomized_source
import sklearn.utils._arpack as initial_source
import scipy.sparse.linalg._eigen._svds as svds_source
from compare_gp_kernels import block

SOLVERS=['full','randomized','covariance_eigh','arpack','auto']
NORMS=['auto','none','LU','QR']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def configurations():
    for storage,solver in [(0,s) for s in SOLVERS]+[(t,s) for t in [1,2] for s in ['covariance_eigh','arpack','auto']]:
        for seed,warm,borrowed,white in itertools.product([0,42,4294967295],[0,1],[0,1],[0,1]):
            yield dict(n=19,p=8,k=3,storage=storage,solver=solver,seed=seed,warm=warm,
                       borrowed=borrowed,white=white,power=0,extra=2,norm='auto',operation=(warm+white)%2)
    for n,p in [(8,19),(60,5),(30,510)]:
        for white,warm in itertools.product([0,1],[0,1]):
            yield dict(n=n,p=p,k=2,storage=0,solver='auto',seed=42,warm=warm,
                       borrowed=1,white=white,power=-1,extra=10,norm='auto',operation=white)
    for n,p in [(19,8),(8,19)]:
        for power,norm in [(1,'none'),(2,'auto'),(3,'LU'),(3,'QR'),(-1,'auto')]:
            yield dict(n=n,p=p,k=3,storage=0,solver='randomized',seed=4294967295,warm=1,
                       borrowed=1,white=0,power=power,extra=3,norm=norm,operation=1)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    groups=0;fits=0;failures=[];errors={};choices={};input_hash=hashlib.sha256();output_hash=hashlib.sha256()
    for index,c in enumerate(configurations()):
        data=np.random.RandomState(173+c['n']+c['p']).normal(size=(c['n'],c['p']))
        data[np.abs(data)<.45]=0
        x=[lambda a:a,csr_matrix,csc_matrix][c['storage']](data)
        rng=np.random.RandomState(c['seed'])
        if c['warm']:rng.normal()
        model=PCA(n_components=c['k'],svd_solver=c['solver'],whiten=bool(c['white']),
                  iterated_power='auto' if c['power']==-1 else c['power'],n_oversamples=c['extra'],
                  power_iteration_normalizer=c['norm'],random_state=rng if c['borrowed'] else 7)
        header=[c['n'],c['p'],c['k'],c['storage'],SOLVERS.index(c['solver']),c['white'],c['power'],
                c['extra'],NORMS.index(c['norm']),c['borrowed'],c['warm'],c['seed'],c['operation']]
        payload=' '.join(map(str,header))+'\n'+' '.join(format(v,'.17g') for v in data.ravel(order='F'))+'\n'
        input_hash.update(payload.encode())
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        output_hash.update(run.stdout.encode());assert run.returncode==0,(c,run.stderr,run.stdout[-1000:])
        lines=iter(run.stdout.splitlines())
        for iteration in range(1,4):
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                if (iteration+c['operation'])%2==0:z=model.fit_transform(x)
                else:model.fit(x);z=model.transform(data)
            selected=model._fit_svd_solver;choices[selected]=choices.get(selected,0)+1
            expected=[('components',model.components_),('singular',model.singular_values_),
                      ('variance',model.explained_variance_),('ratio',model.explained_variance_ratio_),
                      ('mean',model.mean_),('noise',[model.noise_variance_]),('fit_response',z),
                      ('transform',model.transform(data)),('covariance',model.get_covariance()),
                      ('metadata',[c['n'],c['p'],model.n_components_,SOLVERS.index(selected)])]
            for i in range(3):
                expected.append(('tail',[rng.normal(),rng.uniform(),int(rng.randint(0,2**32,dtype=np.uint32))]))
            for name,want in expected:
                got=block(lines);want=np.asarray(want)
                assert got.shape==want.shape,(c,name,got.shape,want.shape)
                delta=float(np.max(abs(got-want),initial=0));errors[name]=max(errors.get(name,0),delta)
                if name=='metadata':good=np.array_equal(got,want)
                elif name=='tail':good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
                else:good=np.allclose(got,want,rtol=3e-7,atol=3e-8)
                if not good:failures.append(dict(case=c,iteration=iteration,field=name,max_error=delta))
                groups+=1
            fits+=1
        assert next(lines,None) is None
        if index%100==0:print(index+1,'configurations checked',flush=True)
    source_paths=[pca_source.__file__,randomized_source.__file__,initial_source.__file__,svds_source.__file__]
    report=dict(status='passed' if not failures else 'failed',configurations=index+1,fits=fits,groups=groups,
                failures=failures,max_absolute_errors=errors,selected_solvers=choices,
                input_sha256=input_hash.hexdigest(),native_output_sha256=output_hash.hexdigest(),
                executable_sha256=sha(args.executable),versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                sources={str(p):sha(p) for p in source_paths})
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['failures','sources']},indent=2))
    assert not failures,failures[:5]

if __name__=='__main__':main()
