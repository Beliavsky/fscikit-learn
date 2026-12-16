"""TruncatedSVD shared RNG state across methods, algorithms and raw sparse inputs."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.utils._param_validation import InvalidParameterError
import sklearn.decomposition._truncated_svd as source
import sklearn.utils.extmath as randomized_source
import sklearn.utils._arpack as initial_source
from compare_truncated_sparse import raw_duplicates
from compare_gp_kernels import block
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
NORMS=['auto','none','LU','QR']

def cases():
    layouts=[(0,0),(1,0),(1,1),(2,0),(2,1)]
    for (n,p),(storage,raw),(algorithm,tol),seed,cache,borrowed in itertools.product(
            [(19,7),(7,19)],layouts,[('randomized',0.),('arpack',0.),('arpack',.001)],
            [0,42,4294967295],[0,1],[0,1]):
        yield dict(n=n,p=p,k=3,storage=storage,raw=raw,algorithm=algorithm,tol=tol,
                   seed=seed,cache=cache,borrowed=borrowed,power=0,extra=2,norm='auto',operation=(cache+borrowed)%2)
    for (n,p),storage,(power,norm) in itertools.product([(19,7),(7,19)],range(3),[(1,'none'),(2,'auto'),(3,'LU'),(3,'QR')]):
        yield dict(n=n,p=p,k=3,storage=storage,raw=int(storage>0),algorithm='randomized',tol=0.,seed=4294967295,
                   cache=1,borrowed=1,power=power,extra=3,norm=norm,operation=storage%2)
    for (n,p,k),storage in itertools.product([(1,7,3),(7,19,10)],range(3)):
        yield dict(n=n,p=p,k=k,storage=storage,raw=int(storage>0),algorithm='randomized',tol=0.,seed=42,
                   cache=1,borrowed=1,power=5,extra=10,norm='auto',operation=storage%2)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    groups=fits=0;failures=[];errors={};constraint_bypasses=[];ih=hashlib.sha256();oh=hashlib.sha256()
    for number,c in enumerate(cases()):
        generator=np.random.RandomState(173+c['n']+c['p'])
        data=generator.normal(size=(c['n'],c['p']))*np.linspace(.5,2,c['p']);data[abs(data)<.45]=0
        q=generator.normal(size=(4,c['p']))
        x=[lambda a:a,csr_matrix,csc_matrix][c['storage']](data)
        if c['raw']:
            x=raw_duplicates(x) if c['storage']==1 else raw_duplicates(x.T.tocsr()).T
            if c['storage']==2:
                # CSC adapters preserve inactive finite padding while fitting active entries.
                x.data=np.r_[x.data,[.125,.25]];x.indices=np.concatenate([x.indices,np.zeros(2,dtype=x.indices.dtype)])
        rng=np.random.RandomState(c['seed'])
        if c['cache']:rng.normal()
        model=TruncatedSVD(n_components=c['k'],algorithm=c['algorithm'],tol=c['tol'],n_iter=c['power'],
                           n_oversamples=c['extra'],power_iteration_normalizer=c['norm'],random_state=rng if c['borrowed'] else 7)
        header=[c['n'],c['p'],c['k'],len(q),c['storage'],['randomized','arpack'].index(c['algorithm']),
                c['power'],c['extra'],NORMS.index(c['norm']),c['borrowed'],c['cache'],c['seed'],c['operation'],c['tol']]
        payload=' '.join(map(str,header))+'\n'
        if c['storage']==0:payload+=' '.join(format(v,'.17g') for v in data.ravel(order='F'))+'\n'
        else:payload+=str(len(x.data))+'\n'+'\n'.join(' '.join(map(str,a)) for a in [x.indptr+1,x.indices+1,x.data])+'\n'
        payload+=' '.join(format(v,'.17g') for v in q.ravel(order='F'))+'\n';ih.update(payload.encode())
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        assert run.returncode==0,(c,run.stderr,run.stdout[-1000:])
        oh.update(run.stdout.encode());lines=iter(run.stdout.splitlines())
        for iteration in range(1,4):
            def fit_response():
                if (iteration+c['operation'])%2==0:return model.fit_transform(x)
                model.fit(x);return model.transform(x)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                try:z=fit_response()
                except InvalidParameterError as exc:
                    assert c['norm']=='QR' and "'OR'" in str(exc) and 'power_iteration_normalizer' in str(exc),str(exc)
                    constraint_bypasses.append(dict(case=number,iteration=iteration,requested='QR',source_typo='OR'))
                    with sklearn.config_context(skip_parameter_validation=True):z=fit_response()
            response=model.transform(q)
            expected=[('components',model.components_),('singular',model.singular_values_),
                      ('variance',model.explained_variance_),('ratio',model.explained_variance_ratio_),
                      ('fit_response',z),('dense_query',response),('csr_query',response),('csc_query',response),
                      ('inverse',model.inverse_transform(response)),('metadata',[c['k'],len(model.components_),c['p'],1])]
            for i in range(3):expected.append(('tail',[rng.normal(),rng.uniform(),int(rng.randint(0,2**32,dtype=np.uint32))]))
            for name,want in expected:
                got=block(lines);want=np.asarray(want);assert got.shape==want.shape,(c,name,got.shape,want.shape)
                finite=np.isfinite(want)&np.isfinite(got)
                delta=float(np.max(abs(got[finite]-want[finite]),initial=0));errors[name]=max(errors.get(name,0),delta)
                if name=='metadata':good=np.array_equal(got,want)
                elif name=='tail':good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
                else:good=np.allclose(got,want,rtol=3e-7,atol=3e-8,equal_nan=True)
                if not good:failures.append(dict(case=c,iteration=iteration,field=name,max_error=delta))
                groups+=1
            fits+=1
        assert next(lines,None) is None
        if number%80==0:print(number+1,'TruncatedSVD configurations checked',flush=True)
    report=dict(status='passed' if not failures else 'failed',configurations=number+1,fits=fits,groups=groups,
                failures=failures,max_absolute_errors=errors,source_constraint_bypasses=constraint_bypasses,input_sha256=ih.hexdigest(),native_output_sha256=oh.hexdigest(),
                executable_sha256=sha(args.executable),versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                sources={str(p):sha(p) for p in [source.__file__,randomized_source.__file__,initial_source.__file__]})
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],report['configurations'],'configurations;',fits,'fits;',len(failures),'differences',flush=True)
    assert not failures,failures[:5]

if __name__=='__main__':main()
