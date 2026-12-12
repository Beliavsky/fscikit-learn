"""Strict installed sklearn 1.6.1 LLE solver and RNG comparisons."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.manifold import _locally_linear as source
from scipy.sparse.linalg import eigsh,ArpackNoConvergence
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for n in [24,201]:
        solvers=['auto','dense','arpack'] if n==24 else ['auto','arpack']
        for method in ['standard','hessian','modified','ltsa']:
            for solver in solvers:
                for seed in [0,42]:
                    for borrowed in ([0,1] if n==24 else [1]):
                        yield dict(n=n,p=4,m=5,k=11,d=2,max_iter=100,seed=seed,borrowed=borrowed,method=method,solver=solver,reg=.001,tol=1e-6)
    for method in ['standard','hessian','modified','ltsa']:
        yield dict(n=24,p=4,m=5,k=11,d=2,max_iter=1,seed=0,borrowed=1,method=method,solver='arpack',reg=.001,tol=1e-6)
    yield dict(n=201,p=9,m=5,k=12,d=9,max_iter=100,seed=0,borrowed=1,method='standard',solver='auto',reg=.05,tol=1e-6)
    base=dict(n=24,p=4,m=5,k=11,d=2,max_iter=100,seed=0,borrowed=0,method='standard',solver='dense',reg=.001,tol=1e-6)
    for name,value in [('solver','bad'),('tol',-1.),('max_iter',0),('seed',-1)]:yield dict(base,**{name:value})
    yield dict(base,n=8,p=8,k=4,d=7,solver='arpack')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--diagnostic-executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
    assert sklearn.__version__=='1.6.1'
    source_paths={inspect.getsourcefile(obj) for obj in [LocallyLinearEmbedding,source.null_space,source._init_arpack_v0,eigsh]}
    report=dict(status='running',source_version=sklearn.__version__,source_hashes={p:sha(p) for p in source_paths},cases=[],failures=[],cutoff_certificates=[],comparison='Gram/cross-Gram geometry; energy and exact borrowed RNG tail')
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        eigsh(np.diag(1+.001*np.arange(1,81)),k=3,sigma=0,tol=0,maxiter=1,v0=np.sin(np.arange(1,81)))
    except ArpackNoConvergence:report['source_shift_invert_iteration_limit']='ArpackNoConvergence as expected'
    else:raise AssertionError('Source helper iteration limit fixture converged')
    for number,cfg in enumerate(fixtures(),1):
        label=f'case_{number:03}';n,p,m,d=cfg['n'],cfg['p'],cfg['m'],cfg['d']
        x=np.array([[np.sin(.731*i*j)+np.cos(.213*i*i+.191*j)+.02*i*j for j in range(1,p+1)] for i in range(1,n+1)])
        if n==8:x=np.eye(8)
        q=x[:m]+.017
        text=' '.join(str(cfg[k]) for k in ['n','p','m','k','d','max_iter','seed','borrowed'])+'\n'+cfg['method']+' '+cfg['solver']+'\n'
        text+=' '.join(format(v,'.17g') for v in [cfg['reg'],1e-4,1e-12,cfg['tol']])+'\n'
        text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.vstack([x,q]))
        path=out/(label+'_input.txt');path.write_text(text)
        current=dict(number=number,configuration=cfg,input_sha256=sha(path));report['cases'].append(current)
        rng=np.random.RandomState(max(cfg['seed'],0));observed={};v0=[]
        original=source.null_space;original_v0=source._init_arpack_v0
        def record(matrix,*a,**kw):
            observed['alignment']=matrix.toarray() if hasattr(matrix,'toarray') else np.array(matrix)
            return original(matrix,*a,**kw)
        def record_v0(*a,**kw):
            result=original_v0(*a,**kw);v0.append(result.copy());return result
        try:
            with warnings.catch_warnings(record=True) as caught,patch.object(source,'null_space',record),patch.object(source,'_init_arpack_v0',record_v0):
                warnings.simplefilter('always')
                model=LocallyLinearEmbedding(n_neighbors=cfg['k'],n_components=d,method=cfg['method'],eigen_solver=cfg['solver'],tol=cfg['tol'],max_iter=cfg['max_iter'],reg=cfg['reg'],random_state=rng if cfg['borrowed'] else cfg['seed'])
                expected=model.fit_transform(x);query=model.transform(q)
            current['source_status']='accepted';current['source_rng_tail']=rng.uniform(size=8).tolist()
            current['source_eigen_solver']='arpack' if v0 else 'dense'
            np.save(out/(label+'_source_embedding.npy'),expected);np.save(out/(label+'_source_query.npy'),query)
            np.save(out/(label+'_source_alignment.npy'),observed['alignment'])
            current['source_reconstruction_error']=float(model.reconstruction_error_)
        except Exception as error:
            current.update(source_status='rejected',source_exception=type(error).__name__,source_error=str(error))
        current['source_warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        proc=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True)
        output=proc.stdout+proc.stderr;(out/(label+'_actual.txt')).write_text(output)
        current['native_returncode']=proc.returncode
        if current['source_status']=='rejected':
            if not proc.returncode or 'fscikit-learn:' not in output or 'SIGFPE' in output or 'Fortran runtime error' in output:
                report['failures'].append(dict(case=number,reason='rejection mismatch'))
        elif proc.returncode:
            report['failures'].append(dict(case=number,reason='native rejected Source accepted input'))
        else:
            actual=np.fromstring(output,sep=' ');needed=1+n*d+m*d+9
            if actual.size!=needed:report['failures'].append(dict(case=number,reason='native output width',actual=int(actual.size),expected=needed));save();continue
            actual_solver='arpack' if actual[0] else 'dense';z=actual[1:1+n*d].reshape((n,d),order='F');projection=actual[1+n*d:1+(n+m)*d].reshape((m,d),order='F')
            fields=[('training_geometry',z@z.T,expected@expected.T),('query_cross_geometry',projection@z.T,query@expected.T),('query_geometry',projection@projection.T,query@query.T),('reconstruction_error',actual[-9:-8],np.array([model.reconstruction_error_]))]
            current['differences']={name:float(np.max(np.abs(a-b))) for name,a,b in fields}
            mismatches=[dict(case=number,field=name,max_difference=current['differences'][name]) for name,a,b in fields if not np.allclose(a,b,rtol=3e-7,atol=3e-8)]
            if mismatches and cfg['method']=='modified':
                try:
                    from certify_lle_cutoff import certify
                    diagnostic=out/(label+'_cutoff');diagnostic.mkdir(exist_ok=True)
                    certificate=certify(cfg,x,q,z,projection,float(actual[-9]),observed['alignment'],args.diagnostic_executable,diagnostic)
                    current['qualification']='modified_adaptive_nullity_roundoff'
                    report['cutoff_certificates'].append(dict(case=number,**certificate))
                    current['strict_differences']=mismatches;mismatches=[]
                except Exception as error:current['qualification_failure']=repr(error)
            report['failures'].extend(mismatches)
            if actual_solver!=current['source_eigen_solver']:report['failures'].append(dict(case=number,reason='automatic solver selection'))
            if not np.array_equal(actual[-8:],current['source_rng_tail']):report['failures'].append(dict(case=number,reason='borrowed RNG sequence'))
        save()
    report['status']='failed' if report['failures'] else ('passed_with_modified_cutoff_roundoff' if report['cutoff_certificates'] else 'passed');save()
    print(f"{report['status']}: {len(report['cases'])} LLE solver cases, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
