"""Compare functional LLE dense and fitted-NearestNeighbors inputs with sklearn."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.manifold import locally_linear_embedding
from sklearn.neighbors import NearestNeighbors
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    base=dict(n=24,p=4,k=11,d=2,max_iter=100,seed=42,borrowed=1,mode=0,method='standard',solver='dense',algorithm='auto',metric='euclidean',reg=.001,tol=1e-6,hessian_tol=1e-4,modified_tol=1e-12,power=2.,duplicate=False)
    methods=['standard','hessian','modified','ltsa'];solvers=['auto','dense','arpack']
    for method in methods:
        for solver in solvers:
            for seed in [0,42]:
                for borrowed in [0,1]:yield dict(base,method=method,solver=solver,seed=seed,borrowed=borrowed)
    choices=[('auto','euclidean',2.),('brute','manhattan',2.),('brute','cosine',2.),('kd_tree','manhattan',2.),('ball_tree','manhattan',2.),('ball_tree','minkowski',3.),('kd_tree','euclidean',2.),('auto','manhattan',2.)]
    for algorithm,metric,power in choices:
        for method in methods:
            for solver in ['dense','arpack']:yield dict(base,mode=1,algorithm=algorithm,metric=metric,power=power,method=method,solver=solver)
    for metric in ['euclidean','manhattan']:
        for method in ['hessian','ltsa']:
            for solver in solvers:
                for seed in [0,42]:yield dict(base,mode=2,metric=metric,method=method,solver=solver,seed=seed)
    for method in methods:
        for solver in ['dense','arpack']:
            yield dict(base,p=24,mode=1,algorithm='brute',metric='precomputed',method=method,solver=solver)
            yield dict(base,method=method,solver=solver,duplicate=True)
    for method in ['standard','modified']:yield dict(base,mode=2,method=method)
    yield dict(base,mode=3)
    for name,value in [('k',0),('k',24),('d',0),('d',5),('method','standard_extra'),('solver','dense_extra'),('tol',-1.),('max_iter',0),('seed',-1)]:yield dict(base,borrowed=0,**{name:value})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--results-dir',required=True,type=Path)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
    assert sklearn.__version__=='1.6.1'
    files={inspect.getsourcefile(o) for o in [locally_linear_embedding,NearestNeighbors,NearestNeighbors._fit,NearestNeighbors.kneighbors]}
    report=dict(status='running',source_version=sklearn.__version__,source_hashes={p:sha(p) for p in files},cases=[],failures=[],comparison='embedding Gram matrix, signed reconstruction energy and exact borrowed RNG tail')
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for number,cfg in enumerate(fixtures(),1):
        label=f'case_{number:03}';n,p,d=cfg['n'],cfg['p'],cfg['d']
        x=np.array([[np.sin(.731*i*j)+np.cos(.213*i*i+.191*j)+.02*i*j for j in range(1,5)] for i in range(1,n+1)])
        if p==24:x=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
        if cfg['duplicate']:x[1]=x[0]
        text=' '.join(str(cfg[k]) for k in ['n','p','k','d','max_iter','seed','borrowed','mode'])+'\n'
        text+=' '.join(cfg[k] for k in ['method','solver','algorithm','metric'])+'\n'
        text+=' '.join(format(cfg[k],'.17g') for k in ['reg','tol','hessian_tol','modified_tol','power'])+'\n'
        text+=''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in x)
        path=out/(label+'_input.txt');path.write_text(text);current=dict(case=number,configuration=cfg,input_sha256=sha(path));report['cases'].append(current)
        rng=np.random.RandomState(max(cfg['seed'],0))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');data=x
                if cfg['mode']:
                    data=NearestNeighbors(n_neighbors=3,algorithm=cfg['algorithm'],metric=cfg['metric'],p=cfg['power'])
                    if cfg['mode']!=3:data.fit(sp.csr_matrix(x) if cfg['mode']==2 else x)
                expected,energy=locally_linear_embedding(data,n_neighbors=cfg['k'],n_components=d,reg=cfg['reg'],eigen_solver=cfg['solver'],tol=cfg['tol'],max_iter=cfg['max_iter'],method=cfg['method'],hessian_tol=cfg['hessian_tol'],modified_tol=cfg['modified_tol'],random_state=rng if cfg['borrowed'] else cfg['seed'])
            current.update(source_status='accepted',source_energy=float(energy),source_rng_tail=rng.uniform(size=8).tolist())
            np.save(out/(label+'_source_embedding.npy'),expected)
        except Exception as error:current.update(source_status='rejected',source_exception=type(error).__name__,source_error=str(error))
        current['source_warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        proc=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True)
        output=proc.stdout+proc.stderr;(out/(label+'_actual.txt')).write_text(output);current['native_returncode']=proc.returncode
        if current['source_status']=='rejected':
            if not proc.returncode or 'fscikit-learn:' not in output or 'SIGFPE' in output or 'Fortran runtime error' in output:report['failures'].append(dict(case=number,reason='rejection mismatch'))
        elif proc.returncode:report['failures'].append(dict(case=number,reason='native rejected accepted Source input'))
        else:
            actual=np.fromstring(output,sep=' ')
            if actual.size!=n*d+9:report['failures'].append(dict(case=number,reason='output shape'));save();continue
            z=actual[:n*d].reshape(n,d,order='F');geometry=z@z.T;target=expected@expected.T
            current.update(geometry_difference=float(np.max(abs(geometry-target))),energy_difference=float(abs(actual[-9]-energy)))
            if not np.allclose(geometry,target,rtol=3e-7,atol=3e-8):report['failures'].append(dict(case=number,field='geometry',difference=current['geometry_difference']))
            if not np.allclose(actual[-9],energy,rtol=3e-7,atol=3e-8):report['failures'].append(dict(case=number,field='energy',difference=current['energy_difference']))
            if not np.array_equal(actual[-8:],current['source_rng_tail']):report['failures'].append(dict(case=number,field='RNG tail'))
        save()
    report['status']='failed' if report['failures'] else 'passed';save()
    print(f"{report['status']}: {len(report['cases'])} functional LLE configurations, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
