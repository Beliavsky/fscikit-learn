"""SpectralClustering actual solvers, label assignment and mutable Source RNG."""
from pathlib import Path
import argparse,hashlib,importlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import qr,svd
from sklearn.cluster import SpectralClustering,spectral_clustering
from sklearn.metrics.pairwise import rbf_kernel,euclidean_distances
from unittest.mock import patch
from contextlib import ExitStack
source=importlib.import_module('sklearn.cluster._spectral')
embedding_source=importlib.import_module('sklearn.manifold._spectral_embedding')
arpack_source=importlib.import_module('scipy.sparse.linalg._eigen.arpack.arpack')


def fixtures():
    base=dict(n=48,k=3,components=0,solver=0,assignment=0,seed=7,n_init=3,tol=1e-10,storage=0,mode=0,affinity='rbf',kind='clouds')
    for solver,assignment,seed,storage,affinity in itertools.product(range(2),range(3),[0,7],range(2),['rbf','precomputed','nearest_neighbors','precomputed_nearest_neighbors']):
        yield {**base,**dict(solver=solver,assignment=assignment,seed=seed,storage=storage,affinity=affinity)}
    for solver,assignment,storage in itertools.product(range(2),range(3),range(2)):
        yield {**base,**dict(mode=1,affinity='precomputed',solver=solver,assignment=assignment,storage=storage)}
    for n,solver,assignment,storage in itertools.product([5,77],range(2),range(3),range(2)):
        yield {**base,**dict(n=n,k=2,components=2,affinity='precomputed',kind='singular',solver=solver,assignment=assignment,storage=storage)}
    for n,assignment in itertools.product([5,77],range(3)):
        yield {**base,**dict(n=n,k=2,components=2,affinity='precomputed',kind='fallback',assignment=assignment,storage=1)}
    for solver,assignment,components in itertools.product(range(2),range(3),[1,4]):
        yield {**base,**dict(solver=solver,assignment=assignment,components=components,k=1 if components==1 else 3,tol=-1.)}
    for solver,assignment in itertools.product(range(2),range(3)):
        yield {**base,**dict(n=5,k=2,components=5,affinity='precomputed',solver=solver,assignment=assignment)}
    for change in [dict(tol=-2.),dict(tol=float('nan')),dict(tol=float('inf')),dict(seed=-1),dict(k=0),
                   dict(components=-1),dict(solver=-1),dict(n_init=0),dict(kind='nan'),dict(kind='inf'),
                   dict(affinity='bad'),dict(assignment=-1),dict(gamma=-1.)]:
        yield {**base,**change}


def run(executable,report,start=0,limit=None):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]}
    records=[];assignments=['kmeans','discretize','cluster_qr']
    with tempfile.TemporaryDirectory(prefix='fsklearn-spectral-cluster-inputs-') as temporary:
        file=Path(temporary)/'input.txt'
        for number,c in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            n=c['n'];rng=np.random.RandomState(714+c['seed']);groups=np.arange(n)%3
            x=rng.normal(size=(n,3))*.17+np.column_stack([groups*1.5,groups*.9,groups*.3])
            a=rbf_kernel(x,gamma=.4)
            if c['kind'] in ['singular','fallback']:
                if c['kind']=='fallback':
                    rng=np.random.RandomState(671+c['seed']);rng.uniform(size=(n,n))
                a=rng.uniform(.3,1.3,size=(n,n));a=.5*(a+a.T);a[1,:]=a[:,1]=1;a[2,:]=a[:,2]=1
                a[1,2]=a[2,1]=-2*(n-2)/3;np.fill_diagonal(a,0)
            data=a if c['affinity']=='precomputed' else euclidean_distances(x) if c['affinity']=='precomputed_nearest_neighbors' else x
            if c['kind']=='nan':data[0,0]=np.nan
            if c['kind']=='inf':data[0,0]=np.inf
            operand=csr_matrix(data) if c['storage'] else data;captured={};error=None;caught=[];trace=[]
            original=source._spectral_embedding
            def capture(*args,**kwargs):
                z=original(*args,**kwargs);captured['embedding']=z.copy();captured['rng_state']=kwargs['random_state'].get_state();return z
            def traced(name,original):
                def invoke(*args,**kwargs):
                    entry=dict(solver=name);trace.append(entry)
                    try:
                        result=original(*args,**kwargs);entry['returned']=True
                        if name=='lobpcg':
                            values,vectors=result[:2]
                            entry['residuals']=np.linalg.norm(args[0]@vectors-vectors*values,axis=0).tolist()
                        return result
                    except Exception as exc:
                        entry['error']=type(exc).__name__+': '+str(exc);raise
                return invoke
            try:
                with ExitStack() as stack,warnings.catch_warnings(record=True) as caught:
                    stack.enter_context(patch.object(source,'_spectral_embedding',capture))
                    for module,name,label in [(embedding_source,'eigsh','arpack'),(embedding_source,'lobpcg','lobpcg'),
                                               (embedding_source,'eigh','dense'),(arpack_source,'eigh','dense')]:
                        stack.enter_context(patch.object(module,name,traced(label,getattr(module,name))))
                    warnings.simplefilter('always')
                    options=dict(n_clusters=c['k'],n_components=None if c['components']==0 else c['components'],
                        eigen_solver='bad' if c['solver']<0 else 'arpack' if c['solver']==0 else 'lobpcg',random_state=c['seed'],n_init=c['n_init'],
                        eigen_tol='auto' if c['tol']==-1 else c['tol'],assign_labels='bad' if c['assignment']<0 else assignments[c['assignment']])
                    if c['mode']:
                        expected=spectral_clustering(operand,**options);expected_affinity=data
                    else:
                        model=SpectralClustering(affinity=c['affinity'],gamma=c.get('gamma',.4),n_neighbors=n//2+1,**options).fit(operand)
                        expected=model.labels_;expected_affinity=model.affinity_matrix_
                        if hasattr(expected_affinity,'toarray'):expected_affinity=expected_affinity.toarray()
            except Exception as exc:error=type(exc).__name__+': '+str(exc)
            header=[n,data.shape[1],c['k'],c['components'],c['solver'],c['assignment'],c['seed'],c['n_init'],c['tol'],c['storage'],c['mode'],c.get('gamma',.4),n//2+1]
            file.write_text(' '.join(map(str,header))+'\n'+c['affinity']+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in data)+'\n')
            p=subprocess.run([str(executable),str(file)],stdin=subprocess.DEVNULL,capture_output=True,text=True);differences=[];metrics={};replay=None;source_labels=None;source_embedding=None
            if error is not None:
                if p.returncode==0 or 'fscikit-learn:' not in p.stdout+p.stderr:differences.append('controlled rejection')
            elif p.returncode:differences.append('native execution')
            else:
                lines=p.stdout.splitlines();meta=lines[0].split();labels=np.fromstring(lines[1],sep=' ',dtype=int)
                z=np.fromstring(lines[2],sep=' ').reshape(n,int(meta[3]),order='F');affinity=np.fromstring(lines[3],sep=' ').reshape(n,n,order='F')
                source_labels=expected.tolist();source_embedding=captured['embedding'].tolist()
                source_used='dense' if any(t['solver']=='dense' and t.get('returned') for t in trace) else next(t['solver'] for t in reversed(trace) if t.get('returned'))
                if meta[0]!=source_used:differences.append('actual solver')
                metrics['native_info']=int(meta[1]);metrics['source_solver']=source_used
                # Independent selected-eigenpair checks on the normalized Laplacian.
                graph=affinity.copy();np.fill_diagonal(graph,0);degree=graph.sum(axis=0)
                if np.all(degree>0):
                    dd=np.sqrt(degree);lap=np.eye(n)-graph/dd[:,None]/dd[None,:]
                    native_vectors=z*dd[:,None];source_vectors=captured['embedding']*dd[:,None]
                    def certificate(v):
                        norms=np.linalg.norm(v,axis=0);q=v/norms
                        values=np.sum(q*(lap@q),axis=0)
                        return dict(ritz_values=values.tolist(),residuals=np.linalg.norm(lap@q-q*values,axis=0).tolist(),
                                    orthogonality=float(np.max(abs(q.T@q-np.eye(q.shape[1])))))
                    metrics['native_eigenpairs']=certificate(native_vectors);metrics['source_eigenpairs']=certificate(source_vectors)
                    signs=np.where(np.sum(z*captured['embedding'],axis=0)<0,-1,1)
                    metrics['sign_aligned_embedding_error']=float(np.max(abs(z*signs-captured['embedding'])))
                    metrics['flipped_columns']=np.flatnonzero(signs<0).tolist()
                    metrics['flipped_column_maxabs_tie_gaps']=[float(np.sort(abs(z[:,j]))[-1]-np.sort(abs(z[:,j]))[-2]) for j in np.flatnonzero(signs<0)]
                if not np.array_equal(labels,expected):differences.append('labels')
                state=np.random.RandomState();state.set_state(captured['rng_state'])
                if c['assignment']==0:_,replayed,_=source.k_means(z,c['k'],n_init=c['n_init'],random_state=state)
                elif c['assignment']==1:replayed=source.discretize(z,random_state=state)
                else:replayed=source.cluster_qr(z)
                replay=dict(exact=bool(np.array_equal(labels,replayed)),source_labels=replayed.tolist())
                probe_state=np.random.RandomState();probe_state.set_state(captured['rng_state'])
                wanted_probe=np.array([probe_state.normal(),probe_state.randint(0,2**32,dtype=np.uint32),probe_state.uniform()])
                probe=np.fromstring(lines[4],sep=' ')
                if not np.array_equal(probe,wanted_probe):differences.append('RNG checkpoint')
                replay['rng_probe_exact']=bool(np.array_equal(probe,wanted_probe))
                if c['assignment']==2:
                    _,_,pivots=qr(z.T,pivoting=True);u,_,vt=svd(z[pivots[:z.shape[1]],:].T)
                    scores=abs(z@(u@vt));deficit=scores.max(axis=1)-scores[np.arange(n),labels]
                    replay['max_argmax_deficit']=float(deficit.max())
                    replay['argmax_scale']=float(scores.max())
                for name,value,wanted in [('embedding',z,captured['embedding']),('affinity',affinity,expected_affinity)]:
                    if value.shape!=wanted.shape or not np.allclose(value,wanted,rtol=3e-7,atol=3e-9):differences.append(name)
                    metrics[name]=float(np.max(abs(value-wanted))) if value.shape==wanted.shape else None
            records.append(dict(case=number,config=c,source_error=error,source_warnings=[str(w.message) for w in caught],
                differences=differences,metrics=metrics,source_solver_trace=trace,source_labels=source_labels,source_embedding=source_embedding,assignment_replay=replay,stdout=p.stdout,stderr=p.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[r['case'] for r in records if r['differences']];report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(dict(configurations=len(records),failures=failures,successful_source_fits=sum(r['source_error'] is None for r in records),paired_rejections=sum(r['source_error'] is not None and not r['differences'] for r in records),records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('SpectralClustering solvers:',len(records),'cases; differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int);a=p.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit))
