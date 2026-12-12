"""Isomap eigensolver routing, controls, RNG and projections vs sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
from unittest.mock import patch
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.manifold import Isomap
from sklearn.decomposition import KernelPCA
from sklearn.decomposition import _kernel_pca as kpca_module
from sklearn.metrics import pairwise_distances

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['embedding','projected','values','vectors','distances','error','rng_next','energies']
SOLVERS=['auto','dense','arpack','randomized'];PATHS=['auto','FW','D']

def fixtures():
    cases=[]
    def add(**kw):
        c=dict(seed=0,data=0,n=28,p=3,family=0,storage=0,qstorage=0,components=2,neighbors=5,solver=-1,iterations=0,path=0,callmode=0,tol=0.,radius=-1.)
        c.update(kw);cases.append(c)
    for seed in [0,42]:
        for data,n,p in [(0,28,3),(1,24,1),(2,32,7)]:
            for storage in [0,1,2]:
                for qs in ([0] if storage==0 else [0,1]):
                    for solver in [-1,1,2]:
                        for path in [0,1,2]:add(seed=seed,data=data,n=n,p=p,storage=storage,qstorage=qs,solver=solver,path=path,callmode=(seed+storage)%2)
        for storage in [0,1,2]:
            for solver in [-1,2]:add(seed=seed,storage=storage,solver=solver,neighbors=0,radius=-2.)
        for family in [0,1]:
            for n,k in [(200,2),(201,2),(201,9),(201,10)]:
                for solver in [-1,0]:add(seed=seed,data=2,n=n,p=13,family=family,storage=1,neighbors=n-1,components=k,solver=solver)
            add(seed=seed,data=2,n=199,p=13,family=family,storage=1,neighbors=198)
            for solver in [1,2]:add(seed=seed,data=2,n=201,p=13,family=family,storage=1,neighbors=200,solver=solver)
            for solver in [-1,2]:add(seed=seed,data=2,n=12,p=7,family=family,storage=1,neighbors=11,components=12,solver=solver)
            for solver in [-1,1,2]:
                add(seed=seed,data=4,n=201,p=32,family=family,storage=1,neighbors=200,iterations=1,solver=solver)
                add(seed=seed,data=3,n=28,p=2,family=family,storage=1,neighbors=27,solver=solver,path=1)
    for kw in [dict(solver=3),dict(tol=-1.),dict(iterations=-1),dict(components=0)]:add(**kw)
    return cases

def arrays(c):
    rng=np.random.RandomState(c['seed']+31337);n=c['n'];p=c['p'];m=5
    if c['data']==0:
        t=np.linspace(-2,2.4,n)+.01*rng.normal(size=n);tq=np.linspace(-1.7,2.1,m)
        x=np.column_stack([t,np.sin(1.7*t),np.cos(.6*t)]);q=np.column_stack([tq,np.sin(1.7*tq),np.cos(.6*tq)])
    elif c['data']==1:
        x=(np.linspace(-3,3,n)+.03*np.sin(np.arange(n)))[:,None];q=np.linspace(-2.7,2.6,m)[:,None]
    elif c['data']==3:
        t=2*np.pi*np.arange(n)/n;tq=2*np.pi*(np.arange(m)+.2)/m
        x=np.column_stack([np.cos(t),np.sin(t)]);q=np.column_stack([np.cos(tq),np.sin(tq)])
    elif c['data']==4:
        i=np.arange(n)[:,None]+.5;j=np.arange(1,p+1)[None,:]
        x=np.sqrt(2/n)*np.sqrt(1+.001*j)*np.cos(np.pi*i*j/n);q=x[:m]+.001*rng.normal(size=(m,p))
    else:x=rng.normal(size=(n,p));q=rng.normal(size=(m,p))
    q[0]=x[0]
    radius=c['radius']
    if radius==-2.:radius=float(minimum_spanning_tree(pairwise_distances(x)).data.max()*1.2)
    if c['storage']:
        if c['family']==0:q=pairwise_distances(q,x);x=pairwise_distances(x)
        else:q=q@x.T;x=x@x.T
    return x,q,radius

def full_csr(x):
    n,p=x.shape;return csr_matrix((x.ravel(),np.tile(np.arange(p),n),np.arange(n+1)*p),shape=x.shape)

def encode(c):
    x,q,radius=arrays(c);head=[len(x),x.shape[1],len(q),q.shape[1],c['family'],c['storage'],c['qstorage'],c['components'],c['neighbors'],c['solver'],c['iterations'],c['seed'],c['path'],c['callmode'],c['tol'],radius]
    return ' '.join(map(str,head))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,q])+'\n'

def source(c):
    x,q,radius=arrays(c);kwargs=dict(n_components=(None if c['components']==0 and c['family'] else c['components']),tol=c['tol'],max_iter=None if c['iterations']==0 else c['iterations'])
    if c['solver']>=0:kwargs['eigen_solver']=SOLVERS[c['solver']]
    if c['family']==0:
        kwargs.update(n_neighbors=None if c['neighbors']==0 else c['neighbors'],radius=None if radius<0 else radius,path_method=PATHS[c['path']],metric='precomputed' if c['storage'] else 'minkowski')
        model=Isomap(**kwargs)
    else:model=KernelPCA(kernel='precomputed' if c['storage'] else 'linear',**kwargs)
    train=full_csr(x) if c['storage']==2 else x;query=full_csr(q) if c['qstorage'] else q
    np.random.seed(c['seed']);calls=[];original_arpack=kpca_module.eigsh;original_dense=kpca_module.eigh
    def arpack(*args,**kwargs):
        calls.append(dict(solver='arpack',n=len(args[0]),components=int(args[1]),tol=float(kwargs['tol']),max_iter=kwargs['maxiter'],initial=kwargs['v0'].tolist()))
        return original_arpack(*args,**kwargs)
    def dense(*args,**kwargs):
        calls.append(dict(solver='dense',n=len(args[0]),subset=list(kwargs['subset_by_index'])))
        return original_dense(*args,**kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with patch.object(kpca_module,'eigsh',arpack),patch.object(kpca_module,'eigh',dense):
                if c['callmode']==0:embedding=model.fit_transform(train)
                else:model.fit(train);embedding=model.embedding_ if c['family']==0 else model.transform(train)
            projected=model.transform(query)
            k=model.kernel_pca_ if c['family']==0 else model
            distances=model.dist_matrix_ if c['family']==0 else np.empty((0,0));error=model.reconstruction_error() if c['family']==0 else 0.
            raw=-.5*distances**2 if c['family']==0 else (x if c['storage'] else x@x.T)
            centered=k._centerer.transform(raw.copy())
            energies=np.array([np.sum(centered**2),np.sum(k.eigenvalues_**2)]) if c['family']==0 else np.zeros(2)
            values=dict(embedding=embedding,projected=projected,values=k.eigenvalues_,vectors=k.eigenvectors_,distances=distances,error=np.array(error),rng_next=np.random.random(3),energies=energies)
            result=dict(accepted=True,configured=SOLVERS.index(k.eigen_solver),solver_calls=calls,centered=centered.tolist(),values={f:np.asarray(v).tolist() for f,v in values.items()},shapes={f:list(np.shape(v)) for f,v in values.items()})
        except Exception as e:result=dict(accepted=False,error_type=type(e).__name__,message=str(e),solver_calls=calls)
    result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    return result

def native_operator(c,actual):
    if c['family']==0:raw=-.5*actual['distances']**2
    else:
        x,_,_=arrays(c);raw=x if c['storage'] else x@x.T
    return raw-raw.mean(axis=0)[None,:]-raw.mean(axis=1)[:,None]+raw.mean(axis=0).mean()

def zero_error_certificate(c,actual,target,source_data):
    """Qualify only cancellation at zero spectral reconstruction residual."""
    try:
        assert c['family']==0
        gn=native_operator(c,actual);gs=np.array(source_data['centered']);n=len(gn);eps=np.finfo(float).eps
        assert np.allclose(gn,gs,atol=2.e-8,rtol=2.e-8)
        ne=np.asarray(actual['energies']);se=np.asarray(target['energies'])
        recomputed=np.array([np.sum(gn**2),np.sum(actual['values']**2)])
        gamma=128*eps*n*n
        assert np.all(np.abs(ne-recomputed)<=gamma*np.maximum(1,np.abs(recomputed)))
        assert np.array_equal(se,np.array([np.sum(gs**2),np.sum(target['values']**2)]))
        bound=gamma*max(1,float(np.sum(ne)),float(np.sum(se)))
        nr=float(ne[0]-ne[1]);sr=float(se[0]-se[1])
        assert abs(nr)<=bound and abs(sr)<=bound
        for error,residual in [(float(actual['error']),nr),(float(target['error']),sr)]:
            if np.isnan(error):assert residual<=bound
            else:
                assert error>=0 and np.isfinite(error)
                assert abs((n*error)**2-max(0,residual))<=bound
        return dict(native_residual=nr,source_residual=sr,cancellation_bound=bound,max_error_scale=np.sqrt(bound)/n,native_nan=bool(np.isnan(actual['error'])),source_nan=bool(np.isnan(target['error'])),energy_identity='verified')
    except AssertionError:return None

def basis_certificate(c,actual,target,source_data):
    """Allow only repeated eigenspaces or rounding-sensitive sign pivots."""
    try:
        gn=native_operator(c,actual);gs=np.array(source_data['centered']);n=len(gn);eps=np.finfo(float).eps
        assert np.allclose(gn,gs,atol=2.e-8,rtol=2.e-8)
        nv,sv=actual['vectors'],target['vectors'];na,sa=actual['values'],target['values']
        assert np.allclose(nv.T@nv,np.eye(nv.shape[1]),atol=3.e-8,rtol=3.e-8)
        assert np.allclose(sv.T@sv,np.eye(sv.shape[1]),atol=3.e-8,rtol=3.e-8)
        scale=max(1,float(np.linalg.norm(gn)),float(np.linalg.norm(gs)))
        nr=gn@nv-nv*na;sr=gs@sv-sv*sa
        assert np.max(np.abs(nr),initial=0)<=3.e-8*scale
        assert np.max(np.abs(sr),initial=0)<=3.e-8*scale
        assert np.allclose(actual['embedding'],nv*np.sqrt(na),atol=0,rtol=64*eps)
        assert np.allclose(target['embedding'],sv*np.sqrt(sa),atol=0,rtol=64*eps)
        indices=np.flatnonzero(sa>0);assert len(indices)>0
        assert np.allclose(na,sa,atol=3.e-7,rtol=3.e-7)
        cluster_limit=128*eps*n*scale;groups=[]
        for i in indices:
            if not groups or abs(sa[i]-sa[groups[-1][-1]])>cluster_limit:groups.append([i])
            else:groups[-1].append(i)
        rotation=np.zeros((len(indices),len(indices)));locations={i:j for j,i in enumerate(indices)};ties=[];rotated=[]
        for group in groups:
            block=nv[:,group].T@sv[:,group]
            assert np.allclose(block.T@block,np.eye(len(group)),atol=3.e-7,rtol=3.e-7)
            for i in group:
                assert nv[np.argmax(abs(nv[:,i])),i]>=0 and sv[np.argmax(abs(sv[:,i])),i]>=0
            if len(group)>1:rotated.append(group)
            elif block[0,0]<0:
                i=group[0];outside=np.array([v for j,v in enumerate(sa) if j!=i]+[0.])
                gap=float(np.min(np.abs(sa[i]-outside)));assert gap>cluster_limit
                uncertainty=(np.linalg.norm(nr[:,i])+np.linalg.norm(sr[:,i])+np.linalg.norm(gn-gs))/gap+64*eps*n
                for vector in [nv[:,i],sv[:,i]]:
                    peaks=np.sort(np.abs(vector));assert peaks[-1]-peaks[-2]<=8*uncertainty
                ties.append(i)
            at=[locations[i] for i in group];rotation[np.ix_(at,at)]=block
        assert rotated or ties
        for field in ['embedding','projected','vectors']:
            assert np.allclose(actual[field][:,indices]@rotation,target[field][:,indices],atol=3.e-7,rtol=3.e-7)
        zero=sa==0
        for field in ['embedding','projected']:assert np.max(np.abs(actual[field][:,zero]),initial=0)<=3.e-7
        assert np.allclose(actual['embedding']@actual['embedding'].T,target['embedding']@target['embedding'].T,atol=3.e-7,rtol=3.e-7)
        return dict(repeated_clusters=[[int(i) for i in group] for group in rotated],sign_pivot_ties=[int(i) for i in ties],cluster_limit=float(cluster_limit),max_native_residual=float(np.max(abs(nr),initial=0)),max_source_residual=float(np.max(abs(sr),initial=0)),orthogonality='verified',shared_training_query_rotation='verified')
    except AssertionError:return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(sklearn.__file__).parent/p for p in ['manifold/_isomap.py','decomposition/_kernel_pca.py','preprocessing/_data.py','utils/_arpack.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_isomap_solvers_driver.f90'),source_hashes={str(p):sha(p) for p in sources},cases=[],failures=[],matching_rejections=[],zero_error_certificates=[],basis_certificates=[])
    cache={}
    if args.reference_cache:
        previous=json.loads(args.reference_cache.read_text());assert previous['status'] in ['passed','passed_with_spectral_roundoff','source_generated']
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert previous[key]==report[key],key
        cache={c['case']:c for c in previous['cases']}
    if args.executable:report['executable_sha256']=sha(args.executable)
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures(),1):
        case=str(number);path=out/(case+'.txt');path.write_text(encode(c));h=sha(path)
        if cache:
            old=cache[case];assert old['input_sha256']==h,'cache input mismatch';expected=old['source']
        else:expected=source(c)
        (out/(case+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n');item=dict(case=case,fixture=c,input_sha256=h,source=expected)
        if not args.source_only:
            output=out/(case+'_actual.txt');native=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
            log=native.stdout+native.stderr;(out/(case+'_native.log')).write_text(log);item['native_returncode']=native.returncode
            if not expected['accepted']:
                if native.returncode and 'fscikit-learn:' in log and 'Fortran runtime error' not in log and 'SIGFPE' not in log:report['matching_rejections'].append(case)
                else:report['failures'].append(dict(case=case,field='rejection',log=log))
            elif native.returncode:report['failures'].append(dict(case=case,field='execution',log=log))
            else:
                lines=output.read_text().splitlines();assert len(lines)==9
                assert int(lines[0].split()[-1])==expected['configured']
                actuals={};targets={};bad=[]
                for i,field in enumerate(FIELDS,1):
                    actual=np.fromstring(lines[i],sep=' ').reshape(expected['shapes'][field],order='F');target=np.asarray(expected['values'][field]).reshape(expected['shapes'][field])
                    actuals[field]=actual;targets[field]=target
                    if field=='vectors':
                        # Zero-eigenvalue eigenvectors are not identifiable.
                        mask=np.asarray(expected['values']['values'])>0;actual=actual[:,mask];target=target[:,mask]
                    tolerance=0 if field=='rng_next' else (2.e-8 if field=='distances' else 3.e-7)
                    if not np.allclose(actual,target,atol=tolerance,rtol=tolerance,equal_nan=True):bad.append(field)
                if 'error' in bad:
                    cert=zero_error_certificate(c,actuals,targets,expected)
                    if cert:
                        altered=dict(actuals);altered['error']=np.array(1.)
                        assert zero_error_certificate(c,altered,targets,expected) is None
                        cert.update(case=case,negative_control='large incorrect error rejected');report['zero_error_certificates'].append(cert);bad.remove('error')
                basis_fields=set(bad)&{'embedding','projected','vectors'}
                if basis_fields and set(bad)<=set(['embedding','projected','vectors','error']):
                    cert=basis_certificate(c,actuals,targets,expected)
                    if cert:
                        altered=dict(actuals);altered['projected']=actuals['projected']+1
                        assert basis_certificate(c,altered,targets,expected) is None
                        cert.update(case=case,fields=sorted(basis_fields),negative_control='inconsistent query coordinates rejected');report['basis_certificates'].append(cert);bad=[f for f in bad if f not in basis_fields]
                for field in bad:report['failures'].append(dict(case=case,field=field,max_error=float(np.max(np.abs(actuals[field]-targets[field]),initial=0))))
                item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if number%25==0:save();print(number,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('source_generated' if args.source_only else ('passed_with_spectral_roundoff' if report['zero_error_certificates'] or report['basis_certificates'] else 'passed'));save();print(len(report['cases']),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'unexplained differences;',len(report['basis_certificates']),'basis and',len(report['zero_error_certificates']),'zero-error certificates',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
