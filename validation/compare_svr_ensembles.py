"""SVR families in weighted voting and bagging, with bootstrap and seed metadata."""
from pathlib import Path
import argparse,concurrent.futures,itertools,json,os,subprocess,sys,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.svm import SVR,NuSVR,LinearSVR,_classes
from sklearn.ensemble import VotingRegressor,BaggingRegressor,_voting,_bagging
from sklearn.base import clone
from compare_svr_composition import sha


def configurations():
    for seed,kind,family,weighted,kernel,drop in itertools.product([17,61],range(3),range(2),range(2),range(2),range(2)):
        if family==0 and drop:continue
        yield dict(seed=seed,kind=kind,family=family,weighted=weighted,kernel=kernel,drop=drop)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(0,.5,(24,4));q=rng.normal(0,.5,(5,4))
    y=x@np.array([2.,-1.3,.7,.1])+rng.normal(0,.03,24);w=rng.uniform(.1,2,24);w[::7]=0
    if c['kernel']:
        a=x.copy();x=np.exp(-.3*np.sum((a[:,None,:]-a[None,:,:])**2,axis=2));q=np.exp(-.3*np.sum((q[:,None,:]-a[None,:,:])**2,axis=2))
    return x,q,y,w


def source(c):
    x,q,y,w=fixture(c);kwargs={'sample_weight':w} if c['weighted'] else {}
    common=dict(C=1.3,tol=1e-6,max_iter=200)
    if c['kind']==0:base=SVR(gamma=.3,epsilon=.07,**common)
    elif c['kind']==1:base=NuSVR(gamma=.3,nu=.3,**common)
    else:base=LinearSVR(epsilon=.07,random_state=17,**common)
    if c['kernel'] and c['kind']<2:base.set_params(kernel='precomputed')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');base.fit(x,2*y+1,**kwargs)
        if c['family']==0:
            second=clone(base).set_params(C=.7);model=VotingRegressor([('a',base),('b',second)],weights=[.3,.7]);model.fit(x,y,**kwargs)
            component=model.transform(q);features=samples=np.empty((0,0))
        else:
            model=BaggingRegressor(estimator=base,n_estimators=3,random_state=c['seed'],max_samples=.8,max_features=3 if c['drop'] else 1.)
            model.fit(x,y,**kwargs)
            component=np.column_stack([m.predict(q[:,f]) for m,f in zip(model.estimators_,model.estimators_features_)])
            features=np.array(model.estimators_features_);samples=np.array(model.estimators_samples_)
        arrays=[model.predict(q)[:,None],model.predict(x)[:,None],component,features,samples]
    return dict(matrices=[dict(shape=list(a.shape),data=a.ravel().tolist()) for a in arrays],seeds=[int(m.random_state) if c['kind']==2 else -1 for m in model.estimators_])


def encode(c):
    x,q,y,w=fixture(c)
    return ' '.join(map(str,[24,x.shape[1],5]+[c[k] for k in ['kind','family','weighted','kernel','drop','seed']]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a) for a in [x.T.ravel(),q.T.ravel(),y,w])+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    files=[Path(__file__),root/'validation/compare_svr_composition.py',root/'app/reference_svr_ensemble_driver.f90',Path(sys.executable),a.executable,Path(_classes.__file__),Path(_voting.__file__),Path(_bagging.__file__),*root.glob('src/*.f90')]
    frozen={str(p.resolve()):sha(p) for p in files};records=[]
    for c in configurations():
        try:records.append(dict(config=c,source=source(c)))
        except (ValueError,TypeError) as e:records.append(dict(config=c,source_error=str(e),source_error_type=type(e).__name__))
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    accepted=[r for r in records if 'source' in r]
    p=subprocess.run([str(a.executable.resolve())],input=''.join(encode(r['config']) for r in accepted),text=True,capture_output=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout);a.report.with_suffix('.stderr.log').write_text(p.stderr);failures=[];i=0
    if p.returncode:failures.append(dict(returncode=p.returncode,stdout=p.stdout[-1000:],stderr=p.stderr[-2000:]))
    else:
        lines=p.stdout.splitlines()
        for j,r in enumerate(records):
            if 'source' not in r:continue
            arrays=[]
            for k in range(5):
                shape=list(map(int,lines[i].split()));data=list(map(float,lines[i+1].split()));i+=2;assert len(data)==np.prod(shape)
                arrays.append(dict(shape=shape,data=data))
            seeds=list(map(int,lines[i].split()));i+=1;r['native']=dict(matrices=arrays,seeds=seeds)
            if seeds!=r['source']['seeds']:failures.append(dict(index=j,seeds=True))
            for k,(v,w) in enumerate(zip(arrays,r['source']['matrices'])):
                same=np.array_equal(v['data'],w['data']) if k>=3 else np.allclose(v['data'],w['data'],rtol=3e-6,atol=3e-6)
                if v['shape']!=w['shape'] or not same:failures.append(dict(index=j,matrix=k))
        assert i==len(lines)
    errors=[(j,r) for j,r in enumerate(records) if 'source_error' in r]
    def reject(item):
        j,r=item;p=subprocess.run([str(a.executable.resolve())],input=encode(r['config']),text=True,capture_output=True)
        expected='kernel SVM precomputed matrix must be square';r.update(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,native_error=expected)
        r['native_error_observed']=bool(p.returncode) and expected in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        return None if r['native_error_observed'] else j
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:failures.extend(dict(index=j,rejection=True) for j in pool.map(reject,errors) if j is not None)
    assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),accepted=len(accepted),rejected=len(errors),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-6,atol=3e-6),indent=2)+'\n')
    print('SVM voting/bagging:',len(records),'configurations;',len(failures),'failures',failures[:10],flush=True);raise SystemExit(bool(failures))


if __name__=='__main__':main()
