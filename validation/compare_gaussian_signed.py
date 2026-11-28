"""GaussianNB signed weighted moments, zero-mass transitions and likelihoods."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.naive_bayes import GaussianNB


def fixtures():
    for seed,shape,weights,smoothing,fixed,workflow,data in itertools.product([0,42],
            [(12,1,1),(15,3,2),(18,5,3)],['positive','signed','negative','zero_sum','zero','tiny_pos','tiny_neg','unweighted'],
            [0.,1e-9,.1],range(2),['batch','stream','recover'],['normal','constant']):
        yield dict(seed=seed,shape=shape,weights=weights,smoothing=smoothing,fixed=fixed,workflow=workflow,data=data)
    for witness in range(3):yield dict(witness=witness)


def sequence(c):
    if 'witness' in c:
        if c['witness']==0:
            x=np.array([[0.],[1.],[0.],[1.]]);labels=np.array([-4,7]);y=np.array([-4,-4,7,7]);w=np.array([.5,.5,-.5,-.5])
        else:
            x=np.arange(8)[:,None].astype(float);labels=np.array([-4]);y=np.full(8,-4)
            w=np.full(8,(1e-8 if c['witness']==1 else -1e-8)/8)
        return 1e-9,None,labels,np.array([[0.],[.5],[1.]]),np.resize(labels,3),np.array([1.,-.5,1.]),[(0,x,y,w)]
    n,p,k=c['shape'];rng=np.random.RandomState(c['seed']);labels=np.array([-4,7,19][:k]);indices=np.arange(n)%k;y=labels[indices]
    x=(rng.randint(-4,5,(n,p))/4)+indices[:,None]*2
    if c['data']=='constant':x[:]=indices[:,None]*2
    w=np.resize([1.,.5,2.,.25,0.,1.],n)
    if c['weights']=='unweighted':w[:]=1
    if c['weights']=='signed':w[1::3]*=-2
    if c['weights']=='negative':w=-w
    if c['weights']=='zero':w[:]=0
    if c['weights']=='tiny_pos':w[:]=1e-9/n
    if c['weights']=='tiny_neg':w[:]=-1e-9/n
    if c['weights']=='zero_sum':
        for label in labels:
            rows=np.flatnonzero(y==label);w[rows]=np.resize([1.,-1.,.5,-.5],len(rows));w[rows[-1]]=-w[rows[:-1]].sum()
    half=n//2
    if c['workflow']=='batch':steps=[(0,x,y,w),(1,x,y,-w),(1,x,y,.5*w),(0,x,y,w)]
    elif c['workflow']=='stream':steps=[(1,x[:half],y[:half],w[:half]),(1,x[half:],y[half:],w[half:]),(1,x,y,-w),(1,x,y,.5*w)]
    else:
        rows=y==labels[0];other=~rows
        if not other.any():other=rows
        steps=[(0,x,y,w),(1,x,y,-w),(1,x[rows],y[rows],np.ones(rows.sum())),(1,x[other],y[other],np.ones(other.sum()))]
    if c['weights']=='unweighted':steps=[(2 if op==0 else 3,x,y,w) for op,x,y,w in steps]
    q=rng.randint(-4,9,(5,p))/4;truth=np.resize(labels,5);qw=np.array([-1.,.5,2.,1.,-.5])
    prior=np.arange(1,k+1,dtype=float);prior/=prior.sum()
    if c['fixed'] and k>1:prior[0]=0;prior[1:]/=prior[1:].sum()
    return c['smoothing'],prior if c['fixed'] else None,labels,q,truth,qw,steps


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,*[root/p for p in ['src/sklearn_naive_bayes.f90','src/sklearn_ieee_math.f90',
        'app/reference_gaussian_signed_driver.f90']],*[Path(sklearn.__file__).parent/p for p in
        ['naive_bayes.py','metrics/_classification.py','utils/validation.py']]]
    hashes={str(p):sha(p) for p in files};cases=list(fixtures());payload=str(len(cases))+'\n';expected=[];stages=[]
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for index,c in enumerate(cases):
            smoothing,prior,labels,q,truth,qw,steps=sequence(c);model=GaussianNB(var_smoothing=smoothing,priors=prior)
            payload+=' '.join(map(str,[len(labels),q.shape[1],len(q),len(steps),smoothing,int(prior is not None)]))+'\n'
            payload+=' '.join(map(str,labels[::-1]))+'\n'
            if prior is not None:payload+=' '.join(map(str,prior))+'\n'
            for row,label,weight in zip(q,truth,qw):payload+=' '.join(format(v,'.17g') for v in [*row,label,weight])+'\n'
            for step,(op,x,y,w) in enumerate(steps):
                payload+=f'{op} {len(x)}\n'
                for row,label,weight in zip(x,y,w):payload+=' '.join(format(v,'.17g') for v in [*row,label,weight])+'\n'
                if op in [0,2]:model.fit(x,y,sample_weight=None if op==2 else w)
                else:model.partial_fit(x,y,classes=labels[::-1],sample_weight=None if op==3 else w)
                result=dict(classes=model.classes_,class_count=model.class_count_,mean=model.theta_,variance=model.var_,
                    prior=model.class_prior_,epsilon=[model.epsilon_],features=[model.n_features_in_],
                    joint=model._joint_log_likelihood(q),logp=model.predict_log_proba(q),proba=model.predict_proba(q),
                    prediction=model.predict(q),score=[model.score(q,truth,sample_weight=qw)],ordinary=[model.score(q,truth)])
                expected.append({name:np.asarray(value).ravel(order='F').tolist() for name,value in result.items()})
                stages.append(dict(case=index,step=step))
            if (index+1)%216==0:print(index+1,'signed Gaussian sequences prepared',flush=True)
    run=subprocess.run([str(args.executable)],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1200:],run.stderr[-2400:])
    rows=iter(run.stdout.splitlines());actual=[];checks=[];index=-1
    for line in rows:
        parts=line.split()
        if not parts:continue
        if parts[0]=='BEGIN':index+=1;actual.append({})
        elif parts[0]=='END':assert actual[index].keys()==expected[index].keys()
        else:
            field=parts[0];value=np.fromstring(next(rows),sep=' ');assert len(value)==int(parts[1])
            actual[index][field]=value.tolist();want=np.asarray(expected[index][field]);exact=field in ['classes','features','prediction']
            passed=value.shape==want.shape and (np.array_equal(value,want) if exact else np.allclose(value,want,atol=3e-10,rtol=3e-10,equal_nan=True))
            checks.append(dict(stage=index,field=field,passed=bool(passed)))
    assert len(actual)==len(expected);assert hashes=={p:sha(p) for p in hashes}
    gaps=[c for c in checks if not c['passed']]
    result=dict(cases=cases,stages=stages,actual=actual,expected=expected,checks=checks,gaps=gaps,hashes=hashes,
                strict_parity=not gaps,sklearn_version=sklearn.__version__)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(len(cases),'sequences;',len(actual),'states;',len(checks),'groups;',len(gaps),'gaps',flush=True)
    if gaps:print(gaps[:16],flush=True)
    raise SystemExit(bool(gaps))


if __name__=='__main__':main()
