"""CategoricalNB signed batches, growth/retraction and quiet IEEE likelihoods."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.naive_bayes import CategoricalNB


def fixtures():
    for seed,shape,weights,alpha,force,prior,minimum,workflow in itertools.product(
            [0,42],[(12,1,1),(15,3,2),(18,5,3)],['positive','signed','negative','zero_sum','zero'],
            [0.,1e-12,.5],[True,False],range(3),range(3),['batch','stream']):
        yield dict(seed=seed,shape=shape,weights=weights,alpha=alpha,force=force,prior=prior,minimum=minimum,workflow=workflow)
    for witness in range(3):yield dict(witness=witness)


def sequence(c):
    if 'witness' in c:
        witness=c['witness'];labels=np.array([-4]);p=1;q=np.array([[0.],[1.],[5.]])
        if witness==0:steps=[(0,np.zeros((1,1)),np.array([-4]),np.array([1e16])),
                            (1,np.zeros((2,1)),np.array([-4,-4]),np.array([-1e16,1.]))]
        else:
            w=np.array([1e16,1.,-1e16,1.,0.,0.,0.,0.]+([1.] if witness==2 else []))
            x=np.zeros((len(w),1)) if witness==1 else np.arange(len(w))[:,None].astype(float)
            steps=[(1,x,np.full(len(w),-4),w)]
        return dict(alpha=1.,force_alpha=True,fit_prior=True),labels,q,np.full(3,-4),np.array([1.,-.5,1.]),np.zeros(1,int),steps
    n,p,k=c['shape'];rng=np.random.RandomState(c['seed']);labels=np.array([-4,7,19][:k]);y=labels[np.arange(n)%k]
    x=rng.randint(0,6,(n,p)).astype(float);x[0]=0;x[1]=5
    w=np.resize([1.,.5,2.,.25,0.,1.],n)
    if c['weights']=='signed':w[1::3]*=-2
    if c['weights']=='negative':w=-w
    if c['weights']=='zero':w[:]=0
    if c['weights']=='zero_sum':
        for label in labels:
            rows=np.flatnonzero(y==label);w[rows]=np.resize([1.,-1.,.5,-.5],len(rows));w[rows[-1]]=-w[rows[:-1]].sum()
    half=n//2
    if c['workflow']=='batch':steps=[(0,x,y,w),(1,x,y,-w),(1,x,y,.5*w),(0,x,y,w)]
    else:
        low=x[:half]%2;high=x[half:].copy();high[0]=5;all_x=np.vstack([low,high])
        steps=[(1,low,y[:half],w[:half]),(1,high,y[half:],w[half:]),
               (1,all_x,y,-w),(1,low,y[:half],.5*w[:half])]
    minimum=None if c['minimum']==0 else 4 if c['minimum']==1 else np.arange(p)%3+2
    minima=np.asarray(minimum) if c['minimum']==2 else np.zeros(p,int)
    prior=np.arange(k)*.4 if c['prior']==2 else None
    options=dict(alpha=c['alpha'],force_alpha=c['force'],fit_prior=c['prior']!=1,class_prior=prior,min_categories=minimum)
    q=rng.randint(0,12,(5,p)).astype(float);q[0]=0;q[1]=5
    return options,labels,q,np.resize(labels,len(q)),np.array([-1.,.5,2.,1.,-.5]),minima,steps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,*[root/p for p in ['src/sklearn_categorical_nb.f90',
        'src/sklearn_ieee_math.f90','app/reference_categorical_signed_driver.f90']],
        *[Path(sklearn.__file__).parent/p for p in ['naive_bayes.py','preprocessing/_label.py','metrics/_classification.py']]]
    hashes={str(p):sha(p) for p in files};cases=list(fixtures());payload=str(len(cases))+'\n';expected=[];stages=[]
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for index,c in enumerate(cases):
            options,labels,q,truth,qw,minima,steps=sequence(c);model=CategoricalNB(**options);p=q.shape[1]
            minimum=options.get('min_categories');scalar_min=minimum if np.isscalar(minimum) else 0
            prior=options.get('class_prior')
            payload+=' '.join(map(str,[len(labels),p,len(q),len(steps),options['alpha'],int(options['force_alpha']),
                int(options['fit_prior']),int(prior is not None),scalar_min or 0]))+'\n'
            payload+=' '.join(map(str,labels[::-1]))+'\n'+' '.join(map(str,minima))+'\n'
            if prior is not None:payload+=' '.join(map(str,prior))+'\n'
            for row,label,weight in zip(q,truth,qw):payload+=' '.join(format(v,'.17g') for v in [*row,label,weight])+'\n'
            for step,(op,x,y,w) in enumerate(steps):
                payload+=f'{op} {len(x)}\n'
                for row,label,weight in zip(x,y,w):payload+=' '.join(format(v,'.17g') for v in [*row,label,weight])+'\n'
                if op==0:model.fit(x,y,sample_weight=w)
                else:model.partial_fit(x,y,classes=labels[::-1],sample_weight=w)
                widths=np.array([table.shape[1] for table in model.category_count_]);query=q%widths
                result=dict(classes=model.classes_,class_count=model.class_count_,prior=model.class_log_prior_,
                            categories=model.n_categories_,features=[model.n_features_in_])
                for j in range(p):result['count'+str(j+1)]=model.category_count_[j];result['feature'+str(j+1)]=model.feature_log_prob_[j]
                result.update(joint=model._joint_log_likelihood(model._check_X(query)),logp=model.predict_log_proba(query),
                    proba=model.predict_proba(query),prediction=model.predict(query),
                    score=[model.score(query,truth,sample_weight=qw)],ordinary=[model.score(query,truth)])
                expected.append({name:np.asarray(value).ravel(order='F').tolist() for name,value in result.items()})
                stages.append(dict(case=index,step=step))
            if (index+1)%360==0:print(index+1,'signed categorical sequences prepared',flush=True)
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
            actual[index][field]=value.tolist();want=np.asarray(expected[index][field])
            exact=field in ['classes','categories','features','prediction']
            passed=value.shape==want.shape and (np.array_equal(value,want) if exact else np.allclose(value,want,atol=3e-10,rtol=3e-10,equal_nan=True))
            checks.append(dict(stage=index,field=field,passed=bool(passed)))
    assert len(actual)==len(expected);assert hashes=={p:sha(p) for p in hashes}
    gaps=[c for c in checks if not c['passed']]
    report=dict(cases=cases,stages=stages,actual=actual,expected=expected,checks=checks,gaps=gaps,hashes=hashes,
                strict_parity=not gaps,sklearn_version=sklearn.__version__)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(len(cases),'sequences;',len(actual),'states;',len(checks),'groups;',len(gaps),'gaps',flush=True)
    if gaps:print(gaps[:16],flush=True)
    raise SystemExit(bool(gaps))


if __name__=='__main__':main()
