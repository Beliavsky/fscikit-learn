"""Signed discrete NB counts, quiet IEEE results and weighted scores vs sklearn."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB
from compare_nb_sparse import stored,pack


def fixtures():
    for seed,model,weight_mode,alpha,representation,layout,prior,workflow in itertools.product(
            [0,7,42],[0,1,2,3],['positive','signed','negative','zero_sum','zero'],[0.,.5,1.],
            ['dense','csr','mixed'],[False,True],[0,1,2],['batch','stream']):
        yield dict(seed=seed,model=model,weights=weight_mode,alpha=alpha,representation=representation,
                   layout=layout,prior=prior,workflow=workflow)


def sequence(c):
    n,p,k={0:(12,3,2),7:(8,1,1),42:(9,5,3)}[c['seed']]
    rng=np.random.RandomState(c['seed']);x=rng.randint(0,4,(n,p)).astype(float);x[0]=0
    q=rng.randint(0,4,(5,p)).astype(float);q[0]=0
    labels=np.array([-4,7,19][:k]);y=labels[np.arange(n)%k];qy=labels[np.arange(5)%k]
    w=np.resize([1.,.5,2.,.25,0.,1.],n)
    if c['weights']=='signed':w[1::3]*=-2
    if c['weights']=='negative':w=-w
    if c['weights']=='zero':w[:]=0
    if c['weights']=='zero_sum':
        for label in labels:
            indices=np.flatnonzero(y==label);w[indices]=np.resize([1.,-1.,.5,-.5],len(indices))
            w[indices[-1]]=-np.sum(w[indices[:-1]])
    qw=np.array([-.5,.5,1.5,2.5,3.5]) if c['seed']!=42 else np.array([-3.,1.,-2.,.5,1.])
    raw=c['model']==1 and c['prior']==2
    if raw:x=x/2-.5;q=q/2-.5
    x=stored(x,c['layout']);q=stored(q,c['layout'])
    if c['workflow']=='batch':stages=[(0,x,w),(1,x,-w),(1,x,.5*w),(0,x,w)]
    else:
        half=n//2;stages=[(1,x[:half],w[:half]),(1,x[half:],w[half:]),(1,x,-w),(1,x,.5*w)]
    stages=[(op,0 if c['representation']=='dense' else 1 if c['representation']=='csr' else i%2,
             data,y[:data.shape[0]] if c['workflow']=='batch' or i!=1 else y[n//2:],weight)
            for i,(op,data,weight) in enumerate(stages)]
    prior=np.linspace(0.,.4,k) if c['prior']==2 else None
    options=dict(alpha=c['alpha'],fit_prior=c['prior']!=1,class_prior=prior,force_alpha=True)
    if c['model']==1:options['binarize']=None if raw else .7
    if c['model']>=2:options['norm']=c['model']==3
    return options,labels,q,qy,qw,stages


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--diagnostic',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,root/'src/sklearn_naive_bayes.f90',root/'app/reference_nb_signed_driver.f90',
           root/'validation/compare_nb_sparse.py',*[Path(sklearn.__file__).parent/p for p in
           ['naive_bayes.py','base.py','preprocessing/_label.py','metrics/_classification.py','utils/validation.py']]]
    hashes={str(p):sha(p) for p in files};cases=list(fixtures());payload=str(len(cases))+'\n';expected=[];stages=[]
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        for index,c in enumerate(cases):
            options,labels,q,qy,qw,steps=sequence(c);k=len(labels);p=q.shape[1]
            cls=[MultinomialNB,BernoulliNB,ComplementNB,ComplementNB][c['model']];model=cls(**options)
            payload+=' '.join(map(str,[min(c['model'],2),k,p,len(steps),c['alpha'],int(options['fit_prior']),
                int(c['model']==3),int(options.get('binarize',0) is not None),.7,int(c['prior']==2),0]))+'\n'
            payload+=' '.join(map(str,labels[::-1]))+'\n'
            if c['prior']==2:payload+=' '.join(map(str,options['class_prior']))+'\n'
            payload+=pack(q)+' '.join(map(str,qy))+'\n'+' '.join(map(str,qw))+'\n'
            for step,(op,rep,x,y,w) in enumerate(steps):
                payload+=f'{op} {rep}\n'+pack(x)+' '.join(map(str,y))+'\n'+' '.join(map(str,w))+'\n'
                train=x if rep else x.toarray()
                if op==0:model.fit(train,y,sample_weight=w)
                else:model.partial_fit(train,y,classes=labels[::-1],sample_weight=w)
                result=dict(classes=model.classes_,feature_count=model.feature_count_,class_count=model.class_count_,
                    feature_log_prob=model.feature_log_prob_,class_log_prior=model.class_log_prior_,
                    features=[model.n_features_in_])
                for prefix,data in [('',q),('dense_',q.toarray())]:
                    result.update({prefix+'joint':model._joint_log_likelihood(model._check_X(data)),
                        prefix+'logp':model.predict_log_proba(data),prefix+'proba':model.predict_proba(data),
                        prefix+'predict':model.predict(data),prefix+'score':[model.score(data,qy,sample_weight=qw)]})
                if c['model']>=2:result['feature_all']=model.feature_all_
                expected.append({key:np.asarray(value).ravel(order='F').tolist() for key,value in result.items()})
                stages.append(dict(case=index,step=step))
            if (index+1)%360==0:print(index+1,'Source signed NB sequences prepared',flush=True)
    run=subprocess.run([str(args.executable)],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr[-2000:])
    lines=iter(run.stdout.splitlines());actual=[];checks=[];index=-1
    for line in lines:
        parts=line.split()
        if not parts:continue
        if parts[0]=='BEGIN':index+=1;actual.append({})
        elif parts[0]=='END':assert actual[index].keys()==expected[index].keys()
        else:
            field=parts[0];size=int(parts[1]);values=np.fromstring(next(lines),sep=' ');assert len(values)==size
            want=np.asarray(expected[index][field]);actual[index][field]=values.tolist()
            exact=field in ['classes','features','predict','dense_predict']
            passed=values.shape==want.shape and (np.array_equal(values,want) if exact else
                np.allclose(values,want,atol=3e-10,rtol=3e-10,equal_nan=True))
            checks.append(dict(stage=index,field=field,passed=bool(passed)))
    assert len(actual)==len(expected);assert hashes=={p:sha(p) for p in hashes}
    gaps=[c for c in checks if not c['passed']]
    result=dict(cases=cases,stages=stages,actual=actual,expected=expected,checks=checks,gaps=gaps,
                hashes=hashes,strict_parity=not gaps,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(len(cases),'sequences;',len(actual),'stages;',len(checks),'groups;',len(gaps),'gaps',flush=True)
    if gaps:print(gaps[:16],flush=True)
    raise SystemExit(bool(gaps) and not args.diagnostic)


if __name__=='__main__':main()
