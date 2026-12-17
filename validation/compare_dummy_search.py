"""Dummy scalar/multioutput constructor and search adapters vs sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,subprocess,sys,warnings
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import GridSearchCV


def main():
 p=argparse.ArgumentParser();p.add_argument('--executable',required=True,type=Path);p.add_argument('--report',required=True,type=Path);a=p.parse_args()
 assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6' and scipy.__version__=='1.15.3'
 a.report.parent.mkdir(parents=True,exist_ok=True);inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out')
 records=[];maximum=0.;fields=0;cvfits=0
 def flat(value):return np.asarray(value,dtype=float).ravel(order='F').tolist()
 def probability(model,q):
  value=model.predict_proba(q)
  return sum((flat(part) for part in value),[]) if isinstance(value,list) else flat(value)
 for seed in [7,42]:
  rng=np.random.RandomState(seed);x=rng.normal(size=(48,3));q=rng.normal(size=(7,3));weights=rng.uniform(.2,2,48);weights[::11]=0
  for family,nout,workflow,weighted,prefit in itertools.product([1,2],[1,2],range(4),range(2),range(2)):
   strategies=['prior','most_frequent','stratified','uniform','constant'] if family==1 else ['mean','median','quantile','constant']
   if family==1:
    y=rng.choice([-3,2,8],48) if nout==1 else rng.randint(0,2,size=(48,2))
    truth=rng.choice([-3,2,8],7) if nout==1 else rng.randint(0,2,size=(7,2))
    # Each fold must retain every class, including the constant label.
    if nout==1:y[:12]=np.tile([-3,2,8],4)
    else:y[:4]=[[0,0],[1,1],[0,1],[1,0]]
   else:
    y=rng.normal(size=(48,nout))+np.arange(nout)*2+1
    truth=rng.normal(size=(7,nout))+np.arange(nout)*2+1
    if nout==1:y=y[:,0];truth=truth[:,0]
   for setting,strategy in enumerate(strategies,1):
    cls=DummyClassifier if family==1 else DummyRegressor;base=cls()
    if prefit:base.fit(x[:12],y[:12])
    prefix=''
    if workflow:
     steps=[]
     if workflow>=2:steps.append(('csr',FunctionTransformer(csr_matrix,accept_sparse=True)))
     steps.append(('dummy',base));base=Pipeline(steps);prefix='dummy__'
     if workflow==3:base=Pipeline([('inner',base)]);prefix='inner__dummy__'
    constant=(-3 if nout==1 else [0,1]) if family==1 else (.4 if nout==1 else [.4,1.2])
    params={prefix+'strategy':strategy,prefix+'constant':constant,prefix+('random_state' if family==1 else 'quantile'):seed if family==1 else .37}
    base.set_params(**params);fit_kw={prefix+'sample_weight':weights} if weighted else {}
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');base.fit(x,y,**fit_kw)
     expected=flat(base.predict(q))+[base.score(q,truth)]
     if family==1:expected+=probability(base,q)
     search=GridSearchCV(base,{prefix+'strategy':strategies},cv=3,error_score='raise').fit(x,y,**fit_kw)
     index_position=len(expected);expected+=[search.best_index_+1,search.best_score_]
     expected+=flat(search.cv_results_['mean_test_score'])+flat(search.cv_results_['std_test_score'])
     rank_start=len(expected);expected+=flat(search.cv_results_['rank_test_score'])
     prediction_start=len(expected);expected+=flat(search.predict(q))+[search.score(q,truth)]
     if family==1:expected+=probability(search,q)
    yy=np.asarray(y).reshape(48,nout);tt=np.asarray(truth).reshape(7,nout)
    with inp.open('w') as stream:
     stream.write(f'48 3 7 {nout} {family} {setting} {workflow} {weighted} {prefit} {seed}\n')
     np.savetxt(stream,np.column_stack([x,yy]),fmt='%.17g');np.savetxt(stream,np.column_stack([q,tt]),fmt='%.17g')
     if weighted:np.savetxt(stream,weights[None,:],fmt='%.17g')
    run=subprocess.run([str(a.executable.resolve()),str(inp.resolve()),str(out.resolve())],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    label=(seed,family,nout,workflow,weighted,prefit,setting)
    assert run.returncode==0,(label,run.stdout)
    actual=np.array([float(v) for v in out.read_text().split()]);expected=np.array(expected)
    assert actual.shape==expected.shape,(label,actual.shape,expected.shape)
    exact=[index_position,*range(rank_start,rank_start+len(strategies))]
    if family==1:exact+=list(range(7*nout))+list(range(prediction_start,prediction_start+7*nout))
    assert np.array_equal(actual[exact],expected[exact]),(label,actual[exact],expected[exact])
    np.testing.assert_allclose(actual,expected,rtol=3e-12,atol=3e-12,err_msg=str(label))
    error=float(max(abs(actual-expected)));maximum=max(maximum,error);fields+=len(actual);cvfits+=3*len(strategies)
    records.append(dict(seed=seed,family=cls.__name__,outputs=nout,workflow=workflow,weighted=weighted,prefit=prefit,strategy=strategy,max_abs_error=error,actual=actual.tolist(),expected=expected.tolist()))
  print('seed',seed,'passed',flush=True)
 sources={inspect.getsourcefile(cls) for cls in [DummyClassifier,DummyRegressor,Pipeline,FunctionTransformer,GridSearchCV]}
 report=dict(status='passed',python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,source_sha256={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sorted(sources)},configurations=len(records),fields=fields,cross_validation_fits=cvfits,refits=len(records),max_abs_error=maximum,rtol=3e-12,atol=3e-12,exact_labels_best_indices_ranks=True,sparse_scope='CSR final inputs produced inside dense-input pipelines; direct sparse GridSearchCV input is not claimed',records=records,executable_sha256=hashlib.sha256(a.executable.read_bytes()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(len(records),'dummy search configurations passed',flush=True)
if __name__=='__main__':main()
