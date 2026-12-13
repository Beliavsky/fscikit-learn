"""Compare recursive selectors with unmodified sklearn 1.6.1."""
from pathlib import Path
import argparse,json,subprocess,hashlib,inspect
import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_selection import RFE,RFECV
from sklearn.feature_selection._base import SelectorMixin
from sklearn.utils.validation import validate_data
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier,ExtraTreeRegressor,ExtraTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import get_scorer

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1'
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);clean=rng.normal(size=(48,5));y=3*clean[:,1]-2*clean[:,3];ym=np.column_stack([y,clean[:,0]+2*clean[:,3]])
 labels=(y>np.median(y)).astype(int);w=1+np.arange(48)%7*.2
 classes=[DecisionTreeRegressor,DecisionTreeClassifier,ExtraTreeRegressor,ExtraTreeClassifier,RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier,Ridge]
 report={'status':'running','cases':[],'source_inputs':{}}
 for cls in [RFE,RFECV,SelectorMixin,validate_data,get_scorer,*classes]:
  f=inspect.getsourcefile(cls);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 maximum=0.
 for k,cls in enumerate(classes,1):
  for missing in ([False] if k==9 else [False,True]):
   x=clean.copy()
   if missing:x[rng.rand(*x.shape)<.12]=np.nan
   for kind in [1,2]:
    name=f'k{k}_missing{int(missing)}_kind{kind}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
    base=cls(alpha=.5,solver='lsqr',tol=1e-12) if k==9 else cls(max_depth=4,random_state=7,**({'n_estimators':3} if k>=5 else {}))
    model=RFE(base,n_features_to_select=2) if kind==1 else RFECV(base,cv=3,scoring='neg_mean_squared_error')
    target=ym if k==9 else (labels if k%2==0 else y)
    with sklearn.config_context(enable_metadata_routing=kind==2):
     if kind==2:
      base.set_fit_request(sample_weight=True)
      model.scoring=get_scorer('neg_mean_squared_error').set_score_request(sample_weight=False)
     model.fit(x,target,sample_weight=w)
     if kind==2:model.scoring=get_scorer('neg_mean_squared_error').set_score_request(sample_weight=True)
     score=model.score(x,target,sample_weight=w)
    expected=dict(predict=model.predict(x).ravel(order='F'),score=np.array([score]),support=model.support_.astype(float),ranking=model.ranking_,transform=model.transform(x).ravel(order='F'))
    if kind==2:expected.update(cv_mean=model.cv_results_['mean_test_score'],cv_std=model.cv_results_['std_test_score'],cv_counts=model.cv_results_['n_features'])
    if k!=9:
     q=x.copy();q[0,0]=np.inf;q[1,1]=np.nan
     expected.update(nonfinite_dense=model.transform(q).ravel(order='F'),nonfinite_csr=model.transform(sparse.csr_matrix(q)).toarray().ravel(order='F'),nonfinite_csc=model.transform(sparse.csc_matrix(q)).toarray().ravel(order='F'),inverse_csr=model.inverse_transform(model.transform(sparse.csr_matrix(q))).toarray().ravel(order='F'))
    data=folder/'input.txt';data.write_text(f'48 5 {k} {kind}\n'+'\n'.join(' '.join(map(str,[*x[i],y[i],ym[i,1],labels[i],w[i]])) for i in range(48))+'\n')
    output=folder/'native.txt'
    proc=subprocess.run([str(a.driver),str(data),str(output)],capture_output=True,text=True)
    (folder/'native.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,(name,proc.stderr)
    actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in output.read_text().splitlines())}
    assert actual.keys()==expected.keys(),name
    errors={}
    for key,val in expected.items():
     np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
     finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
    (folder/'expected.json').write_text(json.dumps({key:val.tolist() for key,val in expected.items()},indent=2)+'\n')
    report['cases'].append(dict(name=name,maximum_errors=errors))
 guards={}
 def reject(name,fn):
  try:fn()
  except ValueError as error:guards[name]=str(error)
  else:raise AssertionError(name+' unexpectedly accepted')
 missing=clean.copy();missing[0,0]=np.nan
 infinite=clean.copy();infinite[0,0]=np.inf
 reject('fit_inf',lambda:RFE(DecisionTreeRegressor()).fit(infinite,y))
 reject('ridge_nan',lambda:RFE(Ridge()).fit(missing,y))
 reject('absolute_nan',lambda:RFE(DecisionTreeRegressor(criterion='absolute_error')).fit(missing,y))
 reject('sparse_nan',lambda:RFE(DecisionTreeRegressor()).fit(sparse.csr_matrix(missing),y))
 model=RFE(DecisionTreeRegressor(random_state=7),n_features_to_select=2).fit(clean,y)
 reduced=model.transform(clean);reduced[0,0]=np.nan
 reject('inverse_nan',lambda:model.inverse_transform(reduced))
 model=RFE(DecisionTreeRegressor(criterion='absolute_error')).fit(clean,y)
 reject('strict_transform',lambda:model.transform(missing))
 model=RFE(DecisionTreeRegressor()).fit(clean,y);model.estimator.criterion='absolute_error'
 reject('dynamic_tag',lambda:model.transform(missing))
 report['source_guards']=guards
 report.update(status='passed',maximum_absolute_error=maximum,case_count=len(report['cases']))
 (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(f'{len(report["cases"])} recursive missing/base-score cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
