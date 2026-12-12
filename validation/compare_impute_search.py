"""Compare typed imputer controls and composition/search behavior to sklearn."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp
import sklearn
import pandas as pd
from sklearn.impute import KNNImputer,SimpleImputer,MissingIndicator
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
 sources={inspect.getsourcefile(c) for c in [KNNImputer,SimpleImputer,MissingIndicator,Pipeline,FeatureUnion,ColumnTransformer,Ridge,GridSearchCV]}
 report=dict(status='running',sklearn=sklearn.__version__,pandas=pd.__version__,source_guards=[],source_hashes={p:sha(p) for p in sources},executable_sha256=sha(args.executable),cases=[],failures=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 configs=[(kind,model,storage,variant,marker) for kind in range(1,7) for model in range(1,4) for storage in ([0,1] if kind!=6 and model!=2 else [0]) for variant,marker in itertools.product([0,1],repeat=2)]
 configs += [(7,2,0,variant,marker) for variant,marker in itertools.product([0,1],repeat=2)]
 for index,cfg in enumerate(configs,1):
  kind,modelkind,storage,variant,finite_marker=cfg
  marker=-9. if finite_marker else np.nan
  x=np.array([[np.sin(.31*i*j)+.1*((i+j)%3) for j in range(1,5)] for i in range(1,19)])
  y=x[:,0]-.7*x[:,1]+x[:,2]
  for i in range(1,19):
   if i%3==0:x[i-1,0]=marker
   if i%4==0:x[i-1,2]=marker
  x[:,3]=marker;q=x[:5].copy()
  if modelkind==1:base=SimpleImputer(missing_values=marker,strategy='median' if variant else 'mean',add_indicator=bool(variant),keep_empty_features=bool(variant))
  elif modelkind==2:base=KNNImputer(missing_values=marker,weights='distance' if variant else 'uniform',add_indicator=bool(variant),keep_empty_features=bool(variant))
  else:base=MissingIndicator(missing_values=marker,features='all' if variant else 'missing-only',error_on_new=not bool(variant))
  data=sp.csr_matrix(x) if storage else x;query=sp.csr_matrix(q) if storage else q
  names=[];parts=[]
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if kind==7:
    base.fit(pd.DataFrame(x,columns=list('abcd')));z=base.transform(pd.DataFrame(q,columns=list('abcd')));names=base.get_feature_names_out()
   elif kind==1:
    base.fit(data);z=base.transform(query);names=base.get_feature_names_out(['a','b','c','d'] if variant else None)
   elif kind==4:
    model=FeatureUnion([('impute',base),('mask',MissingIndicator(missing_values=marker,features='all',error_on_new=False))]);model.fit(data);z=model.transform(query);names=model.get_feature_names_out()
   elif kind==5:
    model=ColumnTransformer([('impute',base,[0,2])]);model.fit(data);z=model.transform(query);names=model.get_feature_names_out()
   else:
    model=Pipeline([('impute',base),('ridge',Ridge(alpha=.5,solver='lsqr',tol=1e-12))])
    if kind==3:model=Pipeline([('nested',model)])
    if kind==6:
     key,values={1:('strategy',['mean','median']),2:('n_neighbors',[1,3]),3:('features',['all','missing-only'])}[modelkind]
     search=GridSearchCV(model,{'impute__'+key:values},cv=3).fit(data,y)
     parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],[search.best_index_,search.best_score_],search.predict(query)]
    else:model.fit(data,y);parts=[model.predict(query)]
   if kind in [1,4,5,7]:parts=[[int(sp.issparse(z))],z.toarray() if sp.issparse(z) else z]
  prefix=out/f'case_{index:04}';input_path=Path(str(prefix)+'_input.txt');input_path.write_text(' '.join(map(str,cfg))+'\n')
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(str(prefix)+'_source.txt',expected)
  proc=subprocess.run([str(args.executable.resolve()),str(input_path.resolve())],capture_output=True,text=True)
  Path(str(prefix)+'_actual.txt').write_text(proc.stdout+proc.stderr)
  lines=proc.stdout.splitlines();actual_names=[line[5:] for line in lines if line.startswith('NAME ')]
  actual=np.fromstring(' '.join(line for line in lines if not line.startswith('NAME ')),sep=' ')
  record=dict(case=index,configuration=cfg,names=list(names),warnings=[str(w.message) for w in caught],input_sha256=sha(input_path));report['cases'].append(record)
  if proc.returncode or actual.shape!=expected.shape or actual_names!=list(names):report['failures'].append(dict(case=index,reason='native failure, shape or names',returncode=proc.returncode))
  else:
   record['max_difference']=float(np.max(abs(actual-expected),initial=0))
   if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=index,reason='numeric mismatch',difference=record['max_difference']))
  if index%20==0:save()
 named=KNNImputer().fit(pd.DataFrame([[1.,2.],[3.,np.nan]],columns=['a','b']))
 guards=[('unfitted_names',lambda:KNNImputer().get_feature_names_out()),('wrong_names',lambda:named.get_feature_names_out(['wrong','b'])),('name_count',lambda:named.get_feature_names_out(['a'])),('unknown',lambda:KNNImputer().set_params(neighbors_typo=2)),('long_metric',lambda:KNNImputer(metric='nan_euclidean_extra_suffix').fit([[1.,2.]]))]
 for label,action in guards:
  try:action()
  except (ValueError,AttributeError) as error:report['source_guards'].append(dict(case=label,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+label)
 assert all(sha(p)==h for p,h in report['source_hashes'].items()) and sha(args.executable)==report['executable_sha256']
 report['status']='failed' if report['failures'] else 'passed';save()
 print(report['status'],len(configs),'configurations',len(report['failures']),'differences',flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
