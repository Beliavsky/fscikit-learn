"""Random projection direct and composite methods compared with sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,scipy.sparse as sp
import sklearn
from sklearn.random_projection import GaussianRandomProjection,SparseRandomProjection
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dense=lambda x:x.toarray() if sp.issparse(x) else np.asarray(x)

def reconstruction_score(model,x,y=None):return -float(np.mean((dense(x)-model.inverse_transform(model.transform(x)))**2))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True);assert sklearn.__version__=='1.6.1'
 objects=[GaussianRandomProjection,SparseRandomProjection,Pipeline,FeatureUnion,ColumnTransformer,StandardScaler,Ridge,GridSearchCV]
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in {inspect.getsourcefile(o) for o in objects}},cases=[],failures=[],source_guards=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 x=np.array([[0 if (i+j)%3==0 else np.sin(.17*i*j)+np.cos(.31*(i+j)) for j in range(1,7)] for i in range(1,21)])
 y=x[:,0]-2*x[:,1]+.3*x[:,5]
 configs=[]
 for kind in range(1,9):
  for storage in ([0,1] if kind<=6 else [0]):
   for seed,cache in itertools.product([0,42],[0,1]):
    configs.append((kind,0,storage,0,0,cache,seed,-1.))
    configs += [(kind,1,storage,component_storage,output,cache,seed,density) for component_storage,output,density in itertools.product([0,1],[0,1],[-1.,.3,1.])]
 for number,cfg in enumerate(configs,1):
  kind,modelkind,storage,component_storage,output,cache,seed,density=cfg
  label=f'case_{number:04}';path=out/(label+'_input.txt');path.write_text(' '.join(map(str,cfg))+'\n')
  options=dict(n_components=3,random_state=seed,compute_inverse_components=bool(cache))
  if modelkind:options.update(density='auto' if density==-1 else density,dense_output=bool(output))
  base=(SparseRandomProjection if modelkind else GaussianRandomProjection)(**options)
  data=sp.csr_matrix(x) if storage else x
  graph=Pipeline([('scale',StandardScaler(with_mean=not storage)),('project',base)]) if kind in [2,3] else Pipeline([('project',base)])
  names=[];parts=[]
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if kind==1:
    z=base.fit_transform(data);back=base.inverse_transform(z);names=base.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z),back]
   elif kind in [2,3]:
    model=Pipeline([('nested',graph)]) if kind==3 else graph
    z=model.fit_transform(data);back=model.inverse_transform(z);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z),back]
   elif kind==4:
    model=FeatureUnion([('g',GaussianRandomProjection(n_components=2,random_state=seed)),('p',base)])
    z=model.fit_transform(data);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind==5:
    model=ColumnTransformer([('project',base,[0,2,5]),('keep','passthrough',[1,3])],sparse_threshold=.8)
    z=model.fit_transform(data);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind in [6,7]:
    graph=Pipeline([('project',base),('ridge',Ridge(alpha=.5,solver='lsqr',tol=1e-12))])
    if kind==6:
     graph.fit(data,y);prediction=graph.predict(data);prefix=graph[:1];z=prefix.transform(data);names=prefix.get_feature_names_out();parts=[prediction,np.array([int(sp.issparse(z))]),dense(z)]
    else:
     search=GridSearchCV(graph,{'project__n_components':[2,3]},cv=3).fit(data,y)
     parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],np.array([search.best_index_,search.best_score_]),search.predict(data)]
   else:
    search=GridSearchCV(base,{'n_components':[2,3]},cv=3,scoring=reconstruction_score).fit(data,y)
    parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],np.array([search.best_index_,search.best_score_])]
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(out/(label+'_source.txt'),expected)
  proc=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True);(out/(label+'_actual.txt')).write_text(proc.stdout+proc.stderr)
  current=dict(case=number,kind=kind,modelkind=modelkind,storage=storage,component_storage=component_storage,dense_output=output,cache=cache,seed=seed,density=density,input_sha256=sha(path),names=list(names),source_warnings=[str(w.message) for w in caught]);report['cases'].append(current)
  if proc.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
  lines=proc.stdout.splitlines();actual_names=[line[5:] for line in lines if line.startswith('NAME ')];actual=np.fromstring(' '.join(line for line in lines if not line.startswith('NAME ')),sep=' ')
  if actual.shape!=expected.shape or actual_names!=list(names):report['failures'].append(dict(case=number,reason='shape or feature names'));save();continue
  current['max_difference']=float(np.max(abs(actual-expected),initial=0))
  if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_difference']))
  if number%20==0:save()
 for name,action in [('density_nan',lambda:SparseRandomProjection(n_components=2,density=np.nan).fit(x)),('names_unfitted',lambda:GaussianRandomProjection().get_feature_names_out()),('names_width',lambda:GaussianRandomProjection(n_components=2).fit(x).get_feature_names_out(['wrong'])),('weights',lambda:Pipeline([('project',GaussianRandomProjection(n_components=2))]).fit_transform(x,project__sample_weight=np.ones(20)))]:
  try:action()
  except (ValueError,TypeError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+name)
 report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(configs)} projection composition configurations, {len(report['failures'])} differences",flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
