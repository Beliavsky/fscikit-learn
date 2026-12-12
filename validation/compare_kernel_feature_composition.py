"""Five sklearn kernel feature maps in direct, sparse and nested compositions."""
from pathlib import Path
import argparse,hashlib,inspect,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,scipy.sparse as sp
import sklearn
from sklearn.kernel_approximation import RBFSampler,Nystroem,AdditiveChi2Sampler,SkewedChi2Sampler,PolynomialCountSketch
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.utils import get_tags
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
dense=lambda x:x.toarray() if sp.issparse(x) else np.asarray(x)

def estimator(model,variant,seed):
 n=5+2*variant
 if model==1:return RBFSampler(n_components=n,random_state=seed,gamma='scale' if variant else .3)
 if model==2:return Nystroem(n_components=n,random_state=seed,kernel='laplacian' if variant else 'rbf',gamma=.7 if variant else .8)
 if model==3:return AdditiveChi2Sampler(sample_steps=2+variant,sample_interval=.3 if variant else None)
 if model==4:return SkewedChi2Sampler(n_components=n,random_state=seed,skewedness=1-.3*variant)
 return PolynomialCountSketch(n_components=n,random_state=seed,gamma=.3,coef0=1,degree=2+variant)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
 args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True);assert sklearn.__version__=='1.6.1'
 objects=[RBFSampler,Nystroem,AdditiveChi2Sampler,SkewedChi2Sampler,PolynomialCountSketch,Pipeline,FeatureUnion,ColumnTransformer,StandardScaler,Ridge,GridSearchCV]
 report=dict(status='running',sklearn=sklearn.__version__,source_hashes={p:sha(p) for p in {inspect.getsourcefile(o) for o in objects}},cases=[],failures=[],source_guards=[])
 def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 x=np.array([[0 if (i+j)%4==0 else abs(np.sin(.31*i*j))+(i+j)%3*.1 for j in range(1,5)] for i in range(1,19)])
 y=x[:,0]-.7*x[:,1]+x[:,3]
 configs=[(kind,model,storage,variant,seed) for kind in range(1,8) for model in range(1,6) for storage in ([0,1] if kind<=6 and model!=4 else [0]) for variant,seed in itertools.product([0,1],[0,42])]
 for number,cfg in enumerate(configs,1):
  kind,modelkind,storage,variant,seed=cfg
  label=f'case_{number:04}';path=out/(label+'_input.txt');path.write_text(' '.join(map(str,cfg))+'\n')
  base=estimator(modelkind,variant,seed);data=sp.csr_matrix(x) if storage else x
  graph=Pipeline([('scale',StandardScaler(with_mean=False)),('project',base)]) if kind in [2,3] else Pipeline([('project',base)])
  names=[];parts=[]
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   if kind==1:
    z=base.fit_transform(data);names=base.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind in [2,3]:
    model=Pipeline([('nested',graph)]) if kind==3 else graph;z=model.fit_transform(data);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind==4:
    model=FeatureUnion([('g',RBFSampler(n_components=2,random_state=seed,gamma=.2)),('p',base)])
    z=model.fit_transform(data);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind==5:
    model=ColumnTransformer([('project',base,[0,2]),('keep','passthrough',[1,3])],sparse_threshold=.8)
    z=model.fit_transform(data);names=model.get_feature_names_out();parts=[np.array([int(sp.issparse(z))]),dense(z)]
   elif kind in [6,7]:
    graph=Pipeline([('project',base),('ridge',Ridge(alpha=.5,solver='lsqr',tol=1e-12))])
    if kind==6:
     graph.fit(data,y);prediction=graph.predict(data);prefix=graph[:1];z=prefix.transform(data);names=prefix.get_feature_names_out();parts=[prediction,np.array([int(sp.issparse(z))]),dense(z)]
    else:
     axis='project__sample_steps' if modelkind==3 else 'project__n_components';values=[1,2] if modelkind==3 else [2,3]
     search=GridSearchCV(graph,{axis:values},cv=3).fit(data,y)
     parts=[search.cv_results_['mean_test_score'],search.cv_results_['std_test_score'],search.cv_results_['rank_test_score'],np.array([search.best_index_,search.best_score_]),search.predict(data)]
  expected=np.concatenate([np.asarray(p).ravel(order='F') for p in parts]);np.savetxt(out/(label+'_source.txt'),expected)
  proc=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True);(out/(label+'_actual.txt')).write_text(proc.stdout+proc.stderr)
  current=dict(case=number,kind=kind,modelkind=modelkind,storage=storage,variant=variant,seed=seed,input_sha256=sha(path),names=list(names),source_warnings=[str(w.message) for w in caught]);report['cases'].append(current)
  if proc.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
  lines=proc.stdout.splitlines();actual_names=[line[5:] for line in lines if line.startswith('NAME ')];actual=np.fromstring(' '.join(line for line in lines if not line.startswith('NAME ')),sep=' ')
  if actual.shape!=expected.shape or actual_names!=list(names):report['failures'].append(dict(case=number,reason='shape or feature names'));save();continue
  current['max_difference']=float(np.max(abs(actual-expected),initial=0))
  if not np.allclose(actual,expected,rtol=2e-9,atol=2e-10,equal_nan=True):report['failures'].append(dict(case=number,reason='numeric mismatch',difference=current['max_difference']))
  if number%20==0:save()
 guards=[('skew_sparse',lambda:SkewedChi2Sampler().fit(sp.csr_matrix(x))),('interval_negative',lambda:AdditiveChi2Sampler(sample_interval=-1).fit(x)),('inverse',lambda:Pipeline([('map',RBFSampler())]).fit(x).inverse_transform(x)),('weights',lambda:Pipeline([('map',RBFSampler())]).fit_transform(x,map__sample_weight=np.ones(18)))]
 for name,action in guards:
  try:action()
  except (ValueError,TypeError,AttributeError) as error:report['source_guards'].append(dict(case=name,exception=type(error).__name__))
  else:raise AssertionError('Source accepted '+name)
 assert not get_tags(Nystroem(kernel='precomputed')).input_tags.pairwise
 report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(configs)} kernel feature composition configurations, {len(report['failures'])} differences",flush=True)
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
