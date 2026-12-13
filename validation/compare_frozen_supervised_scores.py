"""Readonly FrozenEstimator dense/CSR score contracts vs sklearn 1.6.1."""
from pathlib import Path
import argparse,inspect,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from scipy import sparse
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,TweedieRegressor
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,BaggingRegressor
from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
from sklearn.metrics import accuracy_score,r2_score

def main():
 p=argparse.ArgumentParser();p.add_argument('--driver',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
 assert sklearn.__version__=='1.6.1' and not sklearn.get_config()['enable_metadata_routing']
 a.output_dir.mkdir(parents=True,exist_ok=True)
 rng=np.random.RandomState(712);x=rng.normal(size=(30,3));q=rng.normal(size=(7,3))
 yt=np.column_stack([3*x[:,1]-x[:,2],x[:,0]+2*x[:,2]]);qt=np.column_stack([3*q[:,1]-q[:,2],q[:,0]+2*q[:,2]])
 w=1+np.arange(30)%7*.2;sw=1+np.arange(7)%4*.3
 classes=[Ridge,DecisionTreeRegressor,RandomForestRegressor,BaggingRegressor,KNeighborsRegressor,TweedieRegressor,DecisionTreeClassifier,RandomForestClassifier,KNeighborsClassifier]
 report=dict(status='running',cases=[],source_inputs={})
 for obj in [*classes,FrozenEstimator,Pipeline,StandardScaler,accuracy_score,r2_score]:
  f=inspect.getsourcefile(obj);report['source_inputs'][f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
 def save():(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save();maximum=0.
 for k,cls in enumerate(classes,1):
  for outputs in ([1] if k==6 else [1,2]):
   for column in ([0,1] if outputs==1 else [1]):
    for role in range(4):
     for dtype in [0,1]:
      for domain in ([0,1,2] if k>=7 else [0]):
       name=f'k{k}_outputs{outputs}_column{column}_role{role}_dtype{dtype}_domain{domain}';folder=a.output_dir/name;folder.mkdir(exist_ok=True)
       y=yt[:,:outputs].copy();truth=qt[:,:outputs].copy()
       if k==6:y=np.exp(.3*x[:,0:1]-.1*x[:,1:2])+.2;truth=np.exp(.3*q[:,0:1]-.1*q[:,1:2])+.2
       if k>=7:
        y=(y>0).astype(int);truth=(truth>0).astype(int)
        if domain==1:y+=2;truth+=2
        if domain==2:y=2*y-1;truth=2*truth-1
       if dtype==1:truth=np.rint(truth).astype(int)
       if k==1:base=cls(alpha=.5,solver='lsqr',tol=1e-12)
       elif k in [2,7]:base=cls(max_depth=4,random_state=7)
       elif k in [3,8]:base=cls(n_estimators=3,max_depth=4,random_state=7)
       elif k==4:base=cls(n_estimators=3,random_state=7)
       elif k in [5,9]:base=cls(n_neighbors=3,algorithm='brute')
       else:base=cls(power=1,alpha=.1,link='log',tol=1e-10,max_iter=1000)
       train=x;scale=StandardScaler(with_mean=False)
       if role>=2:train=scale.fit_transform(x)
       target=y[:,0] if outputs==1 and (column==0 or k==6) else y
       with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        base.fit(train,target,**({'sample_weight':np.ones(30) if role==2 else w} if k not in [5,9] else {}))
        if role==0:wrapped=FrozenEstimator(base)
        elif role==1:wrapped=FrozenEstimator(FrozenEstimator(FrozenEstimator(base)))
        else:
         pipe=Pipeline([('scale',scale),('est',base if role==2 else FrozenEstimator(base))]);pipe.fit(x,target)
         wrapped=FrozenEstimator(pipe)
       actual_truth=truth[:,0] if outputs==1 and column==0 else truth
       prediction=wrapped.predict(q);expected=dict(predict=np.asarray(prediction).reshape(7,outputs).ravel(order='F'),shape=np.array([7,outputs]))
       rejected=None
       for method in range(4):
        design=q if method<2 else sparse.csr_matrix(q)
        try:
         with warnings.catch_warnings():
          warnings.simplefilter('ignore');score=wrapped.score(design,actual_truth,**({'sample_weight':sw} if method%2 else {}))
        except (TypeError,ValueError) as error:
         assert k==6 and column==1,(name,error)
         rejected=str(error);break
        expected['score'+str(method)]=np.array([score]);expected['mutable_score'+str(method)]=np.array([score])
       expected['after']=wrapped.predict(sparse.csr_matrix(q)).reshape(7,outputs).ravel(order='F')
       expected['again']=np.asarray(prediction).reshape(7,outputs).ravel(order='F')
       (folder/'expected.json').write_text(json.dumps({key:np.asarray(val).tolist() for key,val in expected.items()},indent=2)+'\n')
       data=folder/'input.txt';data.write_text(f'30 7 3 {k} {outputs} {role} {column} {dtype}\n'+'\n'.join(' '.join(map(str,[*x[i],*y[i],w[i]])) for i in range(30))+'\n'+'\n'.join(' '.join(map(str,[*q[i],*truth[i],sw[i]])) for i in range(7))+'\n')
       out=folder/'native.txt';proc=subprocess.run([str(a.driver),str(data),str(out)],capture_output=True,text=True)
       (folder/'native.log').write_text(proc.stdout+proc.stderr)
       if rejected is not None:
        assert proc.returncode!=0 and 'one-dimensional target' in proc.stdout+proc.stderr,(name,proc.stdout,proc.stderr)
        assert 'SIGFPE' not in proc.stdout+proc.stderr and 'Fortran runtime error' not in proc.stdout+proc.stderr
        report['cases'].append(dict(name=name,expected_rejection=True,source_error=rejected));save();continue
       assert proc.returncode==0,(name,proc.stderr)
       actual={z[0]:np.array(z[1:],float) for z in (line.split() for line in out.read_text().splitlines())};assert actual.keys()==expected.keys(),name
       errors={}
       for key,val in expected.items():
        val=np.asarray(val);np.testing.assert_allclose(actual[key],val,rtol=2e-8,atol=2e-9,equal_nan=True,err_msg=name+' '+key)
        finite=np.isfinite(val);errors[key]=float(np.max(np.abs(actual[key][finite]-val[finite]),initial=0));maximum=max(maximum,errors[key])
       np.testing.assert_array_equal(actual['predict'],actual['again'])
       report['cases'].append(dict(name=name,maximum_errors=errors));save()
 guards={}
 def reject(name,call):
  try:call()
  except (ValueError,TypeError) as error:guards[name]=str(error)
  else:raise AssertionError(name+' unexpectedly accepted')
 labels=np.column_stack([yt[:,0]>0,yt[:,1]>0]).astype(int)
 model=FrozenEstimator(DecisionTreeClassifier(max_depth=4,random_state=7).fit(x,labels))
 reject('continuous',lambda:model.score(sparse.csr_matrix(x),labels.astype(float)+.25))
 reject('length',lambda:model.score(sparse.csr_matrix(x),labels[:-1]))
 reject('weights',lambda:model.score(sparse.csr_matrix(x),labels,sample_weight=w[:-1]))
 labels[:,1]*=2
 multi=FrozenEstimator(DecisionTreeClassifier(max_depth=4,random_state=7).fit(x,labels))
 reject('multiclass',lambda:multi.score(x,labels))
 centered=FrozenEstimator(Pipeline([('scale',StandardScaler()),('reg',Ridge())]).fit(x,yt))
 reject('center',lambda:centered.score(sparse.csr_matrix(x),yt))
 report['source_guards']=guards
 report.update(status='passed',case_count=len(report['cases']),maximum_absolute_error=maximum);save()
 print(f'{len(report["cases"])} frozen supervised dense/CSR score cases PASS; max error {maximum:.3g}')
if __name__=='__main__':main()
