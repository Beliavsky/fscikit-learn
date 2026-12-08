"""Vector/matrix cross-decomposition and weighted R2 against sklearn 1.6.1."""
from pathlib import Path
import hashlib,io,itertools,json,os,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from sklearn.cross_decomposition import PLSRegression,PLSCanonical,CCA,PLSSVD
OUT=Path(__file__).resolve().parents[1]/'validation/results/cross_vector'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for family,(rank,outputs),scale,k,workflow,seed in itertools.product(range(4),[(1,1),(2,1),(2,3)],range(2),[1,2,4],range(2),[3,17]):
  for algorithm in ([0,1] if family==1 else [0]):specs.append((family,k,scale,algorithm,rank,outputs,workflow,seed,(family+k+scale+workflow+seed)%4))
 accepted=[];rejected=[];notes=set()
 for number,spec in enumerate(specs,1):
  family,k,scale,algorithm,rank,outputs,workflow,seed,weight_mode=spec;rng=np.random.RandomState(seed+37117)
  x=rng.normal(size=(32,4));coef=rng.normal(size=(4,outputs));y=2+x@coef+.3*rng.normal(size=(32,outputs));q=rng.normal(size=(7,4))
  w=np.resize([1.,.3,2.,0.],7)
  if weight_mode==2:w[1]*=-.2
  if weight_mode==3:w=-w
  if weight_mode==0:w[:]=1
  options=dict(n_components=k,scale=bool(scale))
  if family!=3:options.update(tol=1e-10,max_iter=2000)
  if family==1:options['algorithm']='svd' if algorithm else 'nipals'
  model=[PLSRegression,PLSCanonical,CCA,PLSSVD][family](**options);truth=y[:,0] if rank==1 else y;error=None;response=io.StringIO()
  def emit(a,stream=response):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):response.write(str(np.size(a))+'\n');emit(a)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:
    if workflow:xt,yt=model.fit_transform(x,truth)
    else:model.fit(x,truth);xt,yt=model.transform(x,truth)
   except (ValueError,TypeError,np.linalg.LinAlgError) as e:error=type(e).__name__+': '+str(e)
   if error is None:
    query_y=y[:7,0] if outputs==1 else y[:7];z,b=model.transform(q,query_y)
    for value in [xt,yt,z,b,model.x_weights_,model.y_weights_]:check(value)
    check(model.x_weights_ if family==3 else model.x_rotations_);check(model.y_weights_ if family==3 else model.y_rotations_)
    check([model.n_features_in_,outputs,rank])
    if family!=3:
     check(model.coef_);check(model.intercept_);check(model.n_iter_);check(model.predict(q))
     score_y=y[:7,0] if rank==1 else y[:7]
     check([model.score(q,score_y),model.score(q,score_y,sample_weight=w)])
     if outputs==1:
      check(model.predict(q));check([model.score(q,y[:7],sample_weight=w),model.score(q,y[:7,0],sample_weight=w)])
     xi,yi=model.inverse_transform(z,b);check(xi);check(yi)
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  entry=io.StringIO();entry.write(' '.join(map(str,[*spec,int(error is None)]))+'\n')
  for a in [x,y,q,w]:emit(a,entry)
  if error is None:entry.write(response.getvalue());accepted.append(entry.getvalue())
  else:
   p=OUT/f'rejected_{number}.txt';p.write_text('1\n'+entry.getvalue());rejected.append(dict(case=number,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),message=error))
 (OUT/'reference.txt').write_text(str(len(accepted))+'\n'+''.join(accepted));s=dict(configurations=len(specs),accepted=len(accepted),rejected=rejected,warnings=sorted(notes),versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(s,indent=2)+'\n');return s
if __name__=='__main__':
 OUT.mkdir(exist_ok=True);s=oracle();print('cross vector oracle complete',s['configurations'],s['accepted'],len(s['rejected']))
