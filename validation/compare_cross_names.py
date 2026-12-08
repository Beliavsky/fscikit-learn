"""Pinned cross-decomposition output names and fitted-state lifecycle oracle."""
from pathlib import Path
import copy,io,itertools,json,os,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from sklearn.cross_decomposition import PLSRegression,PLSCanonical,CCA,PLSSVD
OUT=Path(__file__).resolve().parents[1]/'validation/results/cross_names'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);entries=[];notes=set();models=[PLSRegression,PLSCanonical,CCA,PLSSVD]
 for family,k,scale,constant in itertools.product(range(4),[1,3,10],range(2),range(2)):
  if family==3 and constant:continue # retained native PLSSVD rank restriction
  for rank in ([1,2] if family==0 else [2]):
   rng=np.random.RandomState(9143+family);x=rng.normal(size=(32,14));y=rng.normal(size=(32,1 if rank==1 else 12))
   if constant:y[:]=4
   options=dict(n_components=k,scale=bool(scale))
   if family!=3:options.update(max_iter=1000,tol=1e-9)
   model=models[family](**options);truth=y[:,0] if rank==1 else y
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');model.fit(x,truth)
   notes.update(str(w.message) for w in caught)
   stream=io.StringIO();stream.write(f'{family} {k} {scale} {rank} {y.shape[1]} {constant}\n')
   for a in [x,y]:stream.write(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n')
   def names(m):
    plain=m.get_feature_names_out();named=m.get_feature_names_out([f'column_{i}' for i in range(m.n_features_in_)])
    assert np.array_equal(plain,named)
    stream.write(str(len(plain))+'\n'+' '.join(plain)+'\n')
   names(model);model.n_components=1;names(model);owned=copy.deepcopy(model)
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always');model.fit(x[:,:5],y[:,:1].ravel())
   notes.update(str(w.message) for w in caught);names(owned);names(model)
   entries.append(stream.getvalue())
 (OUT/'reference.txt').write_text(str(len(entries))+'\n'+''.join(entries))
 guards=[]
 for family,cls in enumerate(models):
  for mode in ['unfitted','width']:
   model=cls(n_components=1)
   if mode=='width':model.fit(x,y[:,0])
   try:model.get_feature_names_out(['only_one'] if mode=='width' else None)
   except (ValueError,AttributeError) as exc:guards.append(dict(family=family,mode=mode,error=type(exc).__name__,message=str(exc)))
   else:raise AssertionError('Source naming guard accepted')
 summary=dict(guards=guards,configurations=len(entries),accepted=len(entries),rejected=[],warnings=sorted(notes),versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
if __name__=='__main__':print(oracle()['accepted'],'Source naming lifecycles')
