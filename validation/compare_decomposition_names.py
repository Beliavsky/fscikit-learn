"""sklearn 1.6.1 PCA-family feature-name lifecycles."""
from pathlib import Path
import copy,io,itertools,json,warnings
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA,IncrementalPCA,TruncatedSVD
OUT=Path(__file__).resolve().parents[1]/'validation/results/decomposition_names'
INPUTS=['a','beta value','','angle+speed',*[f'long_input_identifier_{i}'for i in range(4,12)]]

def configurations():
 for n,k,s,route,w in itertools.product([8,18],[0,1,3,12],[0,1],range(4),[0,1]):
  if k>min(n,12)or(s and route<2)or(k==0 and route in [1,2])or(route==2 and k>=min(n,12)):continue
  yield 0,k,s,route,w,n,0,n
 for n,k,s,b,mode,w in itertools.product([8,18],[0,1,3,12],[0,1],[4,18],[0,1],[0,1]):
  if(mode and s)or k>min(n,b,12):continue
  yield 1,k,s,0,w,b,mode,n
 for n,k,s,route in itertools.product([8,18],[1,3,12],[0,1],[0,1]):
  if route==1 and k>=min(n,12):continue
  yield 2,k,s,route,0,n,0,n

def estimator(f,k,route,w,b):
 if f==0:return PCA(n_components=k,svd_solver=['full','randomized','arpack','covariance_eigh'][route],whiten=bool(w),random_state=0)
 if f==1:return IncrementalPCA(n_components=k or None,batch_size=b,whiten=bool(w))
 return TruncatedSVD(n_components=k,algorithm=['randomized','arpack'][route],random_state=0)

def oracle():
 assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);entries=[];notes=set()
 for f,k,s,route,w,b,mode,n in configurations():
  x=np.random.RandomState(471+f+n).normal(size=(n,12));data=csr_matrix(x)if s else x;model=estimator(f,k,route,w,b)
  with warnings.catch_warnings(record=True)as caught:
   warnings.simplefilter('always')
   if mode:
    for first in range(0,n,b):model.partial_fit(x[first:first+b])
   else:model.fit(data)
  notes.update(str(v.message)for v in caught);stream=io.StringIO();stream.write(f'{f} {k} {s} {route} {w} {b} {mode} {n}\n');stream.write(' '.join(format(v,'.17g')for v in x.ravel(order='F'))+'\n')
  for name in INPUTS:stream.write(name+'\n')
  def emit(m,names=None):
   result=m.get_feature_names_out(names);stream.write(str(len(result))+'\n')
   for v in result:stream.write(v+'\n')
  emit(model);emit(model,INPUTS);model.n_components=1;emit(model);owned=copy.deepcopy(model)
  model.fit(data[:,:5]);emit(owned);emit(owned,INPUTS);emit(model,INPUTS[:5]);entries.append(stream.getvalue())
 guards=[]
 for f,cls in enumerate([PCA,IncrementalPCA,TruncatedSVD]):
  for mode in ['unfitted','width']:
   m=cls()
   if mode=='width':m.fit(x)
   try:m.get_feature_names_out(['bad']if mode=='width'else None)
   except(ValueError,AttributeError)as exc:guards.append(dict(family=f,mode=mode,error=type(exc).__name__,message=str(exc)))
   else:raise AssertionError('Source guard accepted')
 (OUT/'reference.txt').write_text(str(len(entries))+'\n'+''.join(entries));summary=dict(configurations=len(entries),accepted=len(entries),rejected=[],guards=guards,warnings=sorted(notes),versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

if __name__=='__main__':print(oracle()['accepted'],'PCA-family name lifecycles')
