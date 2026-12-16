"""Retained sparse-feature and composition Isomap fixtures from prior checked audits."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.manifold import Isomap
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sparse-executable',type=Path,required=True);ap.add_argument('--composition-executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 frozen={str(p):sha(p) for p in [a.sparse_executable,a.composition_executable,Path(__file__)]};records=[]
 def check(exe,k,parts,label):
  want=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);run=subprocess.run([exe,str(k)],capture_output=True,text=True);assert run.returncode==0,run.stderr
  got=np.fromstring(run.stdout,sep=' ');assert got.shape==want.shape and np.allclose(got,want,rtol=2e-7,atol=2e-8),(label,k,float(np.max(abs(got-want))) if got.shape==want.shape else 'shape')
  records.append(dict(family=label,case=k,values=len(got),max_error=float(np.max(abs(got-want)))))
 x=np.zeros((23,17))
 for j in range(1,18):
  for i in range(1,24):
   if (i+3*j)%5==0 or (2*i+j)%7==0:x[i-1,j-1]=np.sin(.17*i*j)+.031*i
 metrics=['euclidean','l2','manhattan','cityblock','l1','cosine','minkowski','minkowski']
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for k in range(1,65):
   m=(k-1)%8;radius=((k-1)//8)%2;layout=((k-1)//16)%2;query=((k-1)//32)%2
   values=x.copy()
   if m==5 and radius:values[0]=0
   q=values[2:8].copy();q[:,1]+=.07
   if m==5 and radius:q[0]=0
   sx=csr_matrix(values);sq=csr_matrix(q)
   if layout:
    for i in range(23):
     lo,hi=sx.indptr[i:i+2];sx.indices[lo:hi]=sx.indices[lo:hi][::-1];sx.data[lo:hi]=sx.data[lo:hi][::-1]
    sx.has_sorted_indices=False
   r=2.1 if m==5 else 8.3 if m in [2,3,4,6] else 3.7
   model=Isomap(n_neighbors=None if radius else 4,radius=r if radius else None,n_components=2,eigen_solver='dense',metric=metrics[m],p=1 if m==6 else 2,path_method='D' if layout else 'auto')
   z=model.fit_transform(sx);projected=model.transform(q if query else sq)
   check(a.sparse_executable,k,[model.dist_matrix_,z,projected,[model.reconstruction_error()]],'sparse_features')
  t=np.arange(1,26);x=np.column_stack([.13*t,np.sin(.31*t),np.cos(.17*t)]);y=1+2*x[:,0]-x[:,1];q=x[1:9]+.01
  for k in range(1,9):
   base=Isomap(n_neighbors=3+2*(k%2),n_components=1+(k//2)%2,eigen_solver='dense',metric='minkowski' if k<=4 else 'euclidean',p=1 if k<=4 else 2,path_method='FW' if k%2==0 else 'D')
   graph=Pipeline([('map',base),('ridge',Ridge(alpha=.3))]).fit(x,y);parts=[graph[:1].transform(q),graph.predict(q)]
   union=FeatureUnion([('map',base),('raw','passthrough')]).fit(x,y);parts.append(union.transform(q))
   columns=ColumnTransformer([('map',base,[2,0])]).fit(x,y);parts.append(columns.transform(q))
   search=GridSearchCV(graph,{'map__n_neighbors':[3,5]},cv=3,scoring='neg_mean_squared_error').fit(x,y);parts.extend([search.cv_results_['mean_test_score'],search.predict(q)])
   check(a.composition_executable,k,parts,'compositions')
 assert all(sha(p)==h for p,h in frozen.items())
 a.report.write_text(json.dumps(dict(status='passed',configurations=len(records),groups=sum(r['values'] for r in records),records=records,inputs=frozen),indent=2)+'\n')
 print('Retained Isomap:',len(records),'fixtures PASS',flush=True)
if __name__=='__main__':main()
