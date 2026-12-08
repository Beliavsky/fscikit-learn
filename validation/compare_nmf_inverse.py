"""Pinned NMF/MiniBatchNMF reconstruction, independent of factor fitting."""
from pathlib import Path
import io,itertools,json,warnings
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.decomposition import NMF,MiniBatchNMF
OUT=Path(__file__).resolve().parents[1]/'validation/results/nmf_inverse'
def oracle():
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 OUT.mkdir(exist_ok=True);entries=[];nans=infs=0
 def emit(s,a):s.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
 for family,rank,scenario in itertools.product(range(2),range(1,18),range(5)):
  if rank<=15 and scenario==4:continue
  k=3;p=5;h=(np.arange(k*p).reshape(k,p)%4).astype(float)
  if rank<=15:
   dims=([2,3]+[1]*(rank-3)+[k] if rank>=3 else [4,k] if rank==2 else [k]);dims=np.array(dims,dtype=int)
   if scenario==2:
    if rank==1:k=0;h=h[:0];dims[0]=0
    else:dims[0]=0
   a=(np.arange(np.prod(dims))%5-2).astype(float)
   if scenario==1:a[:min(3,len(a))]=[np.nan,np.inf,-np.inf][:min(3,len(a))]
   if scenario==3:a[:]=1e308
   a=a.reshape(dims,order='F');payload=a
  else:
   rows=0 if scenario==3 else 4;outer=rows if rank==16 else k;inner=k if rank==16 else rows
   indptr=np.arange(outer+1,dtype=np.int32)*4 if rows else np.zeros(outer+1,dtype=np.int32)
   indices=np.tile([inner-1,0,inner-1,1],outer).astype(np.int32) if rows else np.array([],dtype=np.int32)
   data=np.resize([2.,0.,-1.,3.],len(indices))
   a=[csr_matrix,csc_matrix][rank-16]((data,indices,indptr),shape=(rows,k))
   if scenario==0:a.sum_duplicates();a.sort_indices()
   if scenario==2:a.data[:3]=[np.nan,np.inf,-np.inf]
   if scenario==4:a.data=np.append(a.data,[np.nan,17.]);a.indices=np.append(a.indices,[0,1]).astype(np.int32)
   dims=np.array([rows,k]);payload=None
  model=[NMF,MiniBatchNMF][family]();model.components_=h
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');expected=model.inverse_transform(a)
  nans+=int(np.isnan(expected).sum());infs+=int(np.isinf(expected).sum())
  s=io.StringIO();s.write(f'{family} {rank} {scenario} {k} {p}\n');s.write(' '.join(map(str,dims))+'\n');emit(s,h)
  if payload is not None:emit(s,payload)
  else:
   s.write(str(len(a.data))+'\n');emit(s,a.indptr+1);emit(s,a.indices+1);emit(s,a.data)
  emit(s,expected);entries.append(s.getvalue())
 guards=[]
 for family,cls in enumerate([NMF,MiniBatchNMF]):
  for mode in ['unfitted','width_dense','width_csr','width_csc']:
   model=cls()
   if mode!='unfitted':model.components_=np.ones((3,5))
   x=np.ones((2,2));x=csr_matrix(x) if mode=='width_csr' else csc_matrix(x) if mode=='width_csc' else x
   try:model.inverse_transform(x)
   except (ValueError,AttributeError) as exc:guards.append(dict(family=family,mode=mode,message=str(exc)))
   else:raise AssertionError('Source accepted guard')
 wide=[]
 for family,cls in enumerate([NMF,MiniBatchNMF]):
  model=cls();model.components_=np.ones((1000,2))
  codes=csr_matrix(([3.,7.],([0,1],[0,999])),shape=(100000,1000))
  for storage in ['csr','csc']:
   result=model.inverse_transform(codes if storage=='csr' else codes.tocsc())
   assert result.shape==(100000,2) and np.all(result[0]==3) and np.all(result[1]==7) and np.all(result[2:]==0)
   wide.append(dict(family=family,storage=storage,shape=list(result.shape),sum=float(result.sum()),passed=True))
 (OUT/'reference.txt').write_text(str(len(entries))+'\n'+''.join(entries));summary=dict(wide=wide,configurations=len(entries),accepted=len(entries),rejected=[],guards=guards,nan_values=nans,infinity_values=infs,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
if __name__=='__main__':
 s=oracle();print(s['accepted'],'reconstruction cases;',s['nan_values'],'NaN;',s['infinity_values'],'infinity values')
