"""Functional spectral embedding: direct coordinates and explicit eigenspace certificates."""
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
from pathlib import Path
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix,csgraph
from sklearn.manifold import spectral_embedding
from sklearn.utils.validation import check_symmetric
import sklearn.manifold._spectral_embedding as source

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__),Path(source.__file__)]}
 cases=[];errors=[];lines=[];total=0;warns=0
 def case(x,count,norm,drop,seed,label):
  nonlocal total,warns
  total+=1;sparse=isinstance(x,csr_matrix);n,p=x.shape
  data=[f'{int(sparse)} {n} {p} {x.nnz if sparse else 0} {count} {int(norm)} {int(drop)}']
  if sparse:data+=[' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(map(str,x.data))]
  else:data+=[' '.join(map(str,row)) for row in x]
  context=(total,seed,label,n,p,count,norm,drop,sparse)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:z=spectral_embedding(x,n_components=count,norm_laplacian=norm,drop_first=drop,random_state=seed)
   except (ValueError,TypeError) as e:errors.append((context,data,str(e)));warns+=len(caught);return
   adj=check_symmetric(x.toarray() if sparse else x)
   lap,dd=csgraph.laplacian(adj,normed=norm,return_diag=True)
   if norm:np.fill_diagonal(lap,1)
  warns+=len(caught);cases.append((context,z,lap,dd));lines.extend(data)
 for seed in [0,7,42]:
  rng=np.random.default_rng(seed)
  for n in [1,2,7,15]:
   for label in ['complete','path','disconnected','zeros','asymmetric','loops','signed']:
    x=rng.uniform(.1,1,(n,n));x=(x+x.T)/2;np.fill_diagonal(x,0)
    if label=='path':x[:]=0;np.fill_diagonal(x[1:],.7);np.fill_diagonal(x[:,1:],.7)
    if label=='disconnected':x[:n//2,n//2:]=0;x[n//2:,:n//2]=0
    if label=='zeros':x[:]=0
    if label=='asymmetric':x[0,:]+=.2
    if label=='loops':np.fill_diagonal(x,1e8)
    if label=='signed':x*=.01;x[0,:]*=-1;x[:,0]*=-1
    for count in [1,2,8]:
     for norm in [False,True]:
      for drop in [False,True]:
       for data in [x,csr_matrix(x)]:case(data,count,norm,drop,seed,label)
 x=np.eye(4)
 for count in [0,-1]:case(x,count,True,True,0,'bad_count')
 case(np.zeros((3,4)),1,True,True,0,'nonsquare')
 payload='\n'.join(lines)+'\n';p=subprocess.run([str(a.exe.resolve())],input=payload,text=True,capture_output=True,timeout=240)
 assert p.returncode==0,(p.stdout[-3000:],p.stderr)
 rows=iter(p.stdout.splitlines());strict=sign=rotated=0;max_coordinate=0.;max_residual=0.;max_orthogonal=0.;max_spectrum=0.;values=0;basis_gaps=[]
 for context,want,lap,dd in cases:
  n,k=map(int,next(rows).split());got=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)]).reshape(n,k)
  assert got.shape==want.shape,(context,got.shape,want.shape)
  values+=got.size
  if k==0:strict+=1;continue
  scale=dd if context[6] else np.ones(n)
  w=want*scale[:,None];v=got*scale[:,None]
  expected=np.sum(w*(lap@w),axis=0)/np.sum(w*w,axis=0)
  actual=np.sum(v*(lap@v),axis=0)/np.sum(v*v,axis=0)
  np.testing.assert_allclose(actual,expected,rtol=3e-8,atol=3e-9,err_msg=str(context))
  residual=float(np.linalg.norm(lap@v-v*actual,ord=2)/(1+np.linalg.norm(lap,ord=2)))
  orthogonal=float(np.linalg.norm(v.T@v-np.eye(k),ord=2))
  assert residual<3e-8 and orthogonal<3e-8,(context,residual,orthogonal)
  max_residual=max(max_residual,residual);max_orthogonal=max(max_orthogonal,orthogonal);max_spectrum=max(max_spectrum,float(np.max(abs(actual-expected))))
  if np.allclose(got,want,rtol=3e-8,atol=3e-9):strict+=1;max_coordinate=max(max_coordinate,float(np.max(abs(got-want))));continue
  signs=np.where(np.sum(v*w,axis=0)<0,-1,1)
  if np.allclose(got*signs,want,rtol=3e-8,atol=3e-9):sign+=1;continue
  rotated+=1;basis_gaps.append(dict(context=context,max_coordinate_gap=float(np.max(abs(got-want))),projector_gap=float(np.linalg.norm(v@v.T-w@w.T,ord=2))))
 assert next(rows,None) is None
 for context,data,error in errors:
  p=subprocess.run([str(a.exe.resolve())],input='\n'.join(data)+'\n',capture_output=True,text=True,timeout=30)
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'Fortran runtime error' not in p.stderr,(context,error,p.stdout,p.stderr)
 assert all(sha(p)==v for p,v in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=total,accepted=len(cases),source_rejections=len(errors),coordinate_matches=strict,sign_adapted=sign,certified_basis_differences=rotated,basis_gaps=basis_gaps,values_checked=values,max_coordinate_error=max_coordinate,max_residual=max_residual,max_orthogonality_error=max_orthogonal,max_source_eigenvalue_error=max_spectrum,warning_count=warns,inputs_sha256=frozen,input_sha256=hashlib.sha256(payload.encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs_sha256','basis_gaps']}))
if __name__=='__main__':main()
