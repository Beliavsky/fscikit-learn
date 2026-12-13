"""Raw sklearn array-initialized spectral clustering, including SVD sign limits."""
from pathlib import Path
import argparse,itertools,json,os,subprocess,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.sparse import csr_matrix,csc_matrix,issparse
import sklearn
from sklearn.cluster._bicluster import _scale_normalize
from compare_bicluster import canonical,normalize_info
from compare_bicluster_sparse import SourceCo,SourceBi,constant_embedding_certificate

def fixtures():
 for shape,storage,solver,mini,seed,style in itertools.product([(31,23),(23,31)],range(3),['randomized','arpack'],[False,True],[0,7],[0,1]):
  for kind,k,method in [(0,2,'scale'),(0,3,'scale'),(1,3,'scale'),(1,3,'bistochastic')]+([(1,3,'log')] if storage==2 else []):
   yield dict(n=shape[0],p=shape[1],storage=storage,solver=solver,mini=mini,seed=seed,svd_seed=19+seed,style=style,kind=kind,kr=k,kc=k,method=method,components=3,best=1,ncv=-1,n_init=1 if seed==0 else 5)
 for shape,storage,solver,mini,kind,style in itertools.product([(31,23),(23,31)],range(3),['randomized','arpack'],[False,True],[0,1],range(2,6)):
  yield dict(n=shape[0],p=shape[1],storage=storage,solver=solver,mini=mini,seed=0,svd_seed=19,style=style,kind=kind,kr=3,kc=2 if style==5 else 3,method='scale',components=3,best=2 if style==4 and kind==1 else 1,ncv=-1,n_init=3)

def inputs(c):
 n,p=c['n'],c['p'];rng=np.random.RandomState(917+n+p)
 rows=rng.permutation(np.arange(n)%3);cols=rng.permutation(np.arange(p)%3)
 levels=rng.uniform(2,8,(3,3))+15*np.eye(3);x=levels[rows[:,None],cols]+rng.uniform(.1,.8,(n,p))
 x[rng.uniform(size=x.shape)<.18]=0
 matrix=(csr_matrix if c['storage']!=1 else csc_matrix)(x)
 width=int(np.ceil(np.log2(c['kr']))) if c['kind']==0 else 1
 centers=np.zeros((c['kr'],width));centers[:,0]=np.linspace(-.2,.2,c['kr'])
 if c['style']==1:
  centers[:,0]=np.linspace(-.17,.31,c['kr'])
  if width>1:centers[:,1]=np.linspace(.01,.07,c['kr'])
 if c['style']==2:centers=centers[:-1]
 if c['style']==3:centers[0,0]=np.nan
 if c['style']==4 and c['kind']==0:centers=np.column_stack([centers,np.zeros(c['kr'])])
 return matrix,x,centers

def model(c,centers,co=SourceCo,bi=SourceBi):
 kwargs=dict(n_init=c['n_init'],random_state=c['seed'],mini_batch=c['mini'],init=centers.copy(),svd_method=c['solver'],n_svd_vecs=None)
 return co(n_clusters=c['kr'],**kwargs) if c['kind']==0 else bi(n_clusters=(c['kr'],c['kc']),method=c['method'],n_components=c['components'],n_best=c['best'],**kwargs)

def expectation(m,c,matrix,x,tail,align=True):
 signs=np.ones(m.right.shape[1])
 if align and c['solver']=='arpack':signs=np.sign(m.right[np.argmax(abs(m.right),axis=0),np.arange(m.right.shape[1])])
 left=m.left*signs;right=m.right*signs;n,p=c['n'],c['p'];blocks=c['kr'] if c['kind']==0 else c['kr']*c['kc']
 d=dict(row_labels=m.row_labels_,column_labels=m.column_labels_,rows=m.rows_,columns=m.columns_,copied_rows=m.biclusters_[0],copied_columns=m.biclusters_[1],normalized=m.normalized.toarray() if issparse(m.normalized) else m.normalized,left=left,right=right,singular=m.spectrum,normalization=normalize_info(x,c['method']) if c['storage']==2 else [1,1],meta=[n,p,blocks],rng_tail=tail)
 if c['kind']==0:
  _,rs,cs=_scale_normalize(m.fit_input);d.update(row_scale=rs,column_scale=cs,embedding=np.vstack([left*rs[:,None],right*cs[:,None]]),cost=[m.last_cost])
 else:
  li,ri=m.chosen;d.update(left_errors=m.piece_errors[0],right_errors=m.piece_errors[1],best_left=li,best_right=ri,row_projection=x@right[:,ri],column_projection=x.T@left[:,li])
 for i in range(blocks):
  ri,ci=m.get_indices(i);block=m.get_submatrix(i,matrix if c['storage']!=2 else x)
  d.update({f'block{i}_rows':ri+1,f'block{i}_columns':ci+1,f'block{i}_shape':m.get_shape(i),f'block{i}_data':block.toarray() if issparse(block) else block})
 return canonical(d,c['kind'],c['kr'],c['kc'],n,p),signs

def compare(actual,expected):
 differences=[];maximum=0.
 assert actual.keys()==expected.keys()
 for name,w in expected.items():
  got=actual[name].ravel(order='F');want=np.asarray(w).ravel(order='F')
  discrete=name in ['row_labels','column_labels','rows','columns','copied_rows','copied_columns','meta','normalization','best_left','best_right','rng_tail'] or name.endswith(('_rows','_columns','_shape'))
  tol=0 if discrete else 3.e-8
  if got.shape!=want.shape or not np.allclose(got,want,rtol=tol,atol=tol):differences.append(name)
  if got.shape==want.shape:maximum=max(maximum,float(np.max(abs(got-want),initial=0.)))
 return differences,maximum

def certify_basis_replay(c,actual,expected,differences,matrix,x,centers,prefix,source_signs):
 # Fixed numerical centers depend on the SVD coordinate system. Keep the raw
 # Source failures, and separately verify Source centroid logic on an equally
 # valid native basis. This is qualified numerical evidence, not direct parity.
 if c['solver']!='arpack':return None
 stages={'normalized','singular','left','right','normalization','meta','rng_tail','row_scale','column_scale'}
 if stages.intersection(differences):return None
 n,p=c['n'],c['p'];left=actual['left'].reshape((n,-1),order='F');right=actual['right'].reshape((p,-1),order='F')
 z=actual['normalized'].reshape((n,p),order='F');retained=actual['singular'][-left.shape[1]:]
 residual=max(float(np.max(abs(z@right-left*retained))),float(np.max(abs(z.T@left-right*retained))))
 orthogonality=max(float(np.max(abs(left.T@left-np.eye(left.shape[1])))),float(np.max(abs(right.T@right-np.eye(right.shape[1])))))
 if max(residual,orthogonality)>3.e-8:return None
 class Replay:
  def _svd(self,array,n_components,n_discard):
   super()._svd(array,n_components,n_discard)
   self.left=left.copy();self.right=right.copy()
   return self.left,self.right
 class ReplayCo(Replay,SourceCo):pass
 class ReplayBi(Replay,SourceBi):pass
 replay=model(c,centers,co=ReplayCo,bi=ReplayBi);np.random.seed(c['svd_seed'])
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');replay.fit(x if c['storage']==2 else matrix)
 tail=np.random.random(4);replayed,_=expectation(replay,c,matrix,x,tail,align=False)
 failed,maximum=compare(actual,replayed)
 replay_path=prefix.with_suffix('.basis_replay.json')
 replay_path.write_text(json.dumps(dict(expected={k:np.asarray(v).tolist() for k,v in replayed.items()},failures=failed,maximum_absolute_error=maximum,residual=residual,orthogonality=orthogonality),indent=2))
 if failed:return None
 return dict(kind='svd_sign_basis_replay',source_signs=source_signs.tolist(),residual=residual,orthogonality=orthogonality,bound=3.e-8,replay_maximum_absolute_error=maximum,replay_path=str(replay_path),replay_failures=[])

def run(executable,destination):
 assert sklearn.__version__=='1.6.1'
 destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
 report=dict(status='running',configurations=0,groups=0,maximum_absolute_error=0.,rejections=[],strict_failures=[],certificates=[],failures=[])
 def save():destination.write_text(json.dumps(report,indent=2)+'\n')
 save()
 for number,c in enumerate(fixtures()):
  matrix,x,centers=inputs(c);n,p=c['n'],c['p']
  prefix=destination.parent/(destination.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
  header=[c['kind'],n,p,c['kr'],c['kc'],c['components'],c['best'],c['n_init'],c['seed'],c['mini'],c['ncv'],c['svd_seed'],c['storage'],len(matrix.data),*centers.shape]
  inp.write_text(' '.join(map(str,header))+'\n'+c['method']+' k-means++ '+c['solver']+'\n'+' '.join(map(str,matrix.indptr+1))+'\n'+' '.join(map(str,matrix.indices+1))+'\n'+' '.join(format(v,'.17g') for v in matrix.data)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in centers)+'\n')
  m=model(c,centers);np.random.seed(c['svd_seed']);source_error=None
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning)
   try:m.fit(x if c['storage']==2 else matrix);tail=np.random.random(4)
   except ValueError as error:source_error=str(error)
  proc=subprocess.run([str(executable),str(inp),str(out)],capture_output=True,text=True);prefix.with_suffix('.stderr').write_text(proc.stdout+proc.stderr)
  if source_error is not None:
   assert proc.returncode and 'SIGFPE' not in proc.stderr and 'Fortran runtime error' not in proc.stderr,(number,c,source_error,proc.stdout,proc.stderr)
   diagnostic=proc.stdout+proc.stderr
   assert ('initial center shape mismatch' in diagnostic or 'initial centers must be finite' in diagnostic or 'X contains NaN or infinity' in diagnostic),(number,c,diagnostic)
   prefix.with_suffix('.expected.json').write_text(json.dumps(dict(rejection=source_error)))
   report['rejections'].append(dict(case=number,config=c,source=source_error));report['configurations']+=1;save();continue
  assert proc.returncode==0,(number,c,proc.stdout,proc.stderr)
  actual={name:np.array(values,dtype=float) for name,*values in [line.split() for line in out.read_text().splitlines()]}
  actual=canonical(actual,c['kind'],c['kr'],c['kc'],n,p)
  expected,signs=expectation(m,c,matrix,x,tail)
  prefix.with_suffix('.expected.json').write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}))
  differences,maximum=compare(actual,expected)
  certificate=constant_embedding_certificate(c,x,actual,expected,differences) if c['solver']=='arpack' else None
  if differences and certificate is None:
   certificate=certify_basis_replay(c,actual,expected,differences,matrix,x,centers,prefix,signs)
  if certificate:report['certificates'].append(dict(case=number,config=c,strict_partition_match=not differences,**certificate))
  detail=dict(case=number,config=c,fields=differences,source_signs=signs.tolist(),maximum_absolute_error=maximum)
  if differences:
   report['strict_failures'].append(detail)
   if certificate is None:report['failures'].append(detail)
  report['groups']+=len(expected);report['maximum_absolute_error']=max(report['maximum_absolute_error'],maximum);report['configurations']+=1;save()
 report['status']='validated_with_svd_basis_certificates' if not report['failures'] else 'failed';save()
 print(json.dumps({k:v for k,v in report.items() if k not in ['failures','strict_failures','certificates','rejections']}),flush=True)
 assert not report['failures'],report['failures'][:3]

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();run(a.executable,a.report)
