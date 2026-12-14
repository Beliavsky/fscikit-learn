"""Raw sklearn CSC comparisons plus exact native CSR adapter equivalence."""
from pathlib import Path
import argparse,collections,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy,scipy.sparse as sp,scipy.linalg._flapack,sklearn
from sklearn.kernel_approximation import RBFSampler,Nystroem,AdditiveChi2Sampler
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
KERNELS=['rbf','linear','polynomial','cosine','laplacian','sigmoid','chi2','additive_chi2']

def fixtures():
 for shape,seed,mode,warm,storage,scaled in itertools.product([(5,1,1),(7,3,5),(4,7,3),(2,129,3)],[0,42,4294967295],range(2),range(2),range(3),range(2)):
  yield dict(kind=0,n=shape[0],p=shape[1],m=3,k=shape[2],seed=seed,mode=mode,warm=warm,storage=storage,scaled=scaled,kernel=1,method=(seed+storage)%2,interval=.4)
 for shape,kernel,seed,mode,warm,storage in itertools.product([(5,1,1),(7,3,3),(5,7,8)],range(1,7),[0,42,4294967295],range(2),range(2),range(3)):
  yield dict(kind=1,n=shape[0],p=shape[1],m=3,k=shape[2],seed=seed,mode=mode,warm=warm,storage=storage,scaled=0,kernel=kernel,method=(seed+storage)%2,interval=.4)
 for shape,storage,interval in itertools.product([(4,1,1),(5,3,2),(3,7,3),(2,129,4)],range(3),[0.,.4,-1.]):
  if interval==-1 and shape[2]>2:continue
  yield dict(kind=2,n=shape[0],p=shape[1],m=3,k=shape[2],seed=42,mode=1,warm=1,storage=storage,scaled=0,kernel=1,method=storage%2,interval=interval)

def encode(a,storage):
 if storage==0:return sp.csc_matrix(a)
 n,p=a.shape;data=[];rows=[];ptr=[0]
 for j in range(p):
  for i in reversed(range(n)):rows.extend([i]*3);data.extend([.25*a[i,j],.75*a[i,j],0.])
  ptr.append(len(data))
 if storage==2:rows.extend([0,0]);data.extend([np.nan,np.nan])
 return sp.csc_matrix((data,rows,ptr),shape=a.shape)

def matrices(c):
 r=np.random.RandomState(819+c['p']);x=r.uniform(.1,.8,size=(c['n'],c['p']));q=r.uniform(.1,.8,size=(c['m'],c['p']))
 x[x<.25]=0;q[q<.25]=0
 return x,q

def request(c,x,q):
 keys=['kind','n','p','m','k','seed','mode','warm','storage','scaled','kernel','method','interval']
 return ' '.join(str(c[key]) for key in keys)+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q]))+'\n'

def sparse_fields(prefix,a):
 return {prefix+'_ptr':(a.indptr+1).reshape(1,-1),prefix+'_cols':(a.indices+1).reshape(1,-1),prefix+'_data':a.data.reshape(1,-1).copy()}

def source(c,x,q,route):
 rng=np.random.RandomState(c['seed']);rng.normal(size=c['warm']);state=c['seed'] if c['mode']==0 else rng
 if c['kind']==0:model=RBFSampler(n_components=c['k'],gamma='scale' if c['scaled'] else .7,random_state=state)
 elif c['kind']==1:model=Nystroem(n_components=c['k'],kernel=KERNELS[c['kernel']-1],gamma=.7,degree=2.5,coef0=1.,random_state=state)
 else:model=AdditiveChi2Sampler(sample_steps=c['k'],sample_interval=None if c['interval']==-1 else c['interval'])
 stages=[]
 for stage in [1,2]:
  a=encode(x if stage==1 else x[::-1].copy(),(c['storage']+stage-1)%3);b=encode(q,(c['storage']+stage)%3)
  if route==0:a=a.tocsr();b=b.tocsr()
  if c['kind']==2:model.sample_steps=c['k']+stage-1
  else:model.n_components=c['k']+stage-1
  with warnings.catch_warnings(),np.errstate(all='ignore'):
   warnings.simplefilter('ignore')
   if (c['method']+stage)%2==0:z=model.fit_transform(a)
   else:model.fit(a);z=model.transform(a)
   query=model.transform(b)
  dense=lambda v:v.toarray() if sp.issparse(v) else np.asarray(v)
  out=dict(train=dense(z),query=dense(query))
  if c['kind']==0:out.update(weights=model.random_weights_.copy(),offset=model.random_offset_.reshape(1,-1).copy(),metadata=np.array([[model.n_features_in_,model.n_components,model._gamma]]))
  elif c['kind']==1:out.update(normalization=model.normalization_.copy(),components=dense(model.components_),indices=(model.component_indices_+1).reshape(1,-1),metadata=np.array([[model.n_features_in_,z.shape[1]]]))
  else:out.update(sparse_fields('train',z));out.update(sparse_fields('query',query));out['metadata']=np.array([[model.n_features_in_,z.shape[1]]])
  probe=copy.deepcopy(rng);out.update(normal=probe.normal(size=4).reshape(1,-1),uniform=probe.uniform(size=4).reshape(1,-1),raw=probe.randint(0,2**32,size=4,dtype=np.uint32).reshape(1,-1))
  stages.append((out,list(model.get_feature_names_out())))
 return stages

def parse(stdout):
 lines=iter(stdout.splitlines());routes=[]
 for route in [0,1]:
  stages=[]
  for stage in [1,2]:
   assert next(lines).split()==['BEGIN',str(route),str(stage)];out={};names=[]
   for line in lines:
    if line.strip()=='END':break
    if line.startswith('NAME '):names.append(line[5:]);continue
    field,m,n=line.split();assert field not in out;out[field]=np.fromstring(next(lines),sep=' ').reshape(int(m),int(n),order='F')
   stages.append((out,names))
  routes.append(stages)
 assert next(lines,None) is None
 return routes

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 root=Path(sklearn.__file__).parent
 paths=[Path(__file__),root/'kernel_approximation.py',root/'utils/validation.py',Path(np._core._multiarray_umath.__file__),Path(np.random.mtrand.__file__),Path(sp._sparsetools.__file__),Path(scipy.linalg._flapack.__file__)]
 inputs={str(p):sha(p) for p in paths};binary=sha(args.executable);requests=hashlib.sha256();global_state=np.random.get_state();diffs=[];groups=pairs=0;cases=[]
 for index,c in enumerate(fixtures()):
  x,q=matrices(c);want=[source(c,x,q,route) for route in [0,1]];wire=request(c,x,q);requests.update(wire.encode())
  p=subprocess.run([str(args.executable)],input=wire,text=True,capture_output=True);assert p.returncode==0,(index,c,p.stdout[-1000:],p.stderr[-2000:]);got=parse(p.stdout)
  for stage in range(2):
   left,names=got[0][stage];right,rightnames=got[1][stage];assert left.keys()==right.keys() and names==rightnames
   for field in left:np.testing.assert_array_equal(left[field],right[field],err_msg=str((index,c,stage,field,'native adapter')));pairs+=1
   sleft,snames=want[0][stage];sright,srnames=want[1][stage];assert sleft.keys()==sright.keys() and snames==srnames
   for field in sleft:np.testing.assert_array_equal(sleft[field],sright[field],err_msg=str((index,c,stage,field,'Source conversion')))
  for route in [0,1]:
   for stage,((native,names),(target,wantnames)) in enumerate(zip(got[route],want[route]),start=1):
    assert native.keys()==target.keys() and names==wantnames,(index,c,route,stage,'fields/names')
    for field,expected in target.items():
     actual=native[field];groups+=1;assert actual.shape==expected.shape,(index,c,field)
     if field in ['indices','normal','uniform','raw'] or field.endswith('_ptr') or field.endswith('_cols'):np.testing.assert_array_equal(actual,expected,err_msg=str((index,c,route,stage,field)))
     else:
      if field=='metadata':np.testing.assert_array_equal(actual[:,:2],expected[:,:2])
      assert np.array_equal(np.isnan(actual),np.isnan(expected)) and np.array_equal(np.isposinf(actual),np.isposinf(expected)) and np.array_equal(np.isneginf(actual),np.isneginf(expected)),(index,c,field,'nonfinite pattern')
      tol=3.e-8 if c['kind']==1 else 3.e-11
      if not np.allclose(actual,expected,rtol=tol,atol=tol,equal_nan=True):
       finite=np.isfinite(expected);error=float(np.max(abs(actual[finite]-expected[finite])/(1+abs(expected[finite])))) if finite.any() else 0.
       diffs.append(dict(index=index,case=c,route=route,stage=stage,field=field,max_scaled_error=error))
  cases.append(c)
  if len(cases)%200==0:print(len(cases),'CSC kernel configurations checked',flush=True)
 assert all(np.array_equal(a,b) for a,b in zip(global_state,np.random.get_state()))
 assert all(sha(path)==h for path,h in inputs.items()) and sha(args.executable)==binary
 assert {(d['index'],d['stage'],d['field']) for d in diffs if d['route']==0}=={(d['index'],d['stage'],d['field']) for d in diffs if d['route']==1}
 report=dict(status='validated_with_recorded_raw_differences' if diffs else 'passed',configurations=len(cases),fitted_stages=4*len(cases),groups=groups,adapter_group_pairs=pairs,exact_native_csr_adapter=True,exact_source_csr_conversion=True,exact_rng=True,global_numpy_rng_preserved=True,sign_or_basis_substitution=False,difference_groups=len(diffs),difference_counts=dict(collections.Counter((str(d['case']['kind'])+':'+d['field']) for d in diffs)),differences=diffs,inputs=inputs,executable_sha256=binary,input_sha256=requests.hexdigest(),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
 args.report.write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k not in ['differences','inputs']})

if __name__=='__main__':main()
