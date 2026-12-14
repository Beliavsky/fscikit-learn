"""Raw randomized SVD outputs against unmodified sklearn, with an explicit LAPACK driver, without sign/basis repair."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd
from compare_randomized_svd_public import fixtures,payload
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--driver',choices=['gesdd','gesvd'],required=True);a=ap.parse_args()
 differences=[];groups=0;errors={};count=0;requests=hashlib.sha256()
 for index,(c,x) in enumerate(fixtures()):
  rng=np.random.RandomState(c['seed'])
  if c['mode']==2:rng.normal(size=c['warm'])
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   u,s,vt=randomized_svd(x if c['storage'] in [0,2] else csr_matrix(x),c['k'],n_oversamples=c['extra'],n_iter='auto' if c['power']==-1 else c['power'],power_iteration_normalizer=c['norm'],transpose='auto' if c['trans']==-1 else bool(c['trans']),flip_sign=bool(c['flip']),random_state=rng if c['mode']==2 else c['seed'],svd_lapack_driver=a.driver)
  parts=payload(c,x).splitlines();request='\n'.join(parts[:2]+[a.driver]+parts[2:])+'\n';requests.update(request.encode());proc=subprocess.run([str(a.executable)],input=request,text=True,capture_output=True)
  assert proc.returncode==0,(index,c,proc.stderr[-2000:]);lines=iter(proc.stdout.splitlines());actual={}
  for field in ['u','s','vt']:
   name,n,k=next(lines).split();n=int(n);k=int(k);assert name==field
   actual[field]=np.array([list(map(float,next(lines).split())) for _ in range(n)]).reshape(n,k)
  actual['s']=actual['s'].ravel();expected=dict(u=u,s=s,vt=vt)
  np.testing.assert_allclose(actual['s'],s,atol=2.e-8,rtol=2.e-8)
  width=len(s)
  np.testing.assert_allclose(actual['u'].T@actual['u'],np.eye(width),atol=3.e-10,rtol=3.e-10)
  np.testing.assert_allclose(actual['vt']@actual['vt'].T,np.eye(width),atol=3.e-10,rtol=3.e-10)
  if width==min(c['n'],c['p']):
   dense=x.toarray() if c['storage']==2 else x
   np.testing.assert_allclose((actual['u']*actual['s'])@actual['vt'],dense,atol=3.e-9,rtol=3.e-9)
  if c['mode']==2:
   for field,want in [('normal',rng.normal(size=4)),('uniform',rng.uniform(size=4)),('raw',rng.randint(0,2**32,size=4,dtype=np.uint32))]:
    actual[field]=np.fromstring(next(lines),sep=' ',dtype=np.int64 if field=='raw' else float);expected[field]=want
  assert next(lines,None) is None
  for field,want in expected.items():
   got=actual[field];assert got.shape==want.shape,(index,c,field,got.shape,want.shape);groups+=1
   error=float(np.max(abs(got-want)/(1+abs(want)),initial=0));errors[field]=max(errors.get(field,0),error)
   passed=np.array_equal(got,want) if field in ['normal','uniform','raw'] else np.allclose(got,want,atol=2.e-8,rtol=2.e-8)
   if not passed:differences.append(dict(index=index,case=c,field=field,max_scaled_error=error))
  count+=1
  if count%200==0:print(count,'raw randomized SVD fixtures checked',flush=True)
 report=dict(driver=a.driver,structural_checks_passed=True,configurations=count,groups=groups,difference_groups=len(differences),differences=differences,max_scaled_errors=errors,sklearn=sklearn.__version__,scipy=scipy.__version__,executable_sha256=sha(a.executable),validator_sha256=sha(__file__),fixtures_sha256=sha(Path(__file__).with_name('compare_randomized_svd_public.py')),source_sha256=sha(Path(sklearn.__file__).parent/'utils/extmath.py'),input_sha256=requests.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(count,'configurations;',groups,'groups;',len(differences),'raw differences')
if __name__=='__main__':main()
