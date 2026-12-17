"""Fresh checked DGELSD diagnostic versus pinned SciPy, including exact OLS cases."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,stat,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy
from scipy.linalg import lstsq
from scipy.linalg.lapack import dgelsd_lwork
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ols_gelsd/probe'
FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');FPM=ROOT/'validation/tools/fpm-0.14.0.exe'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path);args=ap.parse_args()
 assert scipy.__version__=='1.15.3' and np.__version__=='2.2.6'
 OUT.mkdir(parents=True,exist_ok=True)
 work=args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix='fsklearn-ols-gelsd-probe-')).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ols-gelsd-probe-')
 consumer=work/'consumer';(consumer/'src').mkdir(parents=True,exist_ok=True);(consumer/'app').mkdir(exist_ok=True)
 inputs={}
 for name in ['sklearn_common','sklearn_blas_reduction','sklearn_numpy_matvec','sklearn_ols_lstsq']:
  p=ROOT/'src'/(name+'.f90');inputs[str(p)]=sha(p);(consumer/'src'/p.name).write_bytes(p.read_bytes())
 (consumer/'fpm.toml').write_text('name="ols-gelsd-probe"\nversion="0.1.0"\n[dependencies]\nfsklearn-lapack-svd={path="'+(ROOT/'vendor/lapack-svd').as_posix()+'"}\n')
 (consumer/'app/main.f90').write_text('''program main
 use sklearn_common,only:dp
 use sklearn_ols_lstsq,only:ols_lstsq
 use sklearn_numpy_matvec,only:numpy_matvec
 implicit none
 real(dp),allocatable::x(:,:),y(:,:),coef(:,:),s(:),pred(:,:)
 integer::u,v,n,p,t,i,j,rank
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,t;allocate(x(n,p),y(n,t))
 do i=1,n
 read(u,*)x(i,:),y(i,:)
 enddo
 close(u)
 call ols_lstsq(x,y,coef,s,rank)
 write(v,*)rank;write(v,*)coef;write(v,*)s
 write(v,*)matmul(x,transpose(coef))
 allocate(pred(n,t))
 do j=1,t
 pred(:,j)=numpy_matvec(x,coef(j,:),c_order=.true.)
 enddo
 write(v,*)pred
 close(v)
end program
''')
 report=dict(status='running',workspace=str(work),inputs=inputs,records=[])
 def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save();env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'])
 with (OUT/'build.log').open('w') as log:
  run=subprocess.run([FPM,'build','--compiler','gfortran.exe','--flag','-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran','--jobs','4'],cwd=consumer,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'build.log').read_text(errors='replace')[-3000:]
 paths=list((consumer/'build').rglob('ols-gelsd-probe.exe'));assert len(paths)==1;exe=paths[0]
 report['executable']=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
 configs=[(n,p,t,kind,w) for n,p in [(1,1),(1,3),(3,11),(31,3),(33,5),(67,30)] for t in [1,3] for kind in ['regular','duplicate','zero'] for w in [False,True]]
 for case,(n,p,t,kind,weighted) in enumerate(configs):
  rng=np.random.RandomState(2948);x=rng.normal(size=(n,p));x[:,0]=np.arange(n)
  if kind=='duplicate' and p>1:x[:,-1]=x[:,0]
  if kind=='zero':x[:]=0
  y=rng.normal(size=(n,t))+.7
  if n>1:y[::6]+=2
  if weighted:x*=np.sqrt(2);y*=np.sqrt(2)
  inp=OUT/'input.txt';output=OUT/'actual.txt'
  with inp.open('w') as f:
   f.write(f'{n} {p} {t}\n');np.savetxt(f,np.c_[x,y],fmt='%.17g')
  with (OUT/'native.log').open('w') as log:run=subprocess.run([exe,inp,output],env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(case,(OUT/'native.log').read_text())
  rows=[np.fromstring(v,sep=' ') for v in output.read_text().splitlines()]
  coef,_,rank,singular=lstsq(x,y,cond=max(n,p)*np.finfo(float).eps,lapack_driver='gelsd')
  try:
   np.testing.assert_array_equal(rows[0],[rank]);np.testing.assert_allclose(rows[1],coef.T.ravel(order='F'),rtol=2e-13,atol=2e-13)
   np.testing.assert_allclose(rows[2],singular,rtol=2e-13,atol=2e-13)
  except Exception:
   report.update(status='failed',failed_configuration=[n,p,t,kind,weighted]);save();raise
  want=coef.T.ravel(order='F');error=float(np.max(abs(rows[1]-want),initial=0))
  report['records'].append(dict(configuration=[n,p,t,kind,weighted],max_coef_error=error,exact_coef=bool(np.array_equal(rows[1],want)),
    matmul_exact=bool(np.array_equal(rows[3],(x@coef).ravel(order='F'))),matvec_exact=bool(np.array_equal(rows[4],np.column_stack([x@coef[:,j] for j in range(t)]).ravel(order='F'))),lwork=dgelsd_lwork(n,p,t)[0:2]))
  save()
 assert all(sha(p)==h for p,h in inputs.items()) and sha(exe)==report['executable']['sha256']
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 total=count=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():total+=p.stat().st_size;count+=1
 shutil.rmtree(work)
 report.update(status='passed',cleanup=dict(files=count,logical_bytes=total,removed=not work.exists()));save()
 print('DGELSD probe PASS',len(configs),'cases; exact coefficients',sum(r['exact_coef'] for r in report['records']),flush=True)

if __name__=='__main__':main()
