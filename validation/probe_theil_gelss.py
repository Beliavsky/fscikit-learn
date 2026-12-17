"""Checked subset-solver diagnostic against actual SciPy GELSS defaults."""
from pathlib import Path
import hashlib,json,os,shutil,stat,subprocess,tempfile
import numpy as np
from sklearn.linear_model._theil_sen import _lstsq,_spatial_median
from scipy.linalg.blas import dnrm2
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/theil_stream/gelss_probe'
FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');FPM=ROOT/'validation/tools/fpm-0.14.0.exe'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 OUT.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='fsklearn-theil-gelss-probe-')).resolve();consumer=work/'consumer';(consumer/'src').mkdir(parents=True);(consumer/'app').mkdir()
 env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 inputs={}
 for name in ['sklearn_common','sklearn_ieee_math','sklearn_numpy_ordering','sklearn_boosting_loss','sklearn_theil_least_squares','sklearn_theil_spatial_median']:
  source=ROOT/'src'/(name+'.f90');inputs[str(source)]=sha(source);(consumer/'src'/(name+'.f90')).write_bytes(source.read_bytes())
 (consumer/'fpm.toml').write_text('name="theil-gelss-probe"\nversion="0.1.0"\n[dependencies]\nfsklearn-lapack-svd={path="'+(ROOT/'vendor/lapack-svd').as_posix()+'"}\n')
 (consumer/'app/main.f90').write_text("""program main
 use sklearn_common,only:dp
 use sklearn_theil_least_squares,only:theil_lstsq
 use sklearn_theil_spatial_median,only:theil_spatial_median
 implicit none
 interface
 function fsk_svd_theil_dnrm2(n,x,incx)result(value)
 import dp
 integer,intent(in)::n,incx
 real(dp),intent(in)::x(*)
 real(dp)::value
 end function
 end interface
 real(dp),allocatable::x(:,:),y(:),weights(:,:),center(:)
 logical::converged
 integer,allocatable::indices(:,:)
 integer::n,p,pop,m,i,u,v,niter
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,pop,m;allocate(x(n,p),y(n),indices(pop,m))
 do i=1,n
 read(u,*)x(i,:),y(i)
 end do
 do i=1,pop
 read(u,*)indices(i,:)
 end do
 close(u)
 call theil_lstsq(x,y,indices,.false.,weights)
 do i=1,pop
 write(v,*)weights(i,:)
 end do
 write(v,*)fsk_svd_theil_dnrm2(n-1,x(2,1),1)
 allocate(center(size(weights,2)))
 call theil_spatial_median(weights,300,1.e-6_dp,center,niter,converged)
 write(v,*)niter;write(v,*)center
 call theil_spatial_median(weights,1,1.e-14_dp,center,niter,converged)
 write(v,*)niter;write(v,*)center
 close(v)
end program
""")
 with (OUT/'build.log').open('w') as log:
  run=subprocess.run([str(FPM),'build','--compiler','gfortran.exe','--flag','-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran','--jobs','4'],cwd=consumer,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'build.log').read_text(errors='replace')[-3000:]
 paths=list((consumer/'build').rglob('theil-gelss-probe.exe'));assert len(paths)==1,paths;exe=paths[0]
 records=[]
 for n,p,seed,pop,m in [(12,2,0,11,2),(21,3,2026,1,21),(21,3,2026,11,3),(40,4,7,11,4)]:
  rng=np.random.RandomState(1000+seed+n+p);x=rng.normal(size=(n,p));query=rng.normal(size=(7,p));x[:,-1]=x[:,0]
  y=x@np.linspace(.3,1.4,p)+.7+rng.normal(scale=.1,size=n);y[:2]+=[7,-6]
  rng=np.random.RandomState(seed);indices=np.array([rng.choice(n,m,replace=False) for _ in range(pop)]) if m<n else np.arange(n)[None,:]
  inp=OUT/f'input_{n}_{m}.txt';actual_path=OUT/f'actual_{n}_{m}.txt'
  with inp.open('w') as stream:
   stream.write(f'{n} {p} {pop} {m}\n');np.savetxt(stream,np.c_[x,y],fmt='%.17g');np.savetxt(stream,indices+1,fmt='%d')
  with (OUT/f'native_{n}_{m}.log').open('w') as log:run=subprocess.run([str(exe),str(inp),str(actual_path)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(OUT/f'native_{n}_{m}.log').read_text(errors='replace')
  rows=actual_path.read_text().splitlines();actual=np.array([np.fromstring(line,sep=' ') for line in rows[:pop]]);norm=float(rows[pop]);expected=_lstsq(x,y,indices,False)
  np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-13)
  np.testing.assert_equal(norm,dnrm2(x[1:,0]))
  source_iters,source_center=_spatial_median(expected,max_iter=300,tol=1e-6)
  native_iters,native_center=_spatial_median(actual,max_iter=300,tol=1e-6)
  assert native_iters==source_iters,(native_iters,source_iters)
  assert int(rows[pop+1])==source_iters
  np.testing.assert_allclose(np.fromstring(rows[pop+2],sep=' '),source_center,rtol=2e-7,atol=2e-7)
  with __import__('warnings').catch_warnings():
   __import__('warnings').simplefilter('ignore');capped_iters,capped_center=_spatial_median(expected,max_iter=1,tol=1e-14)
  assert int(rows[pop+3])==capped_iters
  actual_capped=np.fromstring(rows[pop+4],sep=' ')
  np.testing.assert_allclose(actual_capped,capped_center,rtol=2e-13,atol=2e-13)
  # Exact large coefficients are necessary for the cancellation regression;
  # tiny scalar differences from LAPACK remain covered by the solver tolerance.
  large=np.abs(capped_center)>1e10
  np.testing.assert_array_equal(actual_capped[large],capped_center[large])
  np.testing.assert_allclose(native_center,source_center,rtol=2e-7,atol=2e-7)
  records.append(dict(n=n,p=p,actual=actual.tolist(),expected=expected.tolist(),source_median_iterations=source_iters,native_weights_source_median_iterations=native_iters,norm=norm))
 assert all(sha(p)==h for p,h in inputs.items())
 report=dict(status='passed',workspace=str(work),inputs=inputs,executable_sha256=sha(exe),records=records)
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-theil-gelss-probe-') and not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);report['cleanup']=dict(files=count,logical_bytes=total,removed=not work.exists())
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Both GELSS subset diagnostics and exact norm observations passed',flush=True)
if __name__=='__main__':main()
