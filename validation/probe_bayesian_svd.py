"""Compare actual old/new Bayesian kernels through a small checked consumer."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,stat,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/bayesian_svd/probe'
FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');FPM=ROOT/'validation/tools/fpm-0.14.0.exe'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path);args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 work=args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix='fsklearn-bayesian-svd-probe-')).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-bayesian-svd-probe-')
 consumer=work/'consumer';(consumer/'src').mkdir(parents=True,exist_ok=True)
 inputs={}
 for name in ['sklearn_common','sklearn_ieee_math','sklearn_numpy_ordering','sklearn_boosting_loss','sklearn_bayesian_svd','sklearn_bayesian_ridge_core']:
  p=ROOT/'src'/(name+'.f90');inputs[str(p)]=sha(p);(consumer/'src'/p.name).write_bytes(p.read_bytes())
 old=subprocess.check_output(['git','show','8ffb73d3:src/sklearn_bayesian_ridge_core.f90'],cwd=ROOT)
 (consumer/'src/old.f90').write_bytes(old.replace(b'module sklearn_bayesian_ridge_core',b'module sklearn_bayesian_ridge_core_old'))
 # Extract unchanged production reduction/centering functions, avoiding unrelated
 # Ridge/CSR/optimizer dependencies. Both function bodies are byte-identical.
 p=ROOT/'src/sklearn_ridge_estimator_core.f90';inputs[str(p)]=sha(p);text=p.read_text()
 a=text.index(' recursive real(dp)function numpy_total');b=text.index(' subroutine controls(',a)
 (consumer/'src/centering.f90').write_text('module sklearn_ridge_estimator_core\nuse sklearn_common,only:dp,require\nuse,intrinsic::ieee_arithmetic\nimplicit none\ncontains\n'+text[a:b]+'end module\n')
 manifest='name="bayesian-svd-probe"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfsklearn-lapack-svd={path="'+(ROOT/'vendor/lapack-svd').as_posix()+'"}\n'
 driver='''program main
 use sklearn_common,only:dp
 use MODULE_NAME,only:bayesian_ridge_solve,bayesian_posterior_std
 implicit none
 real(dp),allocatable::x(:,:),y(:),w(:),coef(:),sigma(:,:),scores(:),offset(:)
 real(dp)::intercept,alpha,lambda,tol,a1,a2,l1,l2,ai,li
 integer::n,p,mode,center,history,cap,i,u,v,niter,rank
 logical::converged
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,mode,center,history,cap,tol,a1,a2,l1,l2,ai,li
 allocate(x(n,p),y(n),w(n))
 do i=1,n
 read(u,*)x(i,:),y(i),w(i)
 enddo
 close(u)
 if(mode==2.or.mode==4)w=w(1)
 if(mode==0)then
 call bayesian_ridge_solve(x,y,center/=0,cap,tol,a1,a2,l1,l2,ai,li,history/=0,coef,intercept,alpha,lambda,sigma,scores,offset,niter,rank,converged)
 else
 call bayesian_ridge_solve(x,y,center/=0,cap,tol,a1,a2,l1,l2,ai,li,history/=0,coef,intercept,alpha,lambda,sigma,scores,offset,niter,rank,converged,w)
 endif
 write(v,*)coef
 write(v,*)intercept,alpha,lambda
 write(v,*)sigma
 write(v,*)matmul(x+.017_dp,coef)+intercept
 write(v,*)bayesian_posterior_std(x+.017_dp,sigma,alpha)
 write(v,*)scores
 write(v,*)offset
 write(v,*)p,niter,merge(1,0,converged)
 close(v)
end program
'''
 for name,module in [('old','sklearn_bayesian_ridge_core_old'),('current','sklearn_bayesian_ridge_core')]:
  folder=consumer/name;folder.mkdir(exist_ok=True);(folder/'main.f90').write_text(driver.replace('MODULE_NAME',module))
  manifest+='\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
 (consumer/'fpm.toml').write_text(manifest)
 env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 report=dict(status='running',workspace=str(work),inputs=inputs,baseline='8ffb73d3',baseline_core_sha256=hashlib.sha256(old).hexdigest())
 def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save()
 with (OUT/'build.log').open('w') as log:
  run=subprocess.run([FPM,'build','--compiler','gfortran.exe','--flag','-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran','--jobs','4'],cwd=consumer,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'build.log').read_text(errors='replace')[-3000:]
 binaries={}
 for name in ['old','current']:
  paths=list((consumer/'build').rglob(name+'.exe'));assert len(paths)==1;binaries[name]=paths[0]
 report['binaries']={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in binaries.values()};save()
 for name,exe in binaries.items():
  for suffix,args in [('grid',[]),('history',['--history-grid'])]:
   with (OUT/(name+'_'+suffix+'.log')).open('w') as log:
    run=subprocess.run(['C:/Programs/Python313/python.exe',ROOT/'validation/compare_bayesian_ridge.py','--executable',exe,'--report',OUT/(name+'_'+suffix+'.json')]+args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   results=json.loads((OUT/(name+'_'+suffix+'.json')).read_text());report[name+'_'+suffix]=dict(returncode=run.returncode,failures=results['failures'],configurations=results['configurations']);save()
   print(name,suffix,report[name+'_'+suffix],flush=True)
 assert all(sha(p)==h for p,h in inputs.items())
 # Keep a failing comparison's workspace for diagnosis; source failures remain strict.
 if report['current_grid']['failures'] or report['current_history']['failures']:
  report['status']='comparison_failed';save();return
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=p.stat().st_size
 assert all(sha(p)==v['sha256'] for p,v in report['binaries'].items())
 shutil.rmtree(work);report.update(status='passed',cleanup=dict(files=count,logical_bytes=total,removed=not work.exists()));save()
 print('Bayesian SVD kernel probe PASS',flush=True)

if __name__=='__main__':main()
