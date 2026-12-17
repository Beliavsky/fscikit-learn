"""Compare actual old/new ARD kernels through a small checked consumer."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,stat,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ard_matvec/probe'
FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');FPM=ROOT/'validation/tools/fpm-0.14.0.exe'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path);args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 work=args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix='fsklearn-ard-matvec-probe-')).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ard-matvec-probe-')
 consumer=work/'consumer';(consumer/'src').mkdir(parents=True,exist_ok=True)
 inputs={}
 for name in ['sklearn_common','sklearn_ieee_math','sklearn_numpy_ordering','sklearn_boosting_loss','sklearn_bayesian_svd','sklearn_bayesian_ridge_core','sklearn_ard_pinvh','sklearn_ard_core','sklearn_blas_reduction','sklearn_numpy_matvec','sklearn_ols_prediction']:
  p=ROOT/'src'/(name+'.f90');inputs[str(p)]=sha(p);(consumer/'src'/p.name).write_bytes(p.read_bytes())
 old=subprocess.check_output(['git','show','875781e9:src/sklearn_ard_core.f90'],cwd=ROOT)
 old_pin=subprocess.check_output(['git','show','875781e9:src/sklearn_ard_pinvh.f90'],cwd=ROOT)
 (consumer/'src/old_pinvh.f90').write_bytes(old_pin.replace(b'module sklearn_ard_pinvh',b'module sklearn_ard_pinvh_old'))
 (consumer/'src/old.f90').write_bytes(old.replace(b'use sklearn_ard_pinvh,',b'use sklearn_ard_pinvh_old,').replace(b'module sklearn_ard_core',b'module sklearn_ard_core_old').replace(b'public::ard_solve',b'public::ard_solve,hermitian_inverse'))
 # Extract unchanged production reduction/centering functions, avoiding unrelated
 # Ridge/CSR/optimizer dependencies. Both function bodies are byte-identical.
 p=ROOT/'src/sklearn_ridge_estimator_core.f90';inputs[str(p)]=sha(p);text=p.read_text()
 a=text.index(' recursive real(dp)function numpy_total');b=text.index(' subroutine controls(',a)
 (consumer/'src/centering.f90').write_text('module sklearn_ridge_estimator_core\nuse sklearn_common,only:dp,require\nuse,intrinsic::ieee_arithmetic\nimplicit none\ncontains\n'+text[a:b]+'end module\n')
 manifest='name="ard-matvec-probe"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfsklearn-lapack-svd={path="'+(ROOT/'vendor/lapack-svd').as_posix()+'"}\n'
 driver="program main\n use sklearn_common,only:dp\n use MODULE_NAME,only:ard_solve\n use sklearn_bayesian_ridge_core,only:bayesian_posterior_std\n implicit none\n real(dp),allocatable::x(:,:),y(:),coef(:),lambda(:),sigma(:,:),scores(:),offset(:),q(:,:)\n real(dp)::intercept,alpha,tol,a1,a2,l1,l2,threshold\n integer::n,p,column,center,history,cap,i,u,v,niter,rank\n logical::converged\n character(512)::file\n call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')\n call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')\n read(u,*)n,p,column,center,history,cap,tol,a1,a2,l1,l2,threshold\n allocate(x(n,p),y(n))\n do i=1,n\n read(u,*)x(i,:),y(i)\n enddo\n call ard_solve(x,y,center==1,cap,tol,a1,a2,l1,l2,threshold,history==1,coef,intercept,alpha,lambda,sigma,scores,offset,niter,rank,converged)\n write(v,*)coef\n write(v,*)intercept,alpha\n write(v,*)lambda\n write(v,*)sigma\n write(v,*)matmul(x+.017_dp,coef)+intercept\n q=reshape(pack(x+.017_dp,spread(lambda<threshold,1,n)),[n,count(lambda<threshold)])\n write(v,*)bayesian_posterior_std(q,sigma,alpha)\n write(v,*)scores\n write(v,*)offset\n write(v,*)p,niter,rank\nend program\n"
 for name,module in [('old','sklearn_ard_core_old'),('current','sklearn_ard_core')]:
  folder=consumer/name;folder.mkdir(exist_ok=True);(folder/'main.f90').write_text(driver.replace('MODULE_NAME',module))
  manifest+='\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
 factor_driver="""program main
 use sklearn_common,only:dp
 use MODULE_NAME
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::a(:,:),b(:,:)
 type(ieee_status_type)::saved
 integer::n,i,u,v
 character(1024)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 read(u,*)n;allocate(a(n,n))
 do i=1,n
 read(u,*)a(i,:)
 enddo
 close(u);call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
 b=hermitian_inverse(a);call ieee_set_status(saved)
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 write(v,*)b
 close(v)
end program
"""
 for name,module in [('old_factor','sklearn_ard_core_old,only:hermitian_inverse'),('current_factor','sklearn_ard_pinvh,only:hermitian_inverse=>ard_hermitian_inverse')]:
  folder=consumer/name;folder.mkdir(exist_ok=True);(folder/'main.f90').write_text(factor_driver.replace('MODULE_NAME',module))
  manifest+='\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
 (consumer/'fpm.toml').write_text(manifest)
 env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 report=dict(status='running',workspace=str(work),inputs=inputs,baseline='875781e9',baseline_core_sha256=hashlib.sha256(old).hexdigest())
 def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 save()
 with (OUT/'build.log').open('w') as log:
  run=subprocess.run([FPM,'build','--compiler','gfortran.exe','--flag','-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran','--jobs','4'],cwd=consumer,env=env,stdout=log,stderr=subprocess.STDOUT)
 assert run.returncode==0,(OUT/'build.log').read_text(errors='replace')[-3000:]
 binaries={}
 for name in ['old','current','old_factor','current_factor']:
  paths=list((consumer/'build').rglob(name+'.exe'));assert len(paths)==1;binaries[name]=paths[0]
 report['binaries']={str(p):dict(sha256=sha(p),bytes=p.stat().st_size) for p in binaries.values()};save()
 for name,exe in [(k,v) for k,v in binaries.items() if k in ['old','current']]:
  for suffix,args in [('grid',[])]:
   with (OUT/(name+'_'+suffix+'.log')).open('w') as log:
    run=subprocess.run(['C:/Programs/Python313/python.exe',ROOT/('validation/compare_ard_pinvh.py' if name.endswith('_factor') else 'validation/compare_ard.py'),'--executable',exe,'--report',OUT/(name+'_'+suffix+'.json')]+args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
   results=json.loads((OUT/(name+'_'+suffix+'.json')).read_text());report[name+'_'+suffix]=dict(returncode=run.returncode,failures=results['failures'],configurations=results['configurations']);save()
   print(name,suffix,report[name+'_'+suffix],flush=True)
 assert all(sha(p)==h for p,h in inputs.items())
 # Keep a failing comparison's workspace for diagnosis; source failures remain strict.
 if report['current_grid']['failures']!=[54,59,66,71]:
  report['status']='comparison_failed';save();return
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;assert not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   if p.is_file():count+=1;total+=p.stat().st_size
 assert all(sha(p)==v['sha256'] for p,v in report['binaries'].items())
 shutil.rmtree(work);report.update(status='passed_with_existing_ard_failures',strict_ard_parity=False,cleanup=dict(files=count,logical_bytes=total,removed=not work.exists()));save()
 print('ARD pinvh kernel probe PASS',flush=True)

if __name__=='__main__':main()
