"""Freeze and verify covariance precision integration in checked/scoped O3 builds."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TESTS=['test_covariance_precision','test_covariance','test_covariance_functions','test_shrinkage',
       'test_graphical_lasso','test_graphical_lasso_cv','test_discriminant_dummy_kernel','test_robust_covariance',
       'test_discriminant_auto','test_discriminant_eigen','test_discriminant_priors','test_discriminant_svd']
DRIVERS=['reference_covariance_precision_driver','reference_shrinkage_driver','reference_covariance_functions_driver','reference_covariance_functions_invalid_driver','reference_graphical_cv_driver']
def main():
 ap=argparse.ArgumentParser()
 for n in ['objects','archive','compiler','shim','report']:ap.add_argument('--'+n,required=True,type=Path)
 ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
 for n in ['objects','archive','compiler','shim','report']:setattr(a,n,getattr(a,n).resolve())
 os.environ['PATH']=str(a.compiler.parent)+os.pathsep+os.environ['PATH']
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn,numpy,scipy
 src=Path(sklearn.__file__).parent
 paths=list((ROOT/'src').glob('sklearn_*.f90'))
 paths += [ROOT/'test'/(n+'.f90') for n in TESTS]+[ROOT/'app'/(n+'.f90') for n in DRIVERS]
 paths += [ROOT/'validation'/(n+'.py') for n in ['compare_covariance_precision','compare_shrinkage','compare_covariance_functions','compare_graphical_cv','check_covariance_functions_invalid_inputs']]
 paths += [Path(__file__),ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'LICENSES/scikit-learn-COPYING',ROOT/'LICENSES/numpy-COPYING',a.archive,a.compiler,a.shim,Path(sys.executable)]
 paths += [src/p for p in ['covariance/_empirical_covariance.py','covariance/_shrunk_covariance.py','covariance/_graph_lasso.py','utils/extmath.py','base.py','utils/validation.py']]
 import scipy.linalg._basic,scipy.linalg._decomp,scipy.linalg._flapack,numpy._core._multiarray_umath
 paths += [Path(m.__file__) for m in [scipy.linalg._basic,scipy.linalg._decomp,scipy.linalg._flapack,numpy._core._multiarray_umath]]
 from threadpoolctl import threadpool_info
 paths += [Path(pool['filepath']) for pool in threadpool_info()]
 frozen={str(p.resolve()):sha(p) for p in paths}
 result=dict(verification_complete=False,profile=a.profile,optimized_scope=['sklearn_covariance'] if a.profile=='optimized' else [],inputs_sha256=frozen,native=[],sklearn=sklearn.__version__,numpy=numpy.__version__,scipy=scipy.__version__)
 def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
 save()
 with tempfile.TemporaryDirectory(prefix='covariance-audit-',dir=a.report.parent) as d:
  w=Path(d);archive=w/'checked.a';shutil.copyfile(a.archive,archive);assert sha(archive)==frozen[str(a.archive)]
  flags=['-J'+str(w),'-I'+str(w),'-I'+str(a.objects)]
  mode=['-O3','-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
  obj=w/'covariance.o';subprocess.run([str(a.compiler),*mode,*flags,'-c',str(ROOT/'src/sklearn_covariance.f90'),'-o',str(obj)],check=True)
  result['object_sha256']=sha(obj)
  def link(source,exe):
   subprocess.run([str(a.compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',*flags,str(source),str(obj),str(archive),'-static-libgfortran',str(a.shim),'-Wl,--wrap=setlocale','-o',str(exe)],check=True)
  for n in TESTS:
   exe=w/(n+'.exe');link(ROOT/'test'/(n+'.f90'),exe);digest=sha(exe)
   p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=180);assert p.returncode==0,(n,p.stdout,p.stderr)
   result['native'].append(dict(name=n,executable_sha256=digest,returncode=p.returncode,stdout=p.stdout));assert sha(exe)==digest;save()
  result['invalid_operations']=[]
  exe=w/'test_covariance_precision.exe'
  for action in ['get_unfitted','score_unfitted','distance_unfitted','score_width','distance_width','score_empty','distance_empty']:
   p=subprocess.run([str(exe),action],capture_output=True,text=True,timeout=30)
   assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and 'unexpectedly accepted' not in p.stdout,(action,p.stdout,p.stderr)
   result['invalid_operations'].append(dict(action=action,returncode=p.returncode,stdout=p.stdout))
  facade=w/'facade.f90';facade.write_text((ROOT/'test/test_covariance_precision.f90').read_text().replace('use sklearn_covariance,only:','use sklearn,only:'))
  exe=w/'facade.exe';link(facade,exe);p=subprocess.run([str(exe)],capture_output=True,text=True,check=True)
  result['facade']=dict(executable_sha256=sha(exe),stdout=p.stdout)
  for driver in DRIVERS:link(ROOT/'app'/(driver+'.f90'),w/(driver+'.exe'))
  suites=[('precision','compare_covariance_precision','reference_covariance_precision_driver','--exe'),('shrinkage','compare_shrinkage','reference_shrinkage_driver','--executable'),('functions','compare_covariance_functions','reference_covariance_functions_driver','--executable')]
  for key,script,driver,option in suites:
   report=a.report.with_name(a.report.stem+'_'+key+'.json')
   subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),option,str(w/(driver+'.exe')),'--report',str(report)],check=True)
   result[key]=dict(report=str(report),sha256=sha(report),result=json.loads(report.read_text()));save()
  subprocess.run([sys.executable,str(ROOT/'validation/check_covariance_functions_invalid_inputs.py'),'--executable',str(w/'reference_covariance_functions_invalid_driver.exe')],check=True)
  result['functional_invalid_inputs_passed']=True
  for solver in ['cd','lars']:
   profile='release' if a.profile=='optimized' else 'checked'
   subprocess.run([sys.executable,str(ROOT/'validation/compare_graphical_cv.py'),'--executable',str(w/'reference_graphical_cv_driver.exe'),'--profile',profile,'--mode',solver],check=True)
   report=ROOT/'validation/results'/f'graphical_cv_{solver}_{profile}.json'
   result['graphical_cv_'+solver]=dict(report=str(report),sha256=sha(report),result=json.loads(report.read_text()));save()
 assert all(sha(p)==digest for p,digest in frozen.items())
 result['verification_complete']=True;save();print(json.dumps(dict(verification_complete=True,profile=a.profile,native_tests=len(TESTS),precision_cases=result['precision']['result']['cases'])))
if __name__=='__main__':main()
