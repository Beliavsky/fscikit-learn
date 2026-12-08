"""Pinned signed Ridge solver package, profile and Source-rejection checks."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from compare_ridge_signed_solvers import oracle,OUT
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True);summary=oracle();profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-ridge-signed-solvers-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_ridge_signed_solvers','test_ridge_signed_lsqr','test_ridge_solver','test_ridge_estimator_solvers','test_ridge_stochastic','test_linear','test_positive_linear','test_ridge_classification','test_ridge_matrix_classification','test_composition_linear_controls','test_nested_target','test_target_pipeline','test_bagging_joint']
 modules=['sklearn_ridge_solver']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',OUT/'source_summary.json',ROOT/'validation/results/target_pipeline/reference.txt',ROOT/'validation/results/target_pipeline/joint_reference.txt',ROOT/'validation/results/nested_target/lsqr_reference.txt',ROOT/'validation/results/nested_target/reference.txt',*[Path(v['path']) for v in summary['rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_bagging.py','ensemble/_base.py','linear_model/_ridge.py','linear_model/_base.py','linear_model/_coordinate_descent.py','neighbors/_regression.py','kernel_ridge.py','compose/_target.py','metrics/_regression.py','utils/validation.py','preprocessing/_data.py','multioutput.py','multiclass.py','pipeline.py','naive_bayes.py','linear_model/_stochastic_gradient.py','neural_network/_multilayer_perceptron.py','svm/src/libsvm/svm.cpp','svm/_libsvm.pyx','svm/_libsvm_sparse.pyx']]
 official += [Path(scipy.__file__).parent/'special/_logsumexp.py']
 official += [Path(scipy.__file__).parent/p for p in ['sparse/linalg/_isolve/iterative.py','optimize/_lbfgsb_py.py']]
 official += [Path(sklearn.__file__).parent/'linear_model/_sag.py']
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=summary,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save();return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_ridge_signed_solvers.f90').read_text().replace('program test_ridge_signed_solvers','program test_ridge_signed_solvers\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="ridge-signed-solvers-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'signed Ridge native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libridge-signed-solvers-consumer.a'));assert len(archives)==1
 result['artifacts']={}
 for p,name in [(archives[0],'dependency.a'),*[(p,p.name) for p in (consumer/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]:
  target=deps/name;shutil.copy2(p,target);compact(p);compact(target);result['artifacts'][str(target)]=sha(target)
 for p in (consumer/'build').rglob('*.exe'):record(p)
 print('fresh fpm package PASS',flush=True)
 for name in ['checked','optimized']:
  folder=work/name;folder.mkdir(exist_ok=True);r=dict(status='running',tests=[],guards=[],interfaces={});result['profiles'][name]=r;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
  with (OUT/(name+'.log')).open('w') as log:
   for module in modules:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module;r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_ridge_signed_solvers':commands += [[exe,OUT/'reference.txt']]
    if test=='test_ridge_signed_lsqr':commands += [[exe,ROOT/'validation/results/nested_target/lsqr_reference.txt']]
    if test=='test_nested_target':commands += [[exe,ROOT/'validation/results/nested_target/reference.txt']]
    if test=='test_bagging_joint':commands += [[exe,ROOT/'validation/results/target_pipeline/joint_reference.txt']]
    if test=='test_target_pipeline':commands += [[exe,ROOT/'validation/results/target_pipeline/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
   exe=folder/'test_ridge_signed_solvers.exe'
   for rejected in summary['rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source fit rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    allowed=['ridge weights must be nonnegative','ridge stochastic coefficient is nonfinite','ridge SVD requires dense inputs','this Ridge solver cannot fit an intercept on sparse inputs']
    assert p.returncode and any(message in p.stdout for message in allowed) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('signed Ridge solvers final PASS',flush=True)




if __name__=='__main__':main()
