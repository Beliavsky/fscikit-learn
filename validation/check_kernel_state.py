"""Fresh fpm and checked/optimized KernelPCA mutable-state checks."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
OUT=Path(__file__).resolve().parents[1]/'validation/results/kernel_state'
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True);profiles({})

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-kernel-state-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_kernel_state','test_kernel_randomized','test_kernel_arpack','test_kernel_sparse','test_kernel_preimage','test_kernel_callback','test_cluster_decomposition','test_pipeline','test_decomposition_names','test_kernel_dispatch','test_public_kernels','test_kernel_centering']
 modules=['sklearn_kernel_pca']
 module_sources={name:'src/'+name+'.f90'for name in modules}
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'LICENSES/OpenBLAS-level3-BSD',ROOT/'LICENSES/LAPACK-LICENSE.txt',ROOT/'LICENSES/OpenBLAS-LICENSE',ROOT/'validation/results/factor_probability/oracle.json',fc,fpm,shim,ROOT/'validation/results/cross_vector/reference.txt',ROOT/'validation/results/target_pipeline/reference.txt',ROOT/'validation/results/target_pipeline/joint_reference.txt',ROOT/'validation/results/nested_target/reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['decomposition/_kernel_pca.py','utils/validation.py']]
 official += [Path(np.random.mtrand.__file__),Path(np.random._mt19937.__file__)]
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=summary,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save()
  if 'input'not in kwargs:kwargs.setdefault('stdin',subprocess.DEVNULL)
  return subprocess.run(cmd,env=env,**kwargs)
 def compact(p):
  if p.stat().st_file_attributes & 2048:return
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_kernel_state.f90').read_text().replace('use sklearn_kernel_pca,only:kernel_pca','use sklearn,only:kernel_pca',1))
 (consumer/'fpm.toml').write_text('name="kernel-state-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'kernel mutable state native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libkernel-state-consumer.a'));assert len(archives)==1
 result['artifacts']={}
 for p,name in [(archives[0],'dependency.a'),*[(p,p.name) for p in (consumer/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]:
  target=deps/name
  if not target.exists()or sha(target)!=sha(p):shutil.copy2(p,target)
  compact(p);compact(target);result['artifacts'][str(target)]=sha(target)
 for p in (consumer/'build').rglob('*.exe'):record(p)
 print('fresh fpm package PASS',flush=True)
 for name in ['checked','optimized']:
  folder=work/name;folder.mkdir(exist_ok=True);r=dict(status='running',tests=[],guards=[],interfaces={});result['profiles'][name]=r;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
  with (OUT/(name+'.log')).open('w') as log:
   for module in modules:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/module_sources[module],'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module;r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
  r['references']=[];compiled=set()
  profile='checked'if name=='checked'else'release'
  jobs=[('reference_kernel_state_driver','compare_kernel_state.py','state',['--cache',OUT/'source_cache.json']),
        ('reference_kernel_randomized_driver','compare_kernel_randomized.py','randomized',[]),
        ('reference_kernel_sparse_driver','compare_kernel_sparse.py','sparse',[]),
        ('reference_kernel_arpack_driver','compare_kernel_arpack.py','arpack',[]),
        ('reference_kernel_preimage_driver','compare_kernel_preimage.py','preimage',['--profile',profile,'--results-dir',OUT]),
        ('reference_kernel_randomized_invalid_driver','check_kernel_randomized.py','guards',[])]
  for driver,validator,label,extra in jobs:
   exe=folder/(driver+'.exe')
   if driver not in compiled:
    with (OUT/(name+'.log')).open('a')as log:run([fc,*flags,*checked,ROOT/'app'/(driver+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True)
    record(exe);compiled.add(driver)
   dest=OUT/(label+'_'+name+'.json');cmd=[sys.executable,ROOT/'validation'/validator,'--executable',exe]
   if label!='preimage':cmd+=['--report',dest]
   cmd+=extra;p=run(cmd,capture_output=True,text=True)
   if label=='preimage':dest=OUT/('kernel_preimage_'+profile+'.json')
   r['references'].append(dict(label=label,command=list(map(str,cmd)),report=str(dest),sha256=sha(dest),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();d=json.loads(dest.read_text())
   assert p.returncode==0,r['references'][-1]
   if label=='state':assert d['configurations']==744 and d['fits']==1488 and not d['failures']and not d['field_failures']
   if label in ['randomized','sparse','arpack']:assert not d['failures']
   print(name,label,p.stdout[-1500:],flush=True)
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('kernel state validation complete',flush=True)




if __name__=='__main__':main()
