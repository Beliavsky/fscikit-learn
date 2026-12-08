"""Fresh fpm and checked/optimized FactorAnalysis centered-variance checks."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,tempfile
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
OUT=Path(__file__).resolve().parents[1]/'validation/results/factor_variance'
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True);profiles({})

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-factor-variance-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_factor_variance','test_factor_counts','test_factor_probability','test_factor_options','test_factor_projection','test_cluster_decomposition','test_incremental_probability','test_incremental_pca','test_incremental_boundary','test_pca_probability','test_pipeline','test_decomposition_names']
 modules=['sklearn_factor_analysis']
 module_sources={name:'src/'+name+'.f90'for name in modules}
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'LICENSES/OpenBLAS-level3-BSD',ROOT/'LICENSES/LAPACK-LICENSE.txt',ROOT/'LICENSES/OpenBLAS-LICENSE',ROOT/'validation/results/factor_probability/oracle.json',fc,fpm,shim,ROOT/'validation/results/cross_vector/reference.txt',ROOT/'validation/results/target_pipeline/reference.txt',ROOT/'validation/results/target_pipeline/joint_reference.txt',ROOT/'validation/results/nested_target/reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['decomposition/_factor_analysis.py','decomposition/_base.py','decomposition/_incremental_pca.py','utils/extmath.py']]
 official += [Path(scipy.__file__).parent/'linalg/_basic.py']
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=summary,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save();return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  if p.stat().st_file_attributes & 2048:return
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_factor_variance.f90').read_text().replace('use sklearn_factor_analysis,only:factor_analysis','use sklearn,only:factor_analysis',1))
 (consumer/'fpm.toml').write_text('name="factor-variance-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'factor variance native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libfactor-variance-consumer.a'));assert len(archives)==1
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
  r['references']=[]
  for driver,validator in [('reference_factor_counts_driver','compare_factor_variance.py'),('reference_factor_counts_driver','compare_factor_counts.py'),('reference_factor_options_driver','compare_factor_options.py')]:
   exe=folder/(driver+'.exe')
   if validator=='compare_factor_variance.py':exe=folder/'reference_factor_variance_driver.exe'
   if driver.startswith('reference_'):
    with (OUT/(name+'.log')).open('a')as log:run([fc,*flags,*checked,ROOT/'app'/(driver+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True)
    record(exe)
   dest=OUT/(Path(validator).stem+'_'+name+'.json');cmd=[sys.executable,ROOT/'validation'/validator,'--executable',exe]
   if validator=='compare_factor_options.py':cmd+=['--profile','checked'if name=='checked'else'release','--results-dir',OUT]
   else:cmd+=['--report',dest]
   p=run(cmd,capture_output=True,text=True)
   if validator=='compare_factor_options.py':dest=OUT/('factor_options_'+('checked'if name=='checked'else'release')+'.json')
   r['references'].append(dict(command=list(map(str,cmd)),report=str(dest),sha256=sha(dest),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
   if validator=='compare_factor_variance.py':
    detail=json.loads(dest.read_text());assert p.returncode==1 and detail['configurations']==144 and len(detail['failures'])==10 and detail['field_failures']==dict(history=6,transform=8),r['references'][-1]
    r['retained_variance_failures']=detail['failures']
   elif validator=='compare_factor_counts.py':
    detail=json.loads(dest.read_text());baseline=json.loads((ROOT/'validation/results/factor_counts/reference_factor_counts_driver_checked.json').read_text())
    assert p.returncode==1 and detail['configurations']==432
    old={(v['case'],key)for v in baseline['records']for key in v['differences']};new={(v['case'],key)for v in detail['records']for key in v['differences']};assert new<=old,sorted(new-old)
    r['retained_count_failures']=detail['failures']
   else:assert p.returncode==0,r['references'][-1]
   print(name,p.stdout,flush=True)
  r['status']='complete_with_retained_failures';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete_with_retained_failures';save();print('factor variance validation complete; strict numerical failures retained',flush=True)




if __name__=='__main__':main()
