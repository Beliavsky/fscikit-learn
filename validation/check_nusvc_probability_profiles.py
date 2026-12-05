"""Checked/scoped-O3 NuSVC calibration, actual Source support semantics and prior SVM regression."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True);ap.add_argument('--work-dir',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[1];work=a.work_dir.resolve();deps=a.deps.resolve();work.mkdir(parents=True,exist_ok=True)
 assert work.is_relative_to(Path(os.environ['TEMP']).resolve()) and work.parent.name.startswith('fsklearn-nusvc-probability-')
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH'];os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 modules=['sklearn_nu_classification','sklearn_svm']
 tests=['test_nusvc_probability','test_nusvc','test_nusvc_sparse','test_nusvc_precomputed','test_svm','test_svc_weighted','test_svc_sparse','test_svc_precomputed','test_svc_probability','test_svm_regression','test_one_class_svm','test_kernel_svm_sparse']
 assert all((root/'test'/(name+'.f90')).is_file() for name in tests)
 drivers=['reference_nusvc_probability_driver','reference_nusvc_libsvm_driver','reference_nusvc_sparse_driver','reference_nusvc_driver','reference_svc_probability_driver']
 files=[*[root/'src'/(name+'.f90') for name in modules],*[root/'test'/(name+'.f90') for name in tests],*[root/'app'/(name+'.f90') for name in drivers],root/'example/nusvc_probability.f90',*list((root/'validation').glob('*.py')),*list(deps.iterdir()),root/'LICENSE',root/'THIRD_PARTY_NOTICES.md',fc,Path(sys.executable)]
 frozen={str(p.resolve()):sha(p) for p in files if p.is_file()};result=dict(profile=a.profile,status='running',inputs_sha256=frozen,objects_sha256={},binaries={},native=[],audits={},guards=[])
 def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
 def run(command,**kw):return subprocess.run(list(map(str,command)),stdin=subprocess.DEVNULL,**kw)
 save();objects=[];flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(work),'-I'+str(deps),'-J'+str(work)];checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
 for name in modules:
  obj=work/(name+'.o');mode=checked if a.profile=='checked' else ['-O3','-funroll-loops']
  run([fc,*flags,*mode,'-c',root/'src'/(name+'.f90'),'-o',obj],check=True);objects.append(obj);result['objects_sha256'][str(obj)]=sha(obj);save()
 for folder,names in [('test',tests),('example',['nusvc_probability']),('app',drivers)]:
  for name in names:
   exe=work/(name+'.exe');run([fc,*flags,*checked,root/folder/(name+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],check=True)
   result['binaries'][name]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
   if folder!='app':
    p=run([exe],capture_output=True,text=True);result['native'].append(dict(program=name,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();print(a.profile,name,p.returncode,flush=True);assert p.returncode==0,result['native'][-1]
 for mode in ['unfitted','disabled','toggled','seed']:
  p=run([result['binaries']['test_nusvc_probability']['path'],mode],capture_output=True,text=True)
  record=dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr);result['guards'].append(record);save()
  assert p.returncode!=0 and 'fscikit-learn:' in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error']),record
 for key,script,driver in [('probability','compare_nusvc_probability.py',drivers[0]),('libsvm','compare_nusvc_libsvm.py',drivers[1]),('csr','compare_nusvc_sparse.py',drivers[2]),('legacy','compare_nusvc.py',drivers[3]),('svc_probability','compare_svc_probability.py',drivers[4])]:
  report=a.report.with_name(a.report.stem+'_'+key+'.json');p=run([sys.executable,root/'validation'/script,'--executable',result['binaries'][driver]['path'],'--report',report]);data=json.loads(report.read_text())
  result['audits'][key]=dict(path=str(report.resolve()),sha256=sha(report));save();assert p.returncode==0
  assert not data.get('failures',data.get('gaps',[]))
 assert frozen=={p:sha(p) for p in frozen},'NuSVC probability validation inputs changed'
 result['status']='complete';save()
if __name__=='__main__':main()
