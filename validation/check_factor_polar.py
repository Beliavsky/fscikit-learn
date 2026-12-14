"""Checked/O3 economy FactorAnalysis, prior-module comparisons and cleanup."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys,tempfile
from build_factor_polar import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed' and package['tests']==TESTS
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-factor-polar-')
 archive,=list((work/'consumer/build').rglob('libfactor-polar-consumer.a'))
 mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')};includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
 drivers=['reference_factor_polar_driver','reference_factor_economy_driver','reference_factor_counts_driver','reference_factor_state_driver','reference_factor_options_driver']
 scripts=['compare_factor_polar','compare_factor_economy','compare_factor_counts','compare_factor_variance','compare_factor_state','compare_factor_options','check_factor_economy_memory']
 inputs=dict(package['inputs'])
 for p in [Path(sys.executable),Path(__file__),OUT/'baseline_factor_analysis.f90',OUT/'baseline_source.json',*[ROOT/'app'/(n+'.f90') for n in drivers],*[ROOT/'validation'/(n+'.py') for n in scripts]]:inputs[str(p)]=sha(p)
 import importlib
 for name in ['sklearn','numpy','scipy','sklearn.decomposition._factor_analysis','sklearn.utils.extmath','scipy.linalg._decomp_svd','scipy.linalg._flapack','scipy.linalg._fblas','numpy.random.mtrand','numpy.random._mt19937','numpy._core._multiarray_umath']:
  p=Path(importlib.import_module(name).__file__);inputs[str(p)]=sha(p)
 from threadpoolctl import threadpool_info
 for lib in threadpool_info():
  p=Path(lib['filepath']);inputs[str(p)]=sha(p)
 env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 r=dict(status='running',workspace=str(work),inputs=inputs,artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']),profiles={})
 def save():(OUT/'report.json').write_text(json.dumps(r,indent=2)+'\n')
 def run(command,label,allow_report_failure=False):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  if proc.returncode and not allow_report_failure:
   r.update(status='failed',failure_log=label+'.log');save();raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
  return proc.returncode
 save()
 for profile in ['baseline','checked','optimized']:
  folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
  flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
  if profile=='baseline':
   obj=folder/'sklearn_factor_analysis.o';run([FC,*flags,'-c',OUT/'baseline_factor_analysis.f90','-o',obj],profile+'_module');objects.append(obj);r['artifacts'][str(obj)]=sha(obj)
  if profile=='optimized':
   for name in ['sklearn_economy_svd','sklearn_factor_rotation','sklearn_factor_analysis']:
    obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
    assert sha(folder/(name+'.mod'))==sha(mods[name]);objects.append(obj);r['artifacts'][str(obj)]=sha(obj)
  tests=list(TESTS) if profile=='checked' else []
  for name in (TESTS if profile=='optimized' else [])+drivers:
   source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
   run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
   r['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
   if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
  references={}
  for name in ['economy','counts','variance','state']:
   dest=OUT/(profile+'_'+name+'.json');driver='reference_factor_economy_driver' if name=='economy' else 'reference_factor_state_driver' if name=='state' else 'reference_factor_counts_driver'
   command=[sys.executable,ROOT/'validation'/('compare_factor_'+name+'.py'),'--executable',folder/(driver+'.exe'),'--report',dest]
   if name=='economy':command.append('--record-only')
   if name=='state':command+=['--cache',OUT/'source_state_cache.json']
   code=run(command,profile+'_'+name,allow_report_failure=True)
   assert dest.exists(),(name,code)
   data=json.loads(dest.read_text());records=data['records'];assert data['configurations']==len(records)
   assert all(v.get('returncode',0)==0 for v in records),(profile,name,'native rejection')
   references[name]=dict(configurations=data['configurations'],strict_failure_cases=len(data['failures']),report_sha256=sha(dest),returncode=code)
   if profile!='baseline':
    base=json.loads((OUT/('baseline_'+name+'.json')).read_text())
    def fields(v):
     raw=v.get('differences',[])
     return set(raw) if not raw or isinstance(raw[0],str) else {(x.get('repeat',-1),x['field']) for x in raw}
    differences=[dict(case=i,baseline=sorted(map(str,fields(b))),current=sorted(map(str,fields(v))),new=sorted(map(str,fields(v)-fields(b))),resolved=sorted(map(str,fields(b)-fields(v)))) for i,(b,v) in enumerate(zip(base['records'],records)) if fields(b)!=fields(v)]
    references[name]['changed_case_fields']=differences
  if profile!='baseline':
   dest=OUT/(profile+'_polar.json')
   code=run([sys.executable,ROOT/'validation/compare_factor_polar.py','--executable',folder/'reference_factor_polar_driver.exe','--report',dest],profile+'_polar',allow_report_failure=True)
   assert dest.exists(),code
   polar=json.loads(dest.read_text());assert polar['configurations']==150 and all(v['returncode']==0 for v in polar['records'])
   assert not polar['failures'] and len(polar['certificates'])==len(polar['strict_failures'])
   references['polar']=dict(configurations=150,strict_failure_cases=len(polar['strict_failures']),nullspace_certificates=len(polar['certificates']),unexplained_failure_cases=len(polar['failures']),report_sha256=sha(dest),returncode=code)
  if profile!='baseline':
   dest=OUT/(profile+'_memory.json');run([sys.executable,ROOT/'validation/check_factor_economy_memory.py','--executable',folder/'reference_factor_economy_driver.exe','--report',dest],profile+'_memory')
   memory=json.loads(dest.read_text());assert memory['status']=='passed' and len(memory['measurements'])==4
  else:memory=dict(measurements=[])
  r['profiles'][profile]=dict(tests=tests,references=references,memory=memory['measurements']);save()
  print(profile+': corpora compared with raw strict Source differences retained',flush=True)
 assert all(sha(p)==h for p,h in inputs.items())
 assert all(sha(p)==h for p,h in r['artifacts'].items())
 assert all(sha(p)==v['sha256'] for p,v in r['binaries'].items())
 evidence=[p for p in OUT.rglob('*') if p.is_file() and p!=OUT/'report.json'];r['evidence']={str(p):sha(p) for p in evidence};save()
 for p in [work,*work.parents,*work.rglob('*')]:assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,str(p)
 removed=sum(p.stat().st_size for p in work.rglob('*') if p.is_file());literal=str(work).replace("'","''")
 subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"],check=True)
 assert not work.exists() and all(sha(p)==h for p,h in r['evidence'].items())
 failures=any(v['strict_failure_cases'] for name,p in r['profiles'].items() if name!='baseline' for v in p['references'].values())
 r.update(status='compared_with_source_differences' if failures else 'passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
 print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
 try:main()
 except Exception as error:
  p=OUT/'report.json'
  if p.exists():
   r=json.loads(p.read_text());r.update(status='failed',exception=repr(error));p.write_text(json.dumps(r,indent=2)+'\n')
  raise
