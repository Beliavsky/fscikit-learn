"""Fresh FastICA economy validation with compact reports and owned-build cleanup."""
from pathlib import Path
import ctypes,gzip,json,os,shutil,stat,subprocess,sys,tempfile,time,warnings
import build_ica_economy as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.decomposition import FastICA
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha
class Counters(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ica-economy-')
 binaries={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
 def run(args,label,allowed=(0,)):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode in allowed,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2000:])
 run([sys.executable,ROOT/'validation/compare_ica_factorization.py','--executable',binaries['reference_ica_factor_driver'],'--report',OUT/'factors.json'],'factors')
 run([sys.executable,ROOT/'validation/compare_ica_models.py','--executable',binaries['reference_ica_economy_driver'],'--report',OUT/'models.json'],'models')
 run([sys.executable,ROOT/'validation/compare_ica_state_compact.py','--executable',binaries['reference_fastica_state_driver'],'--report',OUT/'state.json'],'state')
 run([sys.executable,ROOT/'validation/compare_fastica_function.py','--executable',binaries['reference_fastica_function_driver'],'--report',OUT/'function.json','--record-differences'],'function')
 run([sys.executable,ROOT/'validation/check_fastica_invalid_inputs.py','--executable',binaries['reference_fastica_invalid_driver'],'--report',OUT/'guards.json'],'guards')
 getmem=ctypes.windll.psapi.GetProcessMemoryInfo;getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];memory=[]
 for algorithm in [0,1]:
  for whiten in [0,1]:
   n=8;p=32768;k=3;i=np.arange(1,n+1)[:,None];j=np.arange(1,p+1)[None,:]
   x=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i);q=x[:3].copy()
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');model=FastICA(n_components=k,whiten=['unit-variance','arbitrary-variance'][whiten],algorithm=['parallel','deflation'][algorithm],fun='cube',max_iter=1,random_state=0);z=model.fit_transform(x)
   expected=[model.components_,model.mixing_,model.whitening_,model._unmixing,model.mean_,z,model.transform(x),model.transform(q),model.inverse_transform(model.transform(q))]
   with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
    inp.write(f'{n} {p} {k} 3 0 1 0 {algorithm} {whiten} 1 .0001\n'+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n');inp.seek(0)
    proc=subprocess.Popen([str(binaries['reference_ica_economy_driver'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env);peak=0
    while proc.poll() is None:
     c=Counters();c.cb=ctypes.sizeof(c)
     if getmem(int(proc._handle),ctypes.byref(c),c.cb):peak=max(peak,c.PeakWorkingSetSize)
     time.sleep(.005)
    _,stderr=proc.communicate();assert proc.returncode==0,stderr;out.seek(0);rows=out.read().splitlines()
   assert len(rows)==11 and list(map(int,rows[1].split()))==[model.n_iter_,3,1]
   errors=[]
   for line,want in zip(rows[2:],expected):
    actual=np.fromstring(line,sep=' ');want=np.asarray(want).ravel(order='F');np.testing.assert_allclose(actual,want,rtol=3.e-6,atol=3.e-6,equal_nan=True)
    errors.append(float(np.max(abs(actual-want)/(1+abs(want)),initial=0)))
   assert 0<peak<256*1024**2,(algorithm,whiten,peak)
   memory.append(dict(algorithm=algorithm,whiten=whiten,features=p,peak_working_set_bytes=peak,max_scaled_error=max(errors),avoided_feature_square_bytes=p*p*8))
 reports={name:json.loads((OUT/(name+'.json')).read_text()) for name in ['factors','models','state','function','guards']}
 assert reports['state']['exact_rng']
 assert not any(any(word in d.get('diagnostic','') for word in ['SIGFPE','SIGSEGV','Fortran runtime error']) for d in reports['models']['differences'])
 # Keep the legacy functional arrays losslessly compressed; other reports store compact case differences.
 with (OUT/'function.json').open('rb') as inp,gzip.open(OUT/'function.json.gz','wb',compresslevel=9) as out:shutil.copyfileobj(inp,out)
 (OUT/'function.json').unlink()
 assert all(sha(p)==h for p,h in package['inputs'].items())
 summary={name:{k:v for k,v in r.items() if k not in ['differences','inventory','checks']} for name,r in reports.items()}
 validators=[Path(__file__),ROOT/'validation/compare_ica_factorization.py',ROOT/'validation/compare_ica_models.py',ROOT/'validation/compare_ica_state_compact.py',ROOT/'validation/compare_fastica_state.py',ROOT/'validation/compare_fastica_function.py',ROOT/'validation/check_fastica_invalid_inputs.py']
 report=dict(status='validated_with_source_differences' if any(r.get('differences') for r in reports.values()) else 'passed',native_suites=package['tests'],cases=summary,memory=memory,inputs={str(p):sha(p) for p in validators},evidence={name:sha(OUT/name) for name in ['factors.json','models.json','state.json','function.json.gz','guards.json']})
 total=count=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
