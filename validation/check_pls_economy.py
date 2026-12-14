"""PLSSVD raw parity, shared cross-decomposition regressions, and bounded memory."""
from pathlib import Path
import ctypes,hashlib,json,os,shutil,stat,subprocess,sys,tempfile,time,warnings
import build_pls_economy as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.cross_decomposition import PLSSVD
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha
class Counters(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-pls-economy-')
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:
   proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode==0,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 run([sys.executable,ROOT/'validation/compare_pls_economy.py','--executable',bins['reference_pls_economy_driver'],'--report',OUT/'direct.json'],'direct')
 direct=json.loads((OUT/'direct.json').read_text());assert not any('native' in d['field'] for d in direct['differences'])
 # Override only the output directory of existing, unchanged Source validators.
 code="import sys;from pathlib import Path;sys.path.insert(0,'validation');import compare_cross_decomposition as v;v.RESULTS=Path("+repr(str(OUT/'retained'))+");sys.argv=['compare_cross_decomposition','--executable',"+repr(str(bins['reference_cross_decomposition_driver']))+",'--report',"+repr(str(OUT/'retained.json'))+"];v.main()"
 run([sys.executable,'-c',code],'retained')
 code="import sys,json;from pathlib import Path;sys.path.insert(0,'validation');import compare_cross_vector as v;v.OUT=Path("+repr(str(OUT/'vector'))+");v.OUT.mkdir(exist_ok=True);r=v.oracle();Path("+repr(str(OUT/'vector_source.json'))+").write_text(json.dumps(r,indent=2))"
 run([sys.executable,'-c',code],'vector_source')
 run([bins['test_cross_vector'],OUT/'vector/reference.txt'],'vector')
 # Source-rejected requests are checked individually by the same native harness.
 guards=[]
 for rejected in sorted((OUT/'vector').glob('rejected_*.txt')):
  proc=subprocess.run([str(bins['test_cross_vector']),str(rejected)],env=env,text=True,capture_output=True)
  text=proc.stdout+proc.stderr
  assert proc.returncode!=0 and 'fscikit-learn:' in text and not any(x in text for x in ['SIGFPE','SIGSEGV','Fortran runtime error']),(rejected,text)
  guards.append(dict(input_sha256=sha(rejected),file=rejected.name))
 getmem=ctypes.windll.psapi.GetProcessMemoryInfo;getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];memory=[]
 for orientation in ['wide_y','wide_x']:
  for scale in [False,True]:
   n=8;large=32768;i=np.arange(1,n+1)[:,None];j=np.arange(1,large+1)[None,:]
   wide=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i)
   small=np.sin(.21*i*np.arange(1,4)[None,:])+.17*i+.05*np.arange(1,4)[None,:]
   x,y=(small,wide) if orientation=='wide_y' else (wide,small);p=x.shape[1];q=y.shape[1];qx=x[:3];qy=y[:3];k=2
   model=PLSSVD(n_components=k,scale=scale);fx,fy=model.fit_transform(x,y);zx,zy=model.transform(qx,qy)
   expected=[model._x_mean,model._y_mean,model._x_std,model._y_std,model.x_weights_,model.y_weights_,fx,fy,zx,zy]
   with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
    inp.write(f'{n} {p} {q} 3 {k} {int(scale)} 2\n'+'\n'.join(' '.join(map(str,a.ravel(order='F'))) for a in [x,y,qx,qy])+'\n');inp.seek(0)
    proc=subprocess.Popen([str(bins['reference_pls_economy_driver'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env);peak=0
    while proc.poll() is None:
     c=Counters();c.cb=ctypes.sizeof(c)
     if getmem(int(proc._handle),ctypes.byref(c),c.cb):peak=max(peak,c.PeakWorkingSetSize)
     time.sleep(.005)
    _,stderr=proc.communicate();assert proc.returncode==0,stderr;out.seek(0);rows=out.read().splitlines()
   assert len(rows)==12 and list(map(int,rows[1].split()))==[p,q,2]
   errors=[]
   for line,want in zip(rows[2:],expected):
    actual=np.fromstring(line,sep=' ');want=np.asarray(want).ravel(order='F');np.testing.assert_allclose(actual,want,rtol=3.e-7,atol=3.e-7)
    errors.append(float(np.max(abs(actual-want)/(1+abs(want)),initial=0)))
   assert 0<peak<256*1024**2,(orientation,scale,peak)
   memory.append(dict(orientation=orientation,scale=scale,features=p,targets=q,peak_working_set_bytes=peak,max_scaled_error=max(errors),former_target_square_bytes=q*q*8))
 assert all(sha(p)==h for p,h in package['inputs'].items())
 retained=json.loads((OUT/'retained.json').read_text());vector=json.loads((OUT/'vector_source.json').read_text())
 inputs=[Path(__file__),ROOT/'validation/compare_pls_economy.py',ROOT/'validation/compare_cross_decomposition.py',ROOT/'validation/compare_cross_vector.py']
 report=dict(status='validated_with_source_differences' if direct['differences'] else 'passed',native_suites=package['tests'],direct={k:v for k,v in direct.items() if k!='differences'},retained_groups=len(retained['checks']),vector=vector,rejection_guards=guards,memory=memory,inputs={str(p):sha(p) for p in inputs},evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
