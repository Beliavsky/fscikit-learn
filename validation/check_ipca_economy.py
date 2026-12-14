"""IncrementalPCA economy updates, exact reference statistics and compact evidence."""
from pathlib import Path
import ctypes,gzip,json,os,shutil,stat,subprocess,sys,tempfile,time,warnings
import build_ipca_economy as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.decomposition import IncrementalPCA
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha
class Counters(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-ipca-economy-')
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
 def run(args,label,allowed=(0,)):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode in allowed,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 run([sys.executable,ROOT/'validation/compare_ipca_economy.py','--executable',bins['reference_ipca_economy_driver'],'--report',OUT/'direct.json'],'direct')
 run([sys.executable,ROOT/'validation/compare_incremental_pca.py','--executable',bins['reference_incremental_pca_driver'],'--report',OUT/'retained.json'],'retained')
 run([sys.executable,ROOT/'validation/compare_incremental_boundary.py','--executable',bins['reference_incremental_boundary_driver'],'--report',OUT/'boundary.json'],'boundary',(0,1))
 boundary=json.loads((OUT/'boundary.json').read_text());assert not any(any(f in r['differences'] for f in ['acceptance','abnormal_native_exit','fields']) for r in boundary['records'])
 run([sys.executable,ROOT/'validation/compare_ipca_csc_compact.py','--executable',bins['reference_incremental_csc_driver'],'--report',OUT/'csc.json'],'csc')
 run([sys.executable,ROOT/'validation/compare_incremental_probability_fit.py','--executable',bins['reference_ipca_probability_fit_driver'],'--report',OUT/'probability_fit.json'],'probability_fit',(0,1))
 getmem=ctypes.windll.psapi.GetProcessMemoryInfo;getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];memory=[]
 for p in [32768]:
  for white in [False,True]:
   for mode in [0,1]:
    n=12;k=2;b=4;i=np.arange(1,n+1)[:,None];j=np.arange(1,p+1)[None,:];x=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i);q=x[:3].copy();counts=[4,1,7] if mode else []
    model=IncrementalPCA(n_components=k,batch_size=b,whiten=white);expected=[]
    with warnings.catch_warnings():
     warnings.simplefilter('ignore')
     def save():
      z=model.transform(q);expected.append([[model.n_samples_seen_,p,k,getattr(model,'batch_size_',0)],model.components_.copy(),model.mean_.copy(),model.var_.copy(),model.singular_values_.copy(),model.explained_variance_.copy(),model.explained_variance_ratio_.copy(),[model.noise_variance_],model.transform(x),z,model.inverse_transform(z)])
     if not mode:model.fit(x);save()
     else:
      first=0
      for size in counts:model.partial_fit(x[first:first+size]);first+=size;save()
    with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
     inp.write(f'{n} {p} 3 {k} {b} {int(white)} {mode} {len(counts)}\n'+(' '.join(map(str,counts))+'\n' if counts else '')+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n');inp.seek(0)
     proc=subprocess.Popen([str(bins['reference_ipca_economy_driver'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env);peak=0
     while proc.poll() is None:
      c=Counters();c.cb=ctypes.sizeof(c)
      if getmem(int(proc._handle),ctypes.byref(c),c.cb):peak=max(peak,c.PeakWorkingSetSize)
      time.sleep(.005)
     _,stderr=proc.communicate();assert proc.returncode==0,stderr;out.seek(0);rows=out.read().splitlines()
    assert len(rows)==12*len(expected);errors=[]
    for step,fields in enumerate(expected):
     lines=rows[12*step:12*(step+1)];assert lines[0]==f'CASE {step+1}'
     for index,(line,want) in enumerate(zip(lines[1:],fields)):
      actual=np.fromstring(line,sep=' ');want=np.asarray(want).ravel(order='F')
      if index==0:np.testing.assert_array_equal(actual,want)
      else:np.testing.assert_allclose(actual,want,rtol=3.e-6,atol=3.e-6,equal_nan=True)
      finite=np.isfinite(actual)&np.isfinite(want);errors.append(float(np.max(abs(actual[finite]-want[finite])/(1+abs(want[finite])),initial=0)))
    assert 0<peak<256*1024**2,(mode,white,peak)
    memory.append(dict(features=p,whiten=white,mode=mode,states=len(expected),peak_working_set_bytes=peak,max_scaled_error=max(errors),feature_square_bytes=p*p*8))
 direct=json.loads((OUT/'direct.json').read_text());csc=json.loads((OUT/'csc.json').read_text());probability=json.loads((OUT/'probability_fit.json').read_text());retained=json.loads((OUT/'retained.json').read_text())
 # Preserve full legacy diagnostics losslessly, while keeping repeated arrays off disk as plain JSON.
 with (OUT/'boundary.json').open('rb') as inp,gzip.open(OUT/'boundary.json.gz','wb',compresslevel=9) as out:shutil.copyfileobj(inp,out)
 (OUT/'boundary.json').unlink()
 assert all(sha(p)==h for p,h in package['inputs'].items())
 validators=[Path(__file__),ROOT/'validation/compare_ipca_economy.py',ROOT/'validation/compare_ipca_csc_compact.py',ROOT/'validation/compare_incremental_csc.py',ROOT/'validation/compare_incremental_boundary.py',ROOT/'validation/compare_incremental_sparse.py',ROOT/'validation/compare_incremental_pca.py',ROOT/'validation/compare_incremental_probability_fit.py']
 report=dict(status='validated_with_source_differences' if direct['differences'] or boundary['failures'] or csc['failures'] or probability['failures'] else 'passed',native_suites=package['tests'],direct={k:v for k,v in direct.items() if k!='differences'},boundary=dict(configurations=boundary['configurations'],failures=boundary['failures']),csc={k:v for k,v in csc.items() if k!='failures'},probability_fit={k:v for k,v in probability.items() if k!='records'},retained_groups=len(retained['checks']),memory=memory,inputs={str(p):sha(p) for p in validators},evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ['report.json','audit_report.json']})
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs','evidence','probability_fit']},indent=2))
if __name__=='__main__':main()
