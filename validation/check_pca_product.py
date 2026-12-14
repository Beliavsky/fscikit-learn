"""Run direct PCA comparisons and wide-memory checks, then clean owned builds."""
from pathlib import Path
import ctypes, json, os, shutil, stat, subprocess, sys, tempfile, time, warnings
import build_pca_product as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.decomposition import PCA
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha
class Counters(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 work=Path(package['workspace']).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-pca-product-')
 binaries={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 run([sys.executable,ROOT/'validation/compare_pca_product.py','--executable',binaries['reference_pca_product_driver'],'--report',OUT/'products.json'],'products')
 run([sys.executable,ROOT/'validation/compare_pca_economy.py','--executable',binaries['reference_pca_economy_driver'],'--report',OUT/'direct.json'],'direct')
 direct_probe=json.loads((OUT/'direct.json').read_text())
 assert not any('native' in d['field'] for d in direct_probe['differences']), 'Source-accepted fit/response failed natively; retain workspace for diagnosis'
 run([sys.executable,ROOT/'validation/compare_pca_solvers.py','--executable',binaries['reference_pca_solvers_driver'],'--results-dir',OUT],'retained_solvers')
 getmem=ctypes.windll.psapi.GetProcessMemoryInfo;getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
 memory=[]
 for solver in ['full','randomized','auto']:
  for white in [False,True]:
   n=8;p=32768;k=3;i=np.arange(1,n+1)[:,None];j=np.arange(1,p+1)[None,:]
   x=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i);q=x[:3].copy()
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');model=PCA(n_components=k,whiten=white,svd_solver=solver,random_state=0);z=model.fit_transform(x)
   expected=[model.mean_,model.components_,model.singular_values_,model.explained_variance_,model.explained_variance_ratio_,[model.noise_variance_],z,model.transform(x),model.transform(q),model.inverse_transform(model.transform(q))]
   with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
    inp.write(f"{n} {p} 3 {k} {int(white)} 0 {['full','auto','randomized'].index(solver)} .8\n")
    inp.write(' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n');inp.seek(0)
    proc=subprocess.Popen([str(binaries['reference_pca_economy_driver'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env);peak=0
    while proc.poll() is None:
     c=Counters();c.cb=ctypes.sizeof(c)
     if getmem(int(proc._handle),ctypes.byref(c),c.cb):peak=max(peak,c.PeakWorkingSetSize)
     time.sleep(.005)
    _,stderr=proc.communicate();assert proc.returncode==0,stderr;out.seek(0);lines=out.read().splitlines()
   assert len(lines)==13 and lines[2]==model._fit_svd_solver,(len(lines),lines[:3])
   errors=[]
   for line,want in zip(lines[3:],expected):
    got=np.fromstring(line,sep=' ');want=np.asarray(want).ravel(order='F')
    np.testing.assert_allclose(got,want,rtol=2.e-7,atol=2.e-7,equal_nan=True)
    errors.append(float(np.max(abs(got-want),initial=0)))
   assert 0<peak<256*1024**2,(solver,white,peak)
   memory.append(dict(solver=solver,selected_solver=model._fit_svd_solver,whiten=white,features=p,peak_working_set_bytes=peak,max_absolute_error=max(errors),avoided_square_workspace_bytes=p*p*8))
 assert all(sha(p)==h for p,h in package['inputs'].items())
 direct=json.loads((OUT/'direct.json').read_text())
 report=dict(status='passed' if direct['strict_parity'] else 'validated_with_source_differences',native_suites=package['tests'],memory=memory,direct={k:v for k,v in direct.items() if k!='differences'},inputs={str(p):sha(p) for p in [Path(__file__),ROOT/'validation/compare_pca_economy.py',ROOT/'validation/compare_pca_solvers.py',ROOT/'validation/compare_pca_product.py']},evidence={name:sha(OUT/name) for name in ['products.json','direct.json','pca_solvers_checked.json','pca_solvers_invalid_checked.json']})
 baseline=ROOT/'validation/results/pca_economy/direct.json'
 if baseline.exists():
  old=json.loads(baseline.read_text())
  assert old['input_sha256']==direct['input_sha256'] and old['source_sha256']==direct['source_sha256']
  key=lambda d:json.dumps([d['case'],d['field']],sort_keys=True)
  before={key(d) for d in old['differences']};after={key(d) for d in direct['differences']}
  report['baseline_comparison']=dict(baseline_sha256=sha(baseline),before=len(before),after=len(after),resolved=len(before-after),new=len(after-before))
 total=count=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
