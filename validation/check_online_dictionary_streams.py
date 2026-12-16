"""Dictionary economy initialization and Source Cholesky sparse projection."""
from pathlib import Path
import ctypes,json,os,shutil,stat,subprocess,sys,tempfile,time,warnings
import build_online_dictionary_streams as cfg
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
from check_minibatch_sparse_memory import peak_memory
import numpy as np
from sklearn.decomposition import dict_learning,SparsePCA
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha
class Counters(ctypes.Structure):
 _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
def main():
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 assert all(sha(p)==h for p,h in package['inputs'].items())
 prior=subprocess.run(['git','show','a2ba18f2:src/sklearn_dictionary.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_dictionary.f90').read_text()
 def section(text,start,end=None):
  text=text[text.index(start):]
  return text[:text.index(end)] if end else text
 assert section(prior,'  recursive real(dp) function dictionary_numpy_sum','  subroutine mini_controls(')==section(current,'  recursive real(dp) function dictionary_numpy_sum','  subroutine mini_controls(')
 assert section(prior,'  logical function mini_converged(','  subroutine mini_dictionary_fit(')==section(current,'  logical function mini_converged(','  subroutine mini_dictionary_fit(')
 step=section(current,'  real(dp) function mini_step(','  logical function mini_converged(')
 step=step.replace('    if(associated(self%borrowed_rng))then\n      call update_dictionary(self%components_,x,code,self%a_,self%b_,self%borrowed_rng,self%positive_dict)\n    else\n      rng=self%rng; call update_dictionary(self%components_,x,code,self%a_,self%b_,rng,self%positive_dict); self%rng=rng\n    end if','    rng=self%rng; call update_dictionary(self%components_,x,code,self%a_,self%b_,rng,self%positive_dict); self%rng=rng')
 assert step==section(prior,'  real(dp) function mini_step(','  logical function mini_converged(')
 validators=[Path(__file__)]+[ROOT/'validation'/(name+'.py') for name in ['compare_online_dictionary_streams','compare_dictionary_random_state','compare_dictionary_economy','compare_dictionary_learning','compare_minibatch_dictionary','compare_dictionary_functions','check_dictionary_functions_invalid_inputs','check_minibatch_sparse_memory']]
 frozen={str(p):sha(p) for p in validators}
 baseline=ROOT/'validation/reference_dictionary_economy_differences.json'
 baseline_differences=json.loads(baseline.read_bytes())['differences']
 assert len(baseline_differences)==32
 frozen[str(baseline)]=sha(baseline)
 work=Path(package['workspace']).resolve();assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-online-dictionary-streams-')
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'])
 def run(args,label):
  with (OUT/(label+'.log')).open('w') as log:proc=subprocess.run(list(map(str,args)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert proc.returncode==0,(label,proc.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-2500:])
 guard=subprocess.run([str(bins['test_online_dictionary_streams']),'negative_seed'],cwd=ROOT,env=env,text=True,capture_output=True)
 assert guard.returncode==1 and 'MiniBatchDictionaryLearning seed must be nonnegative' in guard.stdout and 'SIGFPE' not in guard.stderr
 run([sys.executable,ROOT/'validation/compare_online_dictionary_streams.py','--executable',bins['reference_online_dictionary_streams'],'--report',OUT/'direct.json'],'direct')
 run([sys.executable,ROOT/'validation/compare_dictionary_random_state.py','--executable',bins['reference_dictionary_random_state'],'--report',OUT/'batch_streams.json'],'batch_streams')
 run([sys.executable,ROOT/'validation/compare_dictionary_economy.py','--executable',bins['reference_dictionary_economy_driver'],'--report',OUT/'economy.json'],'economy')
 code="import sys;from pathlib import Path;sys.path.insert(0,'validation');import compare_dictionary_learning as v;v.RESULTS=Path("+repr(str(OUT/'retained'))+");sys.argv=['compare_dictionary_learning','--executable-dir',"+repr(str(bins['reference_sparse_dictionary_driver'].parent))+"];v.main()"
 run([sys.executable,'-c',code],'retained')
 code="import sys;from pathlib import Path;sys.path.insert(0,'validation');import compare_minibatch_dictionary as v;v.RESULTS=Path("+repr(str(OUT/'minibatch'))+");sys.argv=['compare_minibatch_dictionary','--executable',"+repr(str(bins['reference_minibatch_dictionary_driver']))+"];v.main()"
 run([sys.executable,'-c',code],'minibatch')
 run([sys.executable,ROOT/'validation/compare_dictionary_functions.py','--executable',bins['reference_dictionary_functions_driver'],'--report',OUT/'functions.json','--allow-roundoff-certificates'],'functions')
 run([sys.executable,ROOT/'validation/check_dictionary_functions_invalid_inputs.py','--executable',bins['reference_dictionary_functions_invalid_driver']],'guards')
 getmem=ctypes.windll.psapi.GetProcessMemoryInfo;getmem.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];memory=[]
 for mode in [0,1]:
  n=8;large=32768;p=large if mode==0 else 3;k=3 if mode==0 else large;m=3;i=np.arange(1,n+1)[:,None];j=np.arange(1,p+1)[None,:]
  x=np.sin(.13*j)*(.1*i)+np.cos(.07*j)*(.01*i*i)+np.sin(.21*j)*(.001*i*i*i);q=x[:m].copy()
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   if mode==0:
    c,d,e,it=dict_learning(x,k,alpha=.2,max_iter=0,method='cd',random_state=0,return_n_iter=True);expected=[[n,p,k,it],c,d,e]
   else:
    model=SparsePCA(n_components=k,alpha=.2,max_iter=0,method='cd',ridge_alpha=.01,random_state=0);z=model.fit_transform(x);t=model.transform(q);expected=[[p,k,model.n_iter_],model.mean_,model.components_,model.error_,z,t,model.inverse_transform(t)]
  with tempfile.TemporaryFile(mode='w+',encoding='utf-8') as inp,tempfile.TemporaryFile(mode='w+',encoding='utf-8') as out:
   inp.write(f'{mode} {n} {p} {k} {m} 0 0 0 .2 .01\n'+' '.join(map(str,x.ravel(order='F')))+'\n')
   if mode==1:inp.write(' '.join(map(str,q.ravel(order='F')))+'\n')
   inp.seek(0);proc=subprocess.Popen([str(bins['reference_dictionary_economy_driver'])],stdin=inp,stdout=out,stderr=subprocess.PIPE,text=True,env=env);peak=0
   while proc.poll() is None:
    counter=Counters();counter.cb=ctypes.sizeof(counter)
    if getmem(int(proc._handle),ctypes.byref(counter),counter.cb):peak=max(peak,counter.PeakWorkingSetSize)
    time.sleep(.005)
   _,stderr=proc.communicate();peak=max(peak,peak_memory(proc));assert proc.returncode==0,stderr;out.seek(0);rows=out.read().splitlines()
  assert len(rows)==len(expected)+1 and rows[0]=='CASE 1';errors=[]
  for index,(line,want) in enumerate(zip(rows[1:],expected)):
   actual=np.fromstring(line,sep=' ');want=np.asarray(want).ravel(order='F')
   if index==0:np.testing.assert_array_equal(actual,want)
   else:np.testing.assert_allclose(actual,want,rtol=3.e-7,atol=3.e-7,equal_nan=True)
   errors.append(float(np.max(abs(actual-want)/(1+abs(want)),initial=0)))
  assert 0<peak<256*1024**2,(mode,peak)
  memory.append(dict(mode=mode,features=p,components=k,peak_working_set_bytes=peak,max_scaled_error=max(errors),former_square_bytes=large*large*8))
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==meta['sha256'] for p,meta in package['binaries'].items())
 direct=json.loads((OUT/'economy.json').read_text());streams=json.loads((OUT/'direct.json').read_text());assert streams['status'] in ['passed','passed_with_roundoff_certificates'] and not streams['failures']
 assert direct['differences']==baseline_differences
 batch_streams=json.loads((OUT/'batch_streams.json').read_bytes());assert not batch_streams['failures']
 retained=json.loads((OUT/'retained/dictionary_learning.json').read_text());mini=json.loads((OUT/'minibatch/minibatch_dictionary.json').read_text());functions=json.loads((OUT/'functions.json').read_text())
 report=dict(status='passed_with_retained_source_differences' if direct['differences'] or functions['certificate_groups'] else 'passed',shared_streams={k:v for k,v in streams.items() if k not in ['records','failures']},batch_streams={k:v for k,v in batch_streams.items() if k not in ['records','failures']},native_suites=package['tests'],direct={k:v for k,v in direct.items() if k!='differences'},retained_groups=len(retained['checks']),minibatch_groups=len(mini['checks']),functions={k:v for k,v in functions.items() if k not in ['configuration_inventory','certificates']},memory=memory,rejection_guards=25,inputs=frozen,evidence={})
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work==Path(package['workspace']).absolute()
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 loose_bytes=0
 for folder in [OUT/'retained',OUT/'minibatch']:
  for p in folder.glob('*.txt'):
   assert p.resolve().parent==folder.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
   loose_bytes+=p.stat().st_size;p.unlink()
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total,loose_bytes=loose_bytes)
 report['evidence']={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'}
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['inputs','evidence','functions']},indent=2))
if __name__=='__main__':main()
