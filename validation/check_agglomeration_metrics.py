"""Validate callable hierarchy connectivity and remove only the owned build."""
from pathlib import Path
import json,os,stat,shutil,subprocess,sys,tempfile,warnings
import build_agglomeration_metrics as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes())
 assert package['status']=='passed' and package['tests']==cfg.TESTS
 assert all(sha(p)==h for p,h in package['inputs'].items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 scripts=['check_agglomeration_metrics','compare_agglomeration_metrics','compare_feature_agg_composition','compare_agglomerative_cut','compare_feature_agglomeration','compare_neighbor_graph_search','neighbor_graph_search_reference','check_minibatch_sparse_memory']
 frozen={str(ROOT/'validation'/(s+'.py')):sha(ROOT/'validation'/(s+'.py')) for s in scripts}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 import numpy as np
 from sklearn.cluster import AgglomerativeClustering
 from scipy.sparse import csr_matrix
 guards={}
 for name,message in [('ward','Ward requires Euclidean metric'),('short','matrix callback row count differs from object count'),('nan','matrix callback upper triangle must be finite'),('point_only','unstructured agglomeration metric needs a matrix callback'),('matrix_only','structured agglomeration metric needs a two-vector callback')]:
  run=subprocess.run([str(bins['test_agglomeration_metrics']),name],capture_output=True,text=True,env=env)
  output=run.stdout+run.stderr
  assert run.returncode and message in output and 'fscikit-learn:' in output,(name,output)
  assert not any(t in output for t in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  guards[name]=dict(returncode=run.returncode,output=output)
  x=np.arange(36,dtype=float).reshape(12,3)
  kw=dict(linkage='average',metric=lambda a:np.zeros((len(a),len(a))))
  if name=='ward':kw['linkage']='ward'
  elif name=='short':kw['metric']=lambda a:np.zeros((len(a)-1,len(a)-1))
  elif name=='nan':kw['metric']=lambda a:np.full((len(a),len(a)),np.nan)
  elif name=='point_only':kw['metric']=lambda a,b:float(np.sum(abs(a-b)))
  elif name=='matrix_only':kw['connectivity']=csr_matrix(np.eye(len(x),k=1))
  try:
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');source=AgglomerativeClustering(**kw).fit(x)
  except (ValueError,TypeError,IndexError) as error:guards[name]['source_error']=dict(type=type(error).__name__,message=str(error))
  else:
   assert name=='short' and len(source.children_)!=len(x)-1,(name,source.children_)
   guards[name]['source_correction']=dict(reason='Reject callback output that changes the object count; Source returns an inconsistent tree size',source_children=len(source.children_),source_leaves=source.n_leaves_,input_objects=len(x),labels=source.labels_.tolist())
 records={}
 for script,exe,name in [('compare_agglomeration_metrics','reference_agglomeration_metrics','direct'),('compare_feature_agg_composition','reference_feature_agg_composition','retained_transformers'),('compare_agglomerative_cut','reference_agglomerative_cut_driver','retained_cuts'),('compare_feature_agglomeration','reference_feature_agglomeration_driver','retained_feature'),('compare_neighbor_graph_search','reference_neighbor_graph_search','retained_search')]:
  target=OUT/(name+'.json')
  with (OUT/(name+'.log')).open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(name,(OUT/(name+'.log')).read_text(errors='replace')[-3500:])
  record=json.loads(target.read_bytes())
  assert not record.get('failures',[]) and not record.get('failed_configurations',0)
  records[name]={k:record[k] for k in ['status','configurations','cases','fixtures','accepted','matching_rejections','groups','input_sha256','reference_output_sha256','native_output_sha256','native_returncode','passed','full_cut_cases','partial_cut_cases'] if k in record and not isinstance(record[k],list)}
  for key in ['checks','source_corrections']:
   if key in record:records[name][key]=len(record[key])
  print(name,records[name],flush=True)
 from check_minibatch_sparse_memory import peak_memory
 proc=subprocess.Popen([str(bins['test_agglomeration_metrics']),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 output,error=proc.communicate();peak=peak_memory(proc);limit=96*1024**2
 assert proc.returncode==0 and 0<peak<limit and 'Sparse callable metric memory PASS' in output,(proc.returncode,peak,output,error)
 records['sparse_callable_metric_memory']=dict(peak_working_set_bytes=peak,limit_bytes=limit,dense_connectivity_bytes=4000**2*8)
 (OUT/'memory.json').write_text(json.dumps(dict(records['sparse_callable_metric_memory'],stdout=output,stderr=error,executable_sha256=sha(bins['test_agglomeration_metrics'])),indent=2)+'\n')
 assert all(sha(p)==h for p,h in dict(package['inputs'],**frozen).items())
 assert all(sha(p)==package['binaries'][str(p)]['sha256'] for p in bins.values())
 work=Path(package['workspace']).absolute()
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 assert work.resolve()==work and work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-agglomeration-metrics-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat()
   assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work)
 report=dict(status='passed',profile='bounds-and-FPE-checked',native_suites=cfg.TESTS,guards=guards,comparisons=records,inputs=frozen,package_inputs=len(package['inputs']),cleanup=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print('Agglomerative callable metrics and retained graphs PASS; owned build removed',flush=True)

if __name__=='__main__':main()
