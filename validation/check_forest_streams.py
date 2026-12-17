"""Checked public forest streams, retained warm fits and owned cleanup."""
from pathlib import Path
import hashlib,json,os,re,stat,subprocess,sys
import build_forest_streams as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_forest_streams','compare_forest_streams','compare_forest_warm_start','sklearn_tree_runtime','sklearn_feature_fixtures']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 assert all(sha(p)==h for p,h in frozen.items())
 prior=subprocess.run(['git','show','2c73ff6e:src/sklearn_forest_core.f90'],cwd=ROOT,capture_output=True,check=True).stdout.decode().replace('\r\n','\n')
 current=(ROOT/'src/sklearn_forest_core.f90').read_text();reviewed={}
 names=['forest_classifier_fit','forest_classifier_fit_multi','extra_classifier_fit','extra_classifier_fit_multi','forest_regressor_fit','forest_regressor_fit_multi','extra_regressor_fit','extra_regressor_fit_multi']
 names += ['forest_'+kind+'_fit_'+storage+'_'+target for kind in ['classifier','regressor'] for storage in ['csr','csc'] for target in ['single','multi']]
 names += ['forest_classifier_fit_body','forest_regressor_fit_body']
 for name in names:
  pattern=r'^  subroutine '+name+r'\(.*?^  end subroutine';old=re.search(pattern,prior,re.M|re.S)[0];new=re.search(pattern,current,re.M|re.S)[0]
  reviewed[name]=hashlib.sha256(new.encode()).hexdigest();current=current.replace(new,old)
 assert current==prior,'all non-fitting forest code must remain unchanged'
 bins={Path(p).stem:Path(p) for p in package['binaries']};env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
 results={}
 jobs=[('compare_forest_streams','reference_forest_streams','streams',[]),('compare_forest_warm_start','reference_warm_joint_class_forest_driver','classification',['--kind','classification']),('compare_forest_warm_start','reference_warm_joint_forest_driver','regression',['--kind','regression'])]
 for script,exe,label,extra in jobs:
  with (OUT/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json')),*extra],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-5000:]);results[label]=json.loads((OUT/(label+'.json')).read_bytes());print(label,'PASS',flush=True)
 assert results['streams']['status']=='passed' and all(results[k]['failed_configurations']==0 for k in ['classification','regression'])
 # Retain large deterministic field inventories and hashes without repeated arrays.
 for label in ['classification','regression']:
  for record in results[label]['records']:
   if not record['differences']:
    for side in ['source','native']:
     for key,value in record.get(side,{}).items():
      if isinstance(value,list) and len(value)>128:record[side][key]=dict(length=len(value),sha256_json=hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest())
  (OUT/(label+'.json')).write_text(json.dumps(results[label],indent=2)+'\n')
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for path,meta in package['binaries'].items():
  p=Path(path);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256'];count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for suffix in ['.in','.out']:
  p=OUT/('streams'+suffix);assert p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 report=dict(status='passed',native_suites=cfg.TESTS,non_fitting_module_audit_from='2c73ff6e',reviewed_fit_sha256=reviewed,direct={k:v for k,v in results['streams'].items() if k!='records'},retained={k:{a:b for a,b in results[k].items() if a!='records'} for k in ['classification','regression']},inputs=frozen,cleanup=dict(workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose),evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('Forest streams validated; checked binaries removed',flush=True)
if __name__=='__main__':main()
