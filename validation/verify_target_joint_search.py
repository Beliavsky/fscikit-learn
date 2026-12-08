"""Audit frozen target-matrix profiles and exact controlled cleanup."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT/'validation'))
from verify_svr_composition import stored

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
 out=ROOT/'validation/results/target_joint_search'
 if a.after_cleanup:
  v=read(out/'verification.json');c=read(out/'cleanup.json');assert c['complete']
  assert sha(out/'verification_before_cleanup.json')==c['pre_verification_sha256']
  assert {r['path'] for r in c['executables']}==set(v['executables'])
  for r in c['executables']:
   assert r==v['executables'][r['path']] and not Path(r['path']).exists()
  for p,d in v['retained_sha256'].items():assert sha(p)==d,p
  assert sum(r['stored_bytes'] for r in c['executables'])==c['stored_bytes_recovered']
  v['after_cleanup']=True;(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
  print('Joint target search post-cleanup PASS');return
 terminal=read(out/'terminal.json');assert len(terminal)==3 and all(v['returncode']==0 for v in terminal)
 retained={};executables={};summary={}
 owned=[Path((out/name).read_text().strip()).resolve() for name in ["workspace.txt","final_workspace.txt"]]
 def artifact(p,d):
  p=str(Path(p).resolve())
  assert sha(p)==d,p
  if Path(p).suffix=='.exe' and any(Path(p).resolve().is_relative_to(folder) for folder in owned):
   executables[p]=dict(path=p,sha256=d,bytes=Path(p).stat().st_size,stored_bytes=stored(p))
  else:retained[p]=d
 for profile in ['checked','optimized']:
  p=out/(profile+'.json');v=read(p);assert v['status']=='complete'
  assert len(v['native'])==10 and all(r['returncode']==0 for r in v['native'])
  for path,digest in v['inputs_sha256'].items():artifact(path,digest)
  for p,d in v['objects'].items():artifact(p,d)
  assert len(v['guards'])==4 and all(r['returncode'] and r['expected'] in r['stdout'] for r in v['guards'])
  for b in v['binaries'].values():artifact(b['path'],b['sha256'])
  r=v['comparison'];artifact(r['path'],r['sha256']);c=read(r['path'])
  assert c['passed'] and not c['failures'] and c['configurations']==88 and c['groups']==704
  for path,digest in c['inputs_sha256'].items():artifact(path,digest)
  maximum=0.
  for row in c['records']:
   assert row['passed'] and len(row['checks'])==8
   for check in row['checks']:
    assert check['passed'];maximum=max(maximum,max(abs(x-y) for x,y in zip(check['actual'],check['expected'])))
  summary[profile]=dict(configurations=88,groups=704,native=10,guards=4,max_absolute_source_error=maximum)
 package=read(out/'package.json');assert package['passed']
 for path,digest in package['inputs_sha256'].items():artifact(path,digest)
 for path,digest in package['artifacts_sha256'].items():artifact(path,digest)
 artifact(out/'package.log',package['log_sha256'])
 work=Path((out/'final_workspace.txt').read_text().strip())
 for module in ['sklearn_search_adapters','sklearn_matrix_models']:
  actual=list((Path(package['workspace'])/'build').rglob(module+'.mod'));assert len(actual)==1
  assert all(sha(actual[0])==sha(work/profile/(module+'.mod')) for profile in summary)
 unchanged=[]
 paths=subprocess.run(['git','ls-files','src'],capture_output=True,text=True,check=True).stdout.splitlines()
 for path in paths:
  if path in ['src/sklearn_matrix_models.f90','src/sklearn_search_adapters.f90']:continue
  old=subprocess.run(['git','show','e9716a2:'+path],capture_output=True,check=True).stdout
  assert old.replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
  unchanged.append(path)
 assert len(unchanged)==288
 diagnostic=read(out/'diagnostic.json');assert diagnostic['passed'] and diagnostic['configurations']==88
 for p,d in diagnostic['inputs_sha256'].items():artifact(p,d)
 oracle=read(out/'reference_oracles.json');assert len(oracle['records'])==88 and oracle['versions']['sklearn']=='1.6.1'
 for p,d in oracle['inputs_sha256'].items():artifact(p,d)
 diagnostic_work=Path((out/'workspace.txt').read_text().strip())
 for p in diagnostic_work.glob('*.exe'):artifact(str(p),sha(p))
 artifact(__file__,sha(__file__))
 for p in out.rglob('*'):
  if p.is_file() and p.name not in ['verification.json','cleanup.json']:retained[str(p.resolve())]=sha(p)
 (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summary,
  baseline='e9716a2',unchanged_native=unchanged,interfaces_match_actual_package=True,
  executables=executables,retained_sha256=retained),indent=2)+'\n')
 print('Joint target search audit PASS',summary,'executables',len(executables))
if __name__=='__main__':main()
