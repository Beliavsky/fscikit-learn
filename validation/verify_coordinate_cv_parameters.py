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
 out=ROOT/'validation/results/coordinate_cv_parameters'
 if a.after_cleanup:
  v=read(out/'verification.json');c=read(out/'cleanup.json');assert c['complete']
  assert sha(out/'verification_before_cleanup.json')==c['pre_verification_sha256']
  assert {r['path'] for r in c['executables']}==set(v['executables'])
  for r in c['executables']:
   assert r==v['executables'][r['path']] and not Path(r['path']).exists()
  for p,d in v['retained_sha256'].items():assert sha(p)==d,p
  assert sum(r['stored_bytes'] for r in c['executables'])==c['stored_bytes_recovered']
  v['after_cleanup']=True;(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
  print('Coordinate CV parameters post-cleanup PASS');return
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
  for path,digest in v['objects'].items():artifact(path,digest)
  assert len(v['guards'])==5 and all(r['returncode'] and r['expected'] in r['stdout'] for r in v['guards'])
  for b in v['binaries'].values():artifact(b['path'],b['sha256'])
  r=v['comparison'];artifact(r['path'],r['sha256']);c=read(r['path'])
  assert c['passed'] and not c['failures'] and c['configurations']==144 and c['groups']==2304
  for path,digest in c['inputs_sha256'].items():artifact(path,digest)
  maximum=0.
  for row in c['records']:
   assert row['passed'] and len(row['checks'])==16
   for check in row['checks']:
    assert check['passed'];maximum=max(maximum,max(abs(x-y) for x,y in zip(check['actual'],check['expected'])))
  summary[profile]=dict(configurations=144,groups=2304,native=10,guards=5,max_absolute_source_error=maximum)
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
  old=subprocess.run(['git','show','673ee87:'+path],capture_output=True,check=True).stdout
  assert old.replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
  unchanged.append(path)
 assert len(unchanged)==288
 diagnostic=read(out/'diagnostic_final.json');assert diagnostic['passed'] and diagnostic['configurations']==144
 for p,d in diagnostic['inputs_sha256'].items():artifact(p,d)
 first=read(out/'reference_oracles_initial.json');current=read(out/'reference_oracles.json')
 assert len(first['records'])==len(current['records'])==144
 for a,b in zip(first['records'],current['records']):
  assert a['case']==b['case']
  for i,(x,y) in enumerate(zip(a['expected'],b['expected'])):assert y==x or (i in [3,14] and y==x*2)
 for p,d in current['inputs_sha256'].items():artifact(p,d)
 coefficient_attempt=read(out/'diagnostic_corrected.json');assert coefficient_attempt['returncode']==0 and len(coefficient_attempt['failures'])==24
 assert [[c['expected'] for c in r['checks']] for r in coefficient_attempt['records']]==[[c['expected'] for c in r['checks']] for r in diagnostic['records']]
 unavailable=[]
 for filename,expected_failed in [('initial_binary.json',True),('coefficient_order_binary.json',False)]:
  old=read(out/filename)
  if Path(old['path']).exists():artifact(old['path'],old['sha256'])
  else:unavailable.append(old)
 compression=read(out/'archive_compression.json');assert compression['complete'] and len(compression['files'])==40
 assert compression['stored_bytes_saved']==sum(v['stored_before']-v['stored_after'] for v in compression['files'])
 for v in compression['files']:artifact(v['path'],v['sha256'])
 diagnostic_work=Path((out/'workspace.txt').read_text().strip())
 for p in diagnostic_work.glob('*.exe'):artifact(str(p),sha(p))
 artifact(__file__,sha(__file__))
 for p in out.rglob('*'):
  if p.is_file() and p.name not in ['verification.json','cleanup.json']:retained[str(p.resolve())]=sha(p)
 (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summary,
  baseline='673ee87',unchanged_native=unchanged,interfaces_match_actual_package=True,
  executables=executables,retained_sha256=retained,unavailable_historical_binaries=unavailable,archive_compression_bytes_saved=compression['stored_bytes_saved']),indent=2)+'\n')
 print('Coordinate CV parameters audit PASS',summary,'executables',len(executables))
if __name__=='__main__':main()
