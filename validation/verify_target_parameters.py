"""Audit frozen target-matrix profiles and exact controlled cleanup."""
from pathlib import Path
import argparse, ast, hashlib, json, subprocess, sys
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT/'validation'))
from verify_svr_composition import stored

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
 out=ROOT/'validation/results/target_parameters'
 if a.after_cleanup:
  v=read(out/'verification.json');c=read(out/'cleanup.json');assert c['complete']
  assert sha(out/'verification_before_cleanup.json')==c['pre_verification_sha256']
  assert {r['path'] for r in c['executables']}==set(v['executables'])
  for r in c['executables']:
   assert r==v['executables'][r['path']] and not Path(r['path']).exists()
  for p,d in v['retained_sha256'].items():assert sha(p)==d,p
  assert sum(r['stored_bytes'] for r in c['executables'])==c['stored_bytes_recovered']
  v['after_cleanup']=True;(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
  print('Target parameters post-cleanup PASS');return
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
  assert len(v['native'])==7 and all(r['returncode']==0 for r in v['native'])
  for path,digest in v['inputs_sha256'].items():artifact(path,digest)
  for path,digest in v['objects'].items():artifact(path,digest)
  assert len(v['guards'])==4 and all(r['returncode'] and r['expected'] in r['stdout'] for r in v['guards'])
  for b in v['binaries'].values():artifact(b['path'],b['sha256'])
  r=v['comparison'];artifact(r['path'],r['sha256']);c=read(r['path'])
  assert c['passed'] and not c['failures'] and c['configurations']==576
  assert c['accepted']>=500 and c['accepted']+c['rejected']==576
  for run in c['native_runs']:artifact(run['path'],run['sha256'])
  for path,digest in c['inputs_sha256'].items():artifact(path,digest)
  maximum=0.
  for row in c['records']:
   assert row['passed'] and (len(row['checks']) in [0,4] if row['source_exception'] else len(row['checks'])==9)
   for check in row['checks']:
    assert check['passed'];maximum=max(maximum,max(abs(x-y) for x,y in zip(check['actual'],check['expected'])))
  summary[profile]=dict(configurations=576,accepted=c['accepted'],rejected=c['rejected'],groups=c['groups'],native=7,guards=4,max_absolute_source_error=maximum)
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
  old=subprocess.run(['git','show','9ec50c0:'+path],capture_output=True,check=True).stdout
  assert old.replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
  unchanged.append(path)
 assert len(unchanged)==288
 original=read(out/'diagnostic_attempt1.json');assert original['returncode']!=0 and len(original['failures'])==485
 for p,d in original['inputs_sha256'].items():
  if Path(p)==ROOT/'validation/compare_target_parameters.py':p=out/'initial_compare_target_parameters.py'
  artifact(p,d)
 diagnostic=read(out/'diagnostic_final.json');assert diagnostic['passed'] and diagnostic['configurations']==576
 for p,d in diagnostic['inputs_sha256'].items():artifact(p,d)
 for run in diagnostic['native_runs']:artifact(run['path'],run['sha256'])
 for old,new in zip(original['records'],diagnostic['records']):
  if old['passed']:assert [c['expected'] for c in old['checks']]==[c['expected'] for c in new['checks']]
 earlier=read(out/'diagnostic_rejection_message.json');assert len(earlier['failures'])==12
 for p,d in earlier['inputs_sha256'].items():
  if Path(p)==ROOT/'validation/compare_target_parameters.py':p=out/'rejection_message_compare_target_parameters.py'
  elif Path(p)==out/'reference_oracles.json':p=out/'reference_oracles_before_rejection_message.json'
  artifact(p,d)
 for run in earlier['native_runs']:artifact(run['path'],run['sha256'])
 oracle=read(out/'reference_oracles.json');assert oracle['versions']['sklearn']=='1.6.1'
 before=read(out/'reference_oracles_before_rejection_message.json');migration=read(out/'oracle_migration.json')
 assert before['records']==oracle['records'] and before['versions']==oracle['versions']
 assert sha(out/'reference_oracles_before_rejection_message.json')==migration['before_sha256']
 assert sha(out/'reference_oracles.json')==migration['after_sha256']
 def generator(p):
  tree=ast.parse(Path(p).read_text());nodes=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name in ['configurations','fixture','transformer','source']]
  assert len(nodes)==4
  return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False).encode()).hexdigest()
 assert generator(out/'rejection_message_compare_target_parameters.py')==generator(ROOT/'validation/compare_target_parameters.py')==migration['generator_ast_sha256']
 assert sha(out/'rejection_message_compare_target_parameters.py')==migration['old_helper_sha256']
 assert sha(ROOT/'validation/compare_target_parameters.py')==migration['new_helper_sha256']
 for p,d in oracle['inputs_sha256'].items():artifact(p,d)
 diagnostic_work=Path((out/'workspace.txt').read_text().strip())
 for p in diagnostic_work.glob('*.exe'):artifact(str(p),sha(p))
 artifact(__file__,sha(__file__))
 for p in out.rglob('*'):
  if p.is_file() and p.name not in ['verification.json','cleanup.json']:retained[str(p.resolve())]=sha(p)
 (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summary,
  baseline='9ec50c0',unchanged_native=unchanged,interfaces_match_actual_package=True,
  executables=executables,retained_sha256=retained),indent=2)+'\n')
 print('Target parameters audit PASS',summary,'executables',len(executables))
if __name__=='__main__':main()
