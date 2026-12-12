"""Validate optional historical-binary inventory without rebuilding numerical code."""
from pathlib import Path
import hashlib,importlib.util,json,os,stat,subprocess,tempfile
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def main():
 root=Path(__file__).resolve().parents[1];script=root/'validation/check_logistic_response.py'
 spec=importlib.util.spec_from_file_location('inventory_checker',script)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 work=Path(tempfile.mkdtemp(prefix='fsklearn-logistic-response-inventory-')).resolve()
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-logistic-response-inventory-')
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 cases=[]
 try:
  for label,has_exe,has_audit,valid,accepted,included in [
   ('fresh_workspace',False,False,True,True,False),
   ('old_reports_new_workspace',False,True,True,True,False),
   ('owned_baseline',True,True,True,True,True),
   ('missing_provenance',True,False,True,False,False),
   ('changed_executable',True,True,False,False,False)]:
   folder=work/label;build=folder/'build';out=folder/'reports'
   (build/'baseline').mkdir(parents=True);(out/'baseline').mkdir(parents=True)
   exe=build/'baseline/reference_logistic_response_driver.exe';payload=b'non-executable test fixture'
   if has_exe:exe.write_bytes(payload)
   if has_audit:(out/'baseline/input_audit.json').write_text(json.dumps(dict(executable_sha256=hashlib.sha256(payload if valid else b'different').hexdigest())))
   report=dict(binaries={});success=True
   try:result=module.include_baseline_binary(report,build,out)
   except AssertionError:success=False;result=False
   assert success==accepted and result==included,label
   assert bool(report['binaries'])==included,label
   if included:assert report['binaries'][str(exe)]==dict(sha256=sha(exe),bytes=len(payload))
   cases.append(dict(case=label,passed=True))
  source=root/'validation/results/logistic_response'
  result=dict(status='passed',cases=cases,checker_sha256=sha(script),test_sha256=sha(__file__),scope='optional historical inventory only')
  if (source/'report.json').exists():
   original=json.loads((source/'report.json').read_text());key=str(script)
   executed_hash=original['inputs'][key]
   if executed_hash!=sha(script):
    executed=source/'checker_inventory/executed_checker.py';assert sha(executed)==executed_hash
   assert all(sha(p)==h for p,h in original['inputs'].items() if p!=key)
   assert all(sha(p)==h for p,h in original['evidence'].items())
   result.update(executed_checker_sha256=executed_hash,unchanged_numerical_inputs=len(original['inputs'])-1,retained_numerical_evidence=len(original['evidence']))

 finally:
  for p in [work,*work.parents,*work.rglob('*')]:assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,str(p)
  literal=str(work).replace("'","''")
  subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"],check=True)
  assert not work.exists()
 result['workspace_removed']=True
 destination=root/'validation/results/logistic_response_inventory.json'
 destination.parent.mkdir(exist_ok=True,parents=True)
 destination.write_text(json.dumps(result,indent=2)+'\n')
 print('Optional inventory: five cases, unchanged numerical-input/evidence audit and cleanup PASS',flush=True)
if __name__=='__main__':main()
