"""Stream existing mutable FastICA oracle; retain compact differences, not full arrays."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import compare_fastica_state as ref
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();cases=list(ref.fixtures());differences=[];groups=0;fits=0;digest=hashlib.sha256()
 for start in range(0,len(cases),32):
  chunk=cases[start:start+32];payload=''.join(ref.request(c) for c in chunk);digest.update(payload.encode());expected=[ref.source(c) for c in chunk]
  proc=subprocess.run([str(a.executable)],input=payload,text=True,capture_output=True,check=True);rows=iter(proc.stdout.splitlines())
  for j,(c,want) in enumerate(zip(chunk,expected)):
   assert next(rows)==f'CASE {j+1}'
   for repeat,target in enumerate(want['fits']):
    fits+=1
    for field in ['meta','whitening','unmixing','sources','mean']:
     actual=np.fromstring(next(rows),sep=' ');expected_field=np.asarray(target[field]);groups+=1
     passed=actual.shape==expected_field.shape and (np.array_equal(actual,expected_field) if field=='meta' else np.allclose(actual,expected_field,rtol=3.e-8,atol=3.e-8,equal_nan=True))
     if not passed:differences.append(dict(index=c['index'],repeat=repeat,field=field))
   normal=np.fromstring(next(rows),sep=' ');raw=list(map(int,next(rows).split()));groups+=2
   assert np.allclose(normal,want['normal'],rtol=3.e-15,atol=3.e-15) and raw==want['raw'],('RNG mismatch',c['index'])
  assert next(rows,None) is None
 report=dict(configurations=len(cases),fits=fits,groups=groups,exact_rng=True,strict_parity=not differences,difference_groups=len(differences),differences=differences,validator_sha256=sha(__file__),reference_validator_sha256=sha(ref.__file__),executable_sha256=sha(a.executable),input_sha256=digest.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
