"""Restore hash-pinned, validation-only OpenBLAS covariance references."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parents[1]

def main():
 record=json.loads((ROOT/'validation/ridge_covariance_reference.json').read_text())
 assert record['version']=='0.3.29' and record['target']=='SkylakeX'
 folder=(ROOT/'validation/results/tools/openblas-covariance').resolve()
 for source in record['files']:
  target=(ROOT/source['local']).resolve();assert target.is_relative_to(folder)
  assert source['url']=='https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v0.3.29/'+source['file']
  payload=target.read_bytes() if target.exists() else urllib.request.urlopen(source['url']).read()
  assert hashlib.sha256(payload).hexdigest()==source['sha256'],source['file']
  if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
 print('Pinned covariance references verified:',len(record['files']))

if __name__=='__main__':main()
