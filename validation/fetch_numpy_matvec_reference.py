"""Restore the pinned, validation-only NumPy dispatch source after cache cleanup."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parents[1]

def main():
 record=json.loads((ROOT/'validation/numpy_matvec_reference.json').read_text())
 target=(ROOT/record['local']).resolve();folder=(ROOT/'validation/results/tools').resolve()
 assert target.parent==folder and target.name=='numpy-v2.2.6-cblasfuncs.c'
 assert record['url']=='https://raw.githubusercontent.com/numpy/numpy/v2.2.6/numpy/_core/src/common/cblasfuncs.c'
 if target.exists():payload=target.read_bytes()
 else:payload=urllib.request.urlopen(record['url']).read()
 assert hashlib.sha256(payload).hexdigest()==record['sha256'],'NumPy reference source hash mismatch'
 if not target.exists():
  folder.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
 print('Pinned NumPy matvec reference verified:',record['sha256'])

if __name__=='__main__':main()
