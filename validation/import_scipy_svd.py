"""Reproduce a private SciPy-norm DGESDD entry from the retained LAPACK source."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[1];target=ROOT/'vendor/lapack-svd'
source=target/'src/fsk_svd_dgesdd.f90';original=source.read_bytes().replace(b'\r\n',b'\n')
base=json.loads((target/'PROVENANCE.json').read_text())
item=next(v for v in base['files'] if v['local'].endswith('/fsk_svd_dgesdd.f90'))
assert hashlib.sha256(original).hexdigest()==item['adapted_sha256_normalized_lf']
names={'fsk_svd_dgesdd':'fsk_svd_scipy_dgesdd'}
private=['dgeqrf','dgeqr2','dgelqf','dgelq2','dgebrd','dgebd2','dlabrd','dlarfg']
names.update({'fsk_svd_'+name:'fsk_svd_theil_'+name for name in private})
text=re.sub(r'\bfsk_svd_\w+\b',lambda m:names.get(m.group(),m.group()),original.decode(),flags=re.I)
# Wrap expanded identifiers at existing comma/space separators outside literals.
wrapped=[]
for line in text.splitlines():
 while len(line)>132 and not line.lstrip().startswith('!'):
  positions=[];quote=None;i=0
  while i<min(110,len(line)):
   ch=line[i]
   if quote:
    if ch==quote:
     if i+1<len(line) and line[i+1]==quote:i+=1
     else:quote=None
   elif ch in "'\"":quote=ch
   elif ch in ', ':positions.append(i)
   i+=1
  assert positions
  cut=max(positions);wrapped.append(line[:cut+1].rstrip()+' &');line='  & '+line[cut+1:].lstrip()
 wrapped.append(line)
text='\n'.join(wrapped)+'\n'
assert all(len(line)<=132 or line.lstrip().startswith('!') for line in text.splitlines())
local=target/'src/fsk_svd_scipy_dgesdd.f90'
if local.exists():assert local.read_bytes().replace(b'\r\n',b'\n')==text.encode()
local.write_text(text,encoding='utf-8',newline='\n')
record=dict(upstream=base['upstream'],original=item,source_sha256=hashlib.sha256(original).hexdigest(),
 local=local.relative_to(ROOT).as_posix(),local_sha256_normalized_lf=hashlib.sha256(text.encode()).hexdigest(),renames=names,
 adaptations=['Private entry reuses retained SciPy/OpenBLAS 0.3.28 Householder norm callers; all numerical statements otherwise unchanged.',
 'Existing shared DGESDD and factorization sources are untouched.'],license='LICENSE')
(target/'SCIPY-SVD-PROVENANCE.json').write_text(json.dumps(record,indent=2)+'\n')
print('Imported private SciPy-norm DGESDD')
