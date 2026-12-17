"""Private SciPy norm-compatible DSYEV callers from retained LAPACK sources."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[1];target=ROOT/'vendor/lapack-svd'
names={('fsk_svd_'+n):('fsk_svd_ard_'+n) for n in ['dsyev','dsytrd','dsytd2','dlatrd']}
names['fsk_svd_dlarfg']='fsk_svd_theil_dlarfg'
records=[]
for name in ['dsyev','dsytrd','dsytd2','dlatrd']:
 source=target/'src'/('fsk_svd_'+name+'.f90');original=source.read_bytes().replace(b'\r\n',b'\n')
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
 local=target/'src'/('fsk_svd_ard_'+name+'.f90')
 if local.exists():assert local.read_bytes().replace(b'\r\n',b'\n')==text.encode()
 local.write_text(text,encoding='utf-8',newline='\n')
 records.append(dict(source=source.relative_to(ROOT).as_posix(),source_sha256_normalized_lf=hashlib.sha256(original).hexdigest(),local=local.relative_to(ROOT).as_posix(),local_sha256_normalized_lf=hashlib.sha256(text.encode()).hexdigest()))
(target/'ARD-EV-PROVENANCE.json').write_text(json.dumps(dict(files=records,renames=names,license='LICENSE',norm_provenance='NRM2-PROVENANCE.json',adaptations=['Only private identifier renames and free-form continuation wrapping; existing shared routines unchanged.']),indent=2)+'\n')
print('Imported private SciPy-norm ARD EV callers')
