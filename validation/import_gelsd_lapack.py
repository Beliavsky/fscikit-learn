"""Incrementally import the pinned LAPACK DGELSD closure, preserving adapted files."""
from pathlib import Path
import argparse,hashlib,io,json,re,tarfile,urllib.request
from import_svd_lapack import URL,SHA256,statements

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);args=ap.parse_args()
 blob=args.archive.read_bytes() if args.archive else urllib.request.urlopen(URL,timeout=60).read();assert hashlib.sha256(blob).hexdigest()==SHA256
 root=Path(__file__).resolve().parents[1];target=root/'vendor/lapack-svd'
 existing=json.loads((target/'PROVENANCE.json').read_text());names=dict(existing['definitions'])
 names.update(json.loads((target/'EIGH-PROVENANCE.json').read_text())['new_definitions'])
 names.update(json.loads((target/'GELSS-PROVENANCE.json').read_text())['new_definitions'])
 names['DGESVD']='fsk_svd_dgesvd';initial=dict(names)
 private=set()
 prior_path=target/'GELSD-PROVENANCE.json'
 prior={v['local']:v['adapted_sha256_normalized_lf'] for v in json.loads(prior_path.read_text())['files']} if prior_path.exists() else {}
 with tarfile.open(fileobj=io.BytesIO(blob)) as archive:files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
 def choose(name):
  for directory in ['SRC','BLAS/SRC','INSTALL']:
   for suffix in ['.f','.F','.f90','.F90']:
    path='lapack-3.12.0/'+directory+'/'+name.lower()+suffix
    if path in files:return path
  raise RuntimeError('Unresolved LAPACK external '+name)
 selected={};pending=['DGELSD'];symbols=set(names)-private
 while pending:
  name=pending.pop()
  if name in symbols:continue
  path=choose(name);raw=files[path];selected[name]=(path,raw)
  for stmt in statements(raw,Path(path).suffix.lower()=='.f90'):
   for match in re.finditer(r'\b(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(',stmt,re.I):symbols.add(match.group(1).upper())
   for match in re.finditer(r'^\s*(?:MODULE|INTERFACE)\s+(?!PROCEDURE\b)(\w+)',stmt,re.I):symbols.add(match.group(1).upper())
   if re.match(r'EXTERNAL\b',stmt,re.I):pending.extend(dep.upper() for dep in re.findall(r'\w+',stmt)[1:] if dep.upper() not in symbols)
   match=re.match(r'USE\s+(\w+)',stmt,re.I)
   if match and match.group(1).upper() not in ['OMP_LIB','ISO_FORTRAN_ENV','IEEE_ARITHMETIC']:pending.append(match.group(1).upper())
 names.update({name:'fsk_svd_'+name.lower() for name in symbols if name not in names})
 def rename(code):
  return re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\b[A-Za-z]\w*\b",lambda m:names.get(m.group().upper(),m.group()) if m.group()[0] not in "'\"" else m.group(),code)
 manifest=[]
 for name,(path,raw) in sorted(selected.items()):
  result=[];last=None;free=Path(path).suffix.lower()=='.f90'
  for line in raw.decode().splitlines():
   if free:result.append(line if line.lstrip().startswith(('!','#')) else rename(line));continue
   if not line:result.append('');continue
   if line[0]=='#':result.append(line);continue
   if line[0] in '*cC!':result.append('!'+line[1:]);continue
   payload=rename(line[6:72].rstrip())
   if not payload.strip():result.append('');continue
   if len(line)>5 and line[5] not in ' 0':
    assert last is not None;result[last]+=' &';result.append('  & '+payload.lstrip())
   else:result.append('  '+line[:5].strip()+' '+payload.lstrip())
   last=len(result)-1
  result=[line.rstrip() for line in result];wrapped=[]
  for line in result:
   while len(line)>132 and not line.lstrip().startswith(('!','#')):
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
    assert positions,path
    cut=max(positions);wrapped.append(line[:cut+1].rstrip()+' &');line='  & '+line[cut+1:].lstrip()
   wrapped.append(line)
  result=wrapped;assert all(len(line)<=132 or line.lstrip().startswith(('!','#')) for line in result),path
  converted='\n'.join(result).rstrip()+'\n';local=target/'src'/(names[name]+('.F90' if Path(path).suffix in ['.F','.F90'] else '.f90'))
  if name=='DGELSD':
   old_call="CALL fsk_svd_dlaset( 'F', MINMN, 1, ZERO, ZERO, S, 1 )"
   assert converted.count(old_call)==1
   converted=converted.replace(old_call,"CALL fsk_svd_dlaset( 'F', MINMN, 1, ZERO, ZERO, S, MAX(1, MINMN) )",1)
  if local.exists():
   normalized=local.read_bytes().replace(b'\r\n',b'\n')
   assert normalized==converted.encode() or hashlib.sha256(normalized).hexdigest()==prior.get(local.relative_to(root).as_posix()),str(local)
  local.write_text(converted,encoding='utf-8',newline='\n')
  manifest.append(dict(upstream=path,original_sha256=hashlib.sha256(raw).hexdigest(),local=local.relative_to(root).as_posix(),adapted_sha256_normalized_lf=hashlib.sha256(converted.encode()).hexdigest()))
 assert hashlib.sha256(files['lapack-3.12.0/LICENSE']).hexdigest()==hashlib.sha256((target/'LICENSE').read_bytes()).hexdigest()
 provenance=dict(upstream=dict(url=URL,sha256=SHA256,version='3.12.0',source_url='https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.12.0/SRC/dgelsd.f'),root='DGELSD',new_definitions={key:value for key,value in names.items() if key not in initial or value!=initial[key]},reused_definitions=initial,files=manifest,license='LICENSE',license_sha256=hashlib.sha256((target/'LICENSE').read_bytes()).hexdigest(),adaptations=['DGELSD reuses existing SciPy-compatible private QR/bidiagonal norm callers; shared dependencies remain unchanged.','All-zero singular-vector DLASET leading dimension corrected from 1 to MAX(1,MINMN); its contiguous first-column writes are identical, with valid bounds.','Fixed source converted to free form; comments and literals retained.','New identifiers use fsk_svd_ namespace; existing DGEMV/DGER call-site adapter routes retained.'])
 (target/'GELSD-PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n');print('Imported DGELSD closure:',len(manifest),'new files;',len(provenance['new_definitions']),'new definitions',flush=True)

if __name__=='__main__':main()
