"""Incrementally import the pinned LAPACK DSYEV closure, preserving adapted files."""
from pathlib import Path
import argparse,hashlib,io,json,re,tarfile,urllib.request
from import_svd_lapack import URL,SHA256,statements

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);args=ap.parse_args()
 blob=args.archive.read_bytes() if args.archive else urllib.request.urlopen(URL,timeout=60).read();assert hashlib.sha256(blob).hexdigest()==SHA256
 root=Path(__file__).resolve().parents[1];target=root/'vendor/lapack-svd'
 existing=json.loads((target/'PROVENANCE.json').read_text());names=dict(existing['definitions']);names.update(json.loads((target/'EIGH-PROVENANCE.json').read_text())['new_definitions']);initial=dict(names)
 with tarfile.open(fileobj=io.BytesIO(blob)) as archive:files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
 def choose(name):
  for directory in ['SRC','BLAS/SRC','INSTALL']:
   for suffix in ['.f','.F','.f90','.F90']:
    path='lapack-3.12.0/'+directory+'/'+name.lower()+suffix
    if path in files:return path
  raise RuntimeError('Unresolved LAPACK external '+name)
 selected={};pending=['DSYEV'];symbols=set(names)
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
  result=[line.rstrip() for line in result];assert all(len(line)<=132 or line.lstrip().startswith(('!','#')) for line in result),path
  converted='\n'.join(result).rstrip()+'\n';local=target/'src'/('fsk_svd_'+name.lower()+('.F90' if Path(path).suffix in ['.F','.F90'] else '.f90'))
  if local.exists():assert local.read_text(encoding="utf-8")==converted,('Refuse to overwrite adapted source',local)
  else:local.write_text(converted,encoding="utf-8",newline="\n")
  manifest.append(dict(upstream=path,original_sha256=hashlib.sha256(raw).hexdigest(),local=local.relative_to(root).as_posix(),adapted_sha256_normalized_lf=hashlib.sha256(converted.encode()).hexdigest()))
 assert hashlib.sha256(files['lapack-3.12.0/LICENSE']).hexdigest()==hashlib.sha256((target/'LICENSE').read_bytes()).hexdigest()
 provenance=dict(upstream=dict(url=URL,sha256=SHA256,version='3.12.0',source_url='https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.12.0/SRC/dsyev.f'),root='DSYEV',new_definitions={key:value for key,value in names.items() if key not in initial},reused_definitions=initial,files=manifest,license='LICENSE',license_sha256=hashlib.sha256((target/'LICENSE').read_bytes()).hexdigest(),adaptations=['Complete transitive EXTERNAL closure for DSYEV; existing namespaced dependencies reused unchanged.','Fixed source converted to free form; comments and literals retained.','New identifiers use fsk_svd_ namespace; existing DGEMV/DGER call-site adapter routes retained.'])
 (target/'PINVH-PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n');print('Imported DSYEV closure:',len(manifest),'new files;',len(names)-len(initial),'new definitions',flush=True)

if __name__=='__main__':main()
