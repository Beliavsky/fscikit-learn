"""Add attributed LAPACK 3.12 DGESVD without rewriting adapted dependencies."""
from pathlib import Path
import argparse,hashlib,io,json,re,tarfile,urllib.request
from import_svd_lapack import URL,SHA256,statements

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);a=ap.parse_args()
 blob=a.archive.read_bytes() if a.archive else urllib.request.urlopen(URL,timeout=60).read()
 assert hashlib.sha256(blob).hexdigest()==SHA256
 root=Path(__file__).resolve().parents[1];target=root/'vendor/lapack-svd'
 with tarfile.open(fileobj=io.BytesIO(blob)) as archive:raw=archive.extractfile('lapack-3.12.0/SRC/dgesvd.f').read()
 existing=json.loads((target/'PROVENANCE.json').read_text());names=dict(existing['definitions']);names['DGESVD']='fsk_svd_dgesvd'
 dependencies=set()
 for stmt in statements(raw):
  if re.match(r'EXTERNAL\b',stmt,re.I):dependencies.update(n.upper() for n in re.findall(r'\w+',stmt)[1:])
 assert dependencies<=set(names),sorted(dependencies-set(names))
 def rename(code):
  return re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\b[A-Za-z]\w*\b",lambda m:names.get(m.group().upper(),m.group()) if m.group()[0] not in "'\"" else m.group(),code)
 result=[];last=None
 for line in raw.decode().splitlines():
  if not line:result.append('');continue
  if line[0] in '*cC!':result.append('!'+line[1:]);continue
  payload=rename(line[6:72].rstrip())
  if not payload.strip():result.append('');continue
  if len(line)>5 and line[5] not in ' 0':
   assert last is not None;result[last]+=' &';result.append('  & '+payload.lstrip())
  else:result.append('  '+line[:5].strip()+' '+payload.lstrip())
  last=len(result)-1
 result=[line.rstrip() for line in result];assert all(len(line)<=132 or line.lstrip().startswith('!') for line in result)
 converted='\n'.join(result).rstrip()+'\n';local=target/'src/fsk_svd_dgesvd.f90';local.write_text(converted)
 provenance=dict(upstream=dict(url=URL,sha256=SHA256,version='3.12.0',path='SRC/dgesvd.f',source_url='https://raw.githubusercontent.com/Reference-LAPACK/lapack/v3.12.0/SRC/dgesvd.f'),original_sha256=hashlib.sha256(raw).hexdigest(),local=local.relative_to(root).as_posix(),adapted_sha256_normalized_lf=hashlib.sha256(converted.encode()).hexdigest(),dependencies=sorted(dependencies),adaptations=['Fixed source converted to free form; comments and character literals retained.','Routine identifiers use existing fsk_svd_ namespace and BLAS adapter routes.','Only DGESVD added; previously adapted dependencies left unchanged.'],license='LICENSE',license_sha256=hashlib.sha256((target/'LICENSE').read_bytes()).hexdigest())
 (target/'GESVD-PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print('Imported DGESVD; all',len(dependencies),'external dependencies already present')
if __name__=='__main__':main()
