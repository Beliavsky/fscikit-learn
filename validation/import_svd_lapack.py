"""Reproduce the namespaced LAPACK divide-and-conquer SVD dependency closure."""
from pathlib import Path
import argparse,hashlib,io,json,re,tarfile,urllib.request

URL='https://codeload.github.com/Reference-LAPACK/lapack/tar.gz/refs/tags/v3.12.0'
SHA256='eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b'

def statements(raw,free=False):
    result=[]
    for line in raw.decode().splitlines():
        if free:
            code=line.split('!')[0].strip()
            if not code or code.startswith('#'):continue
            continued=bool(result and result[-1].endswith('&'))
            if continued:result[-1]=result[-1][:-1]+' '+code.lstrip('&').strip()
            else:result.append(code)
            continue
        if not line or line[0] in '*cC!#':continue
        code=line[6:72].strip()
        if len(line)>5 and line[5] not in ' 0' and result:result[-1]+=' '+code
        else:result.append(code)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);a=ap.parse_args()
    blob=a.archive.read_bytes() if a.archive else urllib.request.urlopen(URL,timeout=60).read()
    assert hashlib.sha256(blob).hexdigest()==SHA256
    archive=tarfile.open(fileobj=io.BytesIO(blob))
    files={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
    def choose(name):
        if name=='DLAMC3':name='DLAMCH'  # second external definition in INSTALL/dlamch.f
        for directory in ['SRC','BLAS/SRC','INSTALL']:
            for ext in ['.f','.F','.f90','.F90']:
                path='lapack-3.12.0/'+directory+'/'+name.lower()+ext
                if path in files:return path
        raise RuntimeError('unresolved external '+name)
    pending=['DGESDD'];selected={};symbols=set()
    while pending:
        name=pending.pop()
        if name in selected or name in symbols:continue
        path=choose(name);raw=files[path];selected[name]=(path,raw)
        for stmt in statements(raw,Path(path).suffix.lower()=='.f90'):
            for match in re.finditer(r'\b(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(',stmt,re.I):symbols.add(match.group(1).upper())
            for match in re.finditer(r'^\s*(?:MODULE|INTERFACE)\s+(?!PROCEDURE\b)(\w+)',stmt,re.I):symbols.add(match.group(1).upper())
            if re.match(r'EXTERNAL\b',stmt,re.I):
                pending.extend(dep.upper() for dep in re.findall(r'\w+',stmt)[1:] if dep.upper() not in selected)
            match=re.match(r'USE\s+(\w+)',stmt,re.I)
            if match and match.group(1).upper() not in ['OMP_LIB','ISO_FORTRAN_ENV','IEEE_ARITHMETIC']:
                pending.append(match.group(1).upper())
    root=Path(__file__).resolve().parents[1];target=root/'vendor/lapack-svd';(target/'src').mkdir(parents=True,exist_ok=True)
    names={name:'fsk_svd_'+name.lower() for name in symbols}
    reference_definitions={name:'fsk_svd_'+name.lower() for name in ['DGEMV','DGER']}
    for name in reference_definitions:names[name]='fsk_svd_numpy_'+name.lower()
    def rename(code):
        return re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\b[A-Za-z]\w*\b",
                      lambda m:names.get(m.group().upper(),m.group()) if m.group()[0] not in "'\"" else m.group(),code)
    manifest=[]
    for name,(path,raw) in sorted(selected.items()):
        result=[];last_code=None
        for line in raw.decode().splitlines():
            if Path(path).suffix.lower()=='.f90':
                result.append(line if line.lstrip().startswith(('!','#')) else rename(line))
                continue
            if not line:result.append('');continue
            if line[0]=='#':result.append(line);continue
            if line[0] in '*cC!':result.append('!'+line[1:]);continue
            payload=rename(line[6:72].rstrip())
            if not payload.strip():result.append('');continue
            continuation=len(line)>5 and line[5] not in ' 0'
            if continuation:
                assert last_code is not None
                result[last_code]+=' &';result.append('  & '+payload.lstrip())
            else:result.append('  '+line[:5].strip()+' '+payload.lstrip())
            last_code=len(result)-1
        result=[line.rstrip() for line in result]
        converted='\n'.join(result).rstrip()+'\n'
        if name in reference_definitions:
            converted=converted.replace(names[name],reference_definitions[name])
        assert all(len(line)<=132 or line.lstrip().startswith(('!','#')) for line in result),path
        local=target/'src'/('fsk_svd_'+name.lower()+('.F90' if Path(path).suffix in ['.F','.F90'] else '.f90'))
        if not local.exists() or local.read_text()!=converted:local.write_text(converted)
        manifest.append(dict(upstream=path,original_sha256=hashlib.sha256(raw).hexdigest(),local=local.relative_to(root).as_posix(),
                             adapted_sha256_normalized_lf=hashlib.sha256(converted.encode()).hexdigest()))
    license=files['lapack-3.12.0/LICENSE'];(target/'LICENSE').write_bytes(license)
    provenance=dict(upstream=dict(url=URL,sha256=SHA256,version='3.12.0'),
        adaptations=['Selected complete transitive EXTERNAL closure for DGESDD.',
                     'All defined routine identifiers prefixed fsk_svd_; character literals and documented upstream names retained.',
                     'Fixed source form converted to free form; native free-form sources and CPP directives retained.',
                     'Trailing whitespace and terminal blank lines removed without changing numerical tokens.',
                     'DGEMV/DGER call sites use fsk_svd_numpy_ adapters; reference BLAS definitions retain fsk_svd_ names.',
                     'Referenced helper modules and their generic interfaces are namespaced with the same prefix.'],
        definitions=names,reference_definitions=reference_definitions,files=manifest,license_sha256=hashlib.sha256(license).hexdigest())
    (target/'PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('Imported LAPACK SVD closure:',len(manifest),'files;',len(names),'namespaced definitions',flush=True)

if __name__=='__main__':main()
