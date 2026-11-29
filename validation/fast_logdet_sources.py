"""Pinned OpenBLAS factorization references and the NumPy ILP64 factor oracle."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sources():
    manifest=json.loads((ROOT/'validation/fast_logdet_sources.json').read_text())
    folder=ROOT/'validation/results/fast_logdet_sources';folder.mkdir(exist_ok=True)
    pins={}
    for name,record in manifest['sources'].items():
        path=folder/name
        if not path.exists() or sha(path)!=record['sha256']:
            data=urllib.request.urlopen(record['url'],timeout=45).read()
            assert hashlib.sha256(data).hexdigest()==record['sha256']
            temporary=path.with_name(path.name+f'.{os.getpid()}.tmp');temporary.write_bytes(data);temporary.replace(path)
        assert sha(path)==record['sha256'];pins[str(path)]=record['sha256']
    record=manifest['license'];data=(ROOT/record['path']).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(data).hexdigest()==record['sha256']
    return pins

def factor_oracle():
    path=next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas64*.dll'))
    library=ctypes.CDLL(str(path));function=library.scipy_dgetrf64_
    integer=ctypes.c_int64;ip=ctypes.POINTER(integer);dp=ctypes.POINTER(ctypes.c_double)
    function.argtypes=[ip,ip,dp,ip,ip,ip];function.restype=None
    def factor(a):
        n=len(a);work=a.copy(order='F');pivots=np.empty(n,dtype=np.int64);dimension=integer(n);lda=integer(max(1,n));info=integer()
        function(ctypes.byref(dimension),ctypes.byref(dimension),work.ctypes.data_as(dp),ctypes.byref(lda),pivots.ctypes.data_as(ip),ctypes.byref(info))
        return work,pivots,info.value
    details=dict(path=str(path.resolve()),sha256=sha(path),symbol='scipy_dgetrf64_',integer_bits=64)
    for label,symbol in [('architecture','scipy_openblas_get_corename64_'),('configuration','scipy_openblas_get_config64_'),
                         ('threads','scipy_openblas_get_num_threads64_')]:
        getter=getattr(library,symbol);getter.restype=ctypes.c_int if label=='threads' else ctypes.c_char_p
        value=getter();details[label]=value if label=='threads' else value.decode('ascii')
    assert '0.3.29' in details['configuration']
    return factor,details
