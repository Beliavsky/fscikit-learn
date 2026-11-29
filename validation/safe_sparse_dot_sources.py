"""Fetch immutable, hash-pinned SciPy development references; no runtime dependency."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sources():
    manifest=json.loads((ROOT/'validation/safe_sparse_dot_scipy_sources.json').read_text())
    folder=ROOT/'validation/results/safe_sparse_dot_sources';folder.mkdir(parents=True,exist_ok=True)
    result={}
    for name,record in manifest['sources'].items():
        path=folder/name
        if not path.exists() or sha(path)!=record['sha256']:
            data=urllib.request.urlopen(record['url'],timeout=60).read()
            assert hashlib.sha256(data).hexdigest()==record['sha256'],record['url']
            temporary=path.with_name(path.name+f'.{os.getpid()}.tmp');temporary.write_bytes(data);temporary.replace(path)
        assert sha(path)==record['sha256'];result[str(path)]=record['sha256']
    license=ROOT/manifest['license']['path']
    # Git may check out this tracked text license with CRLF on Windows.
    canonical=license.read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(canonical).hexdigest()==manifest['license']['sha256']
    return result
