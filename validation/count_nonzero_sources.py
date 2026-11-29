"""Pin OpenBLAS dot/reduction references; no dependency on them at runtime."""
import hashlib,json,os,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources():
    manifest=json.loads((ROOT/'validation/count_nonzero_sources.json').read_text())
    folder=ROOT/'validation/results/count_nonzero_sources';folder.mkdir(exist_ok=True);pins={}
    for name,record in manifest['sources'].items():
        path=folder/name
        if not path.exists() or sha(path)!=record['sha256']:
            data=urllib.request.urlopen(record['url'],timeout=45).read();assert hashlib.sha256(data).hexdigest()==record['sha256']
            temporary=path.with_name(path.name+f'.{os.getpid()}.tmp');temporary.write_bytes(data);temporary.replace(path)
        assert sha(path)==record['sha256'];pins[str(path.resolve())]=record['sha256']
    record=manifest['license'];data=(ROOT/record['path']).read_bytes().replace(b'\r\n',b'\n')
    assert hashlib.sha256(data).hexdigest()==record['sha256']
    return pins
if __name__=='__main__':print(json.dumps(sources(),indent=2))
