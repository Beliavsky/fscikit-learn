"""Immutable Unicode/CPython development references with raw-byte SHA256 pins."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sources():
    manifest=json.loads((ROOT/'validation/unicode_text_sources.json').read_text())
    folder=ROOT/'validation/results/unicode_text_sources';folder.mkdir(parents=True,exist_ok=True)
    result={}
    for name,record in manifest['sources'].items():
        path=folder/name
        if not path.exists() or sha(path)!=record['sha256']:
            data=urllib.request.urlopen(record['url'],timeout=60).read()
            assert hashlib.sha256(data).hexdigest()==record['sha256']
            tmp=path.with_name(path.name+f'.{os.getpid()}.tmp');tmp.write_bytes(data);tmp.replace(path)
        assert sha(path)==record['sha256'];result[str(path)]=record['sha256']
    license=ROOT/manifest['license']['path']
    assert hashlib.sha256(license.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==manifest['license']['sha256']
    return result

def property_ranges(name):
    paths=sources();path=next(Path(p) for p in paths if Path(p).name=='DerivedCoreProperties.txt');ranges=[]
    for line in path.read_text(encoding='utf-8').splitlines():
        fields=line.split('#',1)[0].split(';')
        if len(fields)<2 or fields[1].strip()!=name:continue
        bounds=fields[0].strip().split('..');ranges.append((int(bounds[0],16),int(bounds[-1],16)))
    ranges.sort();merged=[]
    for lo,hi in ranges:
        if merged and lo<=merged[-1][1]+1:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    return merged
