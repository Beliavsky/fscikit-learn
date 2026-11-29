"""Pointwise properties/lowercase and codec round trips over every Unicode code point."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import numpy as np
from unicode_text_sources import property_ranges,sources

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    assert unicodedata.unidata_version=='15.1.0';exe=args.executable.resolve();digest=sha(exe)
    output=args.report.resolve().with_suffix('.bin')
    subprocess.run([str(exe),str(output)],check=True)
    actual=np.fromfile(output,dtype=np.dtype('=i4')).reshape(-1,6);n=0x110000;assert len(actual)==n
    expected=np.empty((n,6),dtype=np.int32);cased=np.zeros(n,bool);ignored=np.zeros(n,bool)
    for name,array in [('Cased',cased),('Case_Ignorable',ignored)]:
        for lo,hi in property_ranges(name):array[lo:hi+1]=True
    word=re.compile(r'\w');space=re.compile(r'\s')
    for cp in range(n):
        text=chr(cp);lower=text.lower();flags=int(bool(word.fullmatch(text)))+2*int(bool(space.fullmatch(text)))
        flags+=4*int(cased[cp])+8*int(ignored[cp])
        expected[cp]=[cp,flags,len(lower),ord(lower[0]),ord(lower[1]) if len(lower)>1 else -1,int(not 0xd800<=cp<=0xdfff)]
    np.testing.assert_array_equal(actual,expected)
    assert sha(exe)==digest
    result=dict(verification_complete=True,profile=args.profile,code_points=n,comparison_groups=6*n,
        valid_scalar_codec_roundtrips=n-2048,properties_lowercase_exact=True,unicode=unicodedata.unidata_version,
        word_characters=int(np.count_nonzero(actual[:,1]&1)),space_characters=int(np.count_nonzero(actual[:,1]&2)),
        cased_characters=int(np.count_nonzero(cased)),case_ignorable_characters=int(np.count_nonzero(ignored)),
        lower_expansions=int(np.count_nonzero(actual[:,2]>1)),binary_sha256=sha(output),
        executable_sha256=digest,validator_sha256=sha(__file__),supporting_sources_sha256=sources(),
        python=sys.version.split()[0])
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(n,'Unicode code points /',6*n,'pointwise properties and codec checks: PASS',flush=True)

if __name__=='__main__':main()
