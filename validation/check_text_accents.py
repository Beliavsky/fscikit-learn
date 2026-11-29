"""All valid scalars, Unicode normalization conformance sequences and combining contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import unicodedata as ud
import numpy as np
from sklearn.feature_extraction.text import strip_accents_unicode,strip_accents_ascii
from unicode_text_sources import sources

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    assert ud.unidata_version=='15.1.0';exe=args.executable.resolve();before=sha(exe);pins=sources()
    output=args.report.resolve().with_suffix('.bin');subprocess.run([str(exe),'--all',str(output)],check=True)
    data=np.fromfile(output,dtype='=i4');pos=0;scalars=0;fields=0;expansions=0
    def expected(text):return ([ord(c) for c in strip_accents_unicode(text)],[ord(c) for c in strip_accents_ascii(text)])
    def check(u,a,word):
        nonlocal pos,fields
        assert list(data[pos:pos+len(u)])==u,(word,'unicode',data[pos:pos+len(u)],u);pos+=len(u)
        assert list(data[pos:pos+len(a)])==a,(word,'ascii',data[pos:pos+len(a)],a);pos+=len(a)
        fields+=len(u)+len(a)+2
    for cp in range(0x110000):
        if 0xd800<=cp<=0xdfff:continue
        u,a=expected(chr(cp));assert list(data[pos:pos+3])==[cp,len(u),len(a)],cp;pos+=3
        check(u,a,hex(cp));scalars+=1;expansions+=len(u)>1
    assert pos==len(data);scalar_hash=sha(output)
    source=next(Path(p) for p in pins if Path(p).name=='NormalizationTest.txt');sequences=[]
    for line in source.read_text(encoding='utf-8').splitlines():
        line=line.split('#',1)[0].strip()
        if not line or line.startswith('@'):continue
        columns=line.split(';')[:5]
        sequences.extend(''.join(chr(int(cp,16)) for cp in col.split()) for col in columns)
    conformance=len(sequences)
    # Cross-character canonical reordering cannot change surviving class-zero
    # characters. Probe reversed combining classes and marks that must survive.
    rng=np.random.RandomState(308);marks=[chr(cp) for cp in range(0x110000) if ud.combining(chr(cp))]
    for _ in range(2000):
        selected=[marks[i] for i in rng.randint(len(marks),size=8)]
        sequences.append('A\u00e9'+''.join(selected)+'\u034f\ufe0f\uac01'+''.join(reversed(selected)))
    sequences += ['', '\x00', '  ', '\u0345\u0301', '\U0010ffff', '\ufeff\ufffe', '\u093e\u093f']
    input_path=output.with_name(output.stem+'_input.bin')
    with input_path.open('wb') as stream:
        for text in sequences:np.array([len(text),*map(ord,text)],dtype='=i4').tofile(stream)
    subprocess.run([str(exe),str(input_path),str(output)],check=True)
    data=np.fromfile(output,dtype='=i4');pos=0
    for index,text in enumerate(sequences):
        u,a=expected(text);assert list(data[pos:pos+2])==[len(u),len(a)],index;pos+=2;check(u,a,index)
    assert pos==len(data) and sha(exe)==before
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,
        valid_scalars=scalars,normalization_conformance_sequences=conformance,additional_sequences=len(sequences)-conformance,
        output_fields_compared=fields,scalar_expansions=expansions,all_exact=True,unicode=ud.unidata_version,
        executable_sha256=before,validator_sha256=sha(__file__),supporting_sources_sha256=pins,
        scalar_binary_sha256=scalar_hash,sequence_binary_sha256=sha(output)),indent=2)+'\n')
    print(scalars,'scalars and',len(sequences),'accent normalization/context sequences: PASS',flush=True)

if __name__=='__main__':main()
