"""Extended load_files codecs against sklearn and Python's actual decoders."""
import argparse
import encodings
import importlib
import inspect
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import sklearn
from sklearn.datasets import load_files
from compare_load_files import payload,parse,sha

CODECS={
    'cp1252':['cp1252','1252','windows-1252'],
    'utf-16':['utf-16','utf16','u16'],
    'utf-16-le':['utf-16-le','utf-16le','unicodelittleunmarked'],
    'utf-16-be':['utf-16-be','utf-16be','unicodebigunmarked'],
    'utf-32':['utf-32','utf32','u32'],
    'utf-32-le':['utf-32-le','utf-32le'],
    'utf-32-be':['utf-32-be','utf-32be']}
CODEC_MODULES=['encodings','encodings.aliases','encodings.cp1252','encodings.utf_16',
               'encodings.utf_16_le','encodings.utf_16_be','encodings.utf_32',
               'encodings.utf_32_le','encodings.utf_32_be']

def write_set(root,values):
    (root/'one').mkdir(parents=True);(root/'empty').mkdir()
    for i,value in enumerate(values):(root/'one'/f'{i:04}.bin').write_bytes(value)

def prepare(base):
    limits=''.join(map(chr,[0,1,26,127,128,2047,2048,55295,57344,65279,65534,65535,65536,1114111]))
    text='Hello \u03a9 \U0001f600\r\n\x00end'
    roots={};malformed={};ranges={}
    for codec in CODECS:
        root=base/('valid_'+codec);roots[codec]=root
        if codec=='cp1252':
            values=[b'',b'Hello\r\n\0',bytes(b for b in range(256) if b not in [129,141,143,144,157])]
            bad=[bytes(range(256)),b'\x81',b'\x8d\x8f\x90\x9d',b'\x80Euro\x81end']
        else:
            values=[b'',text.encode(codec),limits.encode(codec),('\ufeffA\ufeffB').encode(codec)]
            endian='le' if sys.byteorder=='little' else 'be'
            width=16 if '16' in codec else 32
            if codec in ['utf-16','utf-32']:
                values += [text.encode(f'utf-{width}-{endian}'),
                    (b'\xfe\xff' if width==16 else b'\0\0\xfe\xff')+text.encode(f'utf-{width}-be'),
                    (b'\xff\xfe' if width==16 else b'\xff\xfe\0\0')+text.encode(f'utf-{width}-le')]
            bad=[bytes(range(256)),b'x',b'x\0',b'x\0\0',b'\xff',b'\xfe\xffx',b'\xff\xfez']
            if width==16:
                for byteorder in ['little','big']:
                    for first,next_value,trailing in itertools.product([55295,55296,56319,56320,57343,57344],
                            [None,65,55296,56319,56320,57343,57344],[b'',b'x']):
                        value=first.to_bytes(2,byteorder)
                        if next_value is not None:value+=next_value.to_bytes(2,byteorder)
                        bad.append(value+trailing)
            else:
                for byteorder in ['little','big']:
                    for value in [0,127,128,2047,2048,55295,55296,57343,57344,65535,65536,1114111,
                                  1114112,2147483647,2147483648,4294967295]:
                        encoded=value.to_bytes(4,byteorder)
                        bad += [encoded,encoded+b'x',encoded[:1],encoded[:2],encoded[:3]]
        write_set(root,values)
        bad_root=base/('malformed_'+codec);write_set(bad_root,bad);malformed[codec]=bad_root
        if codec!='cp1252':
            width=16 if '16' in codec else 32
            byteorder='>' if codec.endswith('be') else '<' if codec.endswith('le') else ('<' if sys.byteorder=='little' else '>')
            units=np.arange(65536,dtype=np.uint32)
            if width==32:
                rng=np.random.RandomState(2026)
                units=np.r_[units,rng.randint(65536,1114112,size=4096).astype(np.uint32),
                    np.array([1114112,2147483648,4294967295],np.uint32)]
            data=units.astype(byteorder+('u2' if width==16 else 'u4')).tobytes()
            range_root=base/('range_'+codec);write_set(range_root,[data]);ranges[codec]=range_root
    return roots,malformed,ranges

def configurations(roots,malformed,ranges):
    for codec,aliases in CODECS.items():
        for alias,policy,shuffle in itertools.product(aliases,['strict','ignore','replace'],[False,True]):
            yield 'valid',roots[codec],dict(encoding=alias,decode_error=policy,shuffle=shuffle,description='Codec dataset')
        for alias,policy in itertools.product(aliases,['strict','ignore','replace']):
            yield 'malformed',malformed[codec],dict(encoding=alias,decode_error=policy,shuffle=False)
        if codec in ranges:
            for policy in ['strict','ignore','replace']:
                yield 'unit_range',ranges[codec],dict(encoding=codec,decode_error=policy,shuffle=False)
    for alias in ['utf16le','utf32be','cp12_52','windows1252','u-t-f-16']:
        yield 'unknown_alias',roots['cp1252'],dict(encoding=alias)
    for encoding in ['cp1252','utf-16','utf-32']:
        yield 'read_only_names',malformed[encoding],dict(encoding=encoding,load_content=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];rejections=[];total=0
    with tempfile.TemporaryDirectory(prefix='fsk-wide-codecs-') as folder:
        base=Path(folder);roots,bad,ranges=prepare(base)
        fixture_hashes={str(p.relative_to(base)).replace('\\','/'):sha(p) for p in base.rglob('*') if p.is_file()}
        for index,(name,root,options) in enumerate(configurations(roots,bad,ranges)):
            expected=None;error=None
            try:expected=load_files(root,**options)
            except (UnicodeDecodeError,LookupError) as caught:error=caught
            run=subprocess.run([str(exe)],input=payload(str(root),options,False),capture_output=True,text=True)
            output=run.stdout+run.stderr
            if error is not None:
                assert options.get('decode_error','strict')=='strict' or name=='unknown_alias',(name,options,error)
                diagnostic='load_files text decoding failed' if isinstance(error,UnicodeDecodeError) else 'load_files unsupported text encoding'
                assert run.returncode!=0 and diagnostic in output,(name,options,ascii(str(error)),output[-3000:])
                assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
                rejections.append(dict(name=name,options=options,source_error=type(error).__name__,passed=True));continue
            assert run.returncode==0,(name,options,output[-3000:])
            actual=parse(run.stdout)
            wanted=dict(target=expected.target,target_names=[s.encode() for s in expected.target_names],
                filenames=[s.encode() for s in expected.filenames],description=expected.DESCR.encode() if expected.DESCR else None)
            if 'data' in expected:wanted['data']=[s.encode('utf-8') for s in expected.data]
            assert actual.keys()==wanted.keys(),(name,options,actual.keys(),wanted.keys())
            for field,value in wanted.items():
                if field=='target':np.testing.assert_array_equal(actual[field],value)
                else:
                    assert actual[field]==value,(name,options,field,'decoded bytes/metadata differ')
                    if isinstance(value,list):total+=sum(map(len,value))
                    elif value is not None:total+=len(value)
                checks.append(dict(fixture=index,field=field,passed=True))
            configs.append(dict(name=name,options=options))
            if (index+1)%25==0:print(index+1,'extended codec configurations checked',flush=True)
    assert sha(exe)==digest
    modules={name:importlib.import_module(name) for name in CODEC_MODULES}
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_bytes=total,all_fields_exact=True,checks=checks,configurations=configs,
        rejections=rejections,fixture_files_sha256=fixture_hashes,native_byteorder=sys.byteorder,
        sklearn=sklearn.__version__,source_sha256=sha(inspect.getfile(inspect.unwrap(load_files))),
        codec_source_sha256={name:sha(module.__file__) for name,module in modules.items()},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'extended codec groups;',len(rejections),'matched rejections')

if __name__=='__main__':main()
