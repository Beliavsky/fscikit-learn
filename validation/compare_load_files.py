"""Source load_files ordering, bytes, decoding, errors and text integration."""
import argparse
import encodings
import encodings.aliases
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import sklearn
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import HashingVectorizer

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def pack_text(text):
    raw=text.encode('utf-8')
    return [str(len(raw))]+([' '.join(map(str,raw))] if raw else [])

def payload(root,options,integration):
    cats=options.get('categories');exts=options.get('allowed_extensions');encoding=options.get('encoding')
    description=options.get('description')
    lines=pack_text(root)+[' '.join(map(str,[int(options.get('load_content',True)),int(options.get('shuffle',True)),
        options.get('random_state',0),int(encoding is not None),int(description is not None),
        -1 if cats is None else len(cats),-1 if exts is None else len(exts),int(integration)]))]
    lines+=pack_text(options.get('decode_error','strict'))
    if encoding is not None:lines+=pack_text(encoding)
    if description is not None:lines+=pack_text(description)
    if cats is not None:
        for text in cats:lines+=pack_text(text)
    if exts is not None:
        for text in exts:lines+=pack_text(text)
    return '\n'.join(lines)+'\n'

def parse(output):
    lines=iter(output.splitlines());n,k,content,description=map(int,next(lines).split())
    target=np.fromstring(next(lines),dtype=int,sep=' ') if n else np.empty(0,int)
    assert len(target)==n
    def text():
        count=int(next(lines));raw=bytes(map(int,next(lines).split())) if count else b''
        assert len(raw)==count
        return raw
    result=dict(target=target,target_names=[text() for _ in range(k)],filenames=[text() for _ in range(n)])
    if description:result['description']=text()
    else:result['description']=None
    if content:result['data']=[text() for _ in range(n)]
    remaining=list(lines)
    if remaining:
        rows,cols=map(int,remaining[0].split());assert len(remaining)==rows+1
        result['hashing']=np.array([list(map(float,line.split())) for line in remaining[1:]]).reshape(rows,cols)
    return result

def prepare(base):
    raw=base/'raw café Ω 😀';raw.mkdir()
    for category in ['zebra','alpha','éclair','Ωmega','😀emoji','empty','.hidden']:(raw/category).mkdir()
    documents={'z.txt':b'cat dog cat\r\n','A.TXT':b'UPPER text\x00end','noext':b'plain words\n',
               'archive.tar.gz':b'\xef\xbb\xbfBOM text','a.txt':b'caf\xc3\xa9 \xce\xa9 \xf0\x9f\x98\x80\n',
               '.hidden':b'','name..txt':b'two dots','..prefix.ext':b'prefix dots'}
    for category in ['zebra','alpha','éclair','Ωmega','😀emoji','.hidden']:
        for name,content in documents.items():(raw/category/name).write_bytes(content)
    if os.name!='nt':
        for name in ['prefix','prefix ','ends.','...']:(raw/'alpha'/name).write_bytes(b'spaces and dots')
    (raw/'root-file.txt').write_bytes(b'root files are ignored')
    links={}
    for name,target in [('linked',raw/'alpha'),('broken',base/'missing-target')]:
        if os.name=='nt':
            run=subprocess.run(['cmd','/d','/c','mklink','/J',str(raw/name),str(target)],capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            links[name]=run.returncode==0
        else:
            try:os.symlink(target,raw/name,target_is_directory=True);links[name]=True
            except OSError:links[name]=False
    codec=base/'codecs';(codec/'one').mkdir(parents=True)
    values=[b'',b'ASCII\r\n\x00tail','éΩ😀'.encode(),b'\xef\xbb\xbfhello',b'\xef\xbb',bytes(range(256))]
    values += [bytes([b]) for b in range(128,256)]
    values += [bytes([a,b]) for a,b in itertools.product(range(194,245),[0,65,127,128,159,160,191,192,255])]
    values += [b'\xe1\x80A',b'\xe0\x80\x80',b'\xed\xa0\x80',b'\xf0\x90\x80\x80',
               b'\xf4\x8f\xbf\xbf',b'\xf4\x90\x80\x80',b'\xf0\x90\x80',b'\xe1\x80',
               b'\xe2\x82\xac',b'\xed\x9f\xbf',b'\xf0\x9f\x98\x80']
    for i,value in enumerate(values):(codec/'one'/f'{i:04}.bin').write_bytes(value)
    (codec/'one'/'large-binary.bin').write_bytes(bytes(range(256))*256)
    (codec/'one'/'large-text.txt').write_bytes(b'Large ASCII document.\r\n\x00'*3000)
    (base/'empty').mkdir();(base/'rootfile').write_bytes(b'file')
    nested=base/'nested';(nested/'one'/'folder.txt').mkdir(parents=True)
    (nested/'one'/'a.txt').write_bytes(b'text')
    precedence=base/'precedence';(precedence/'one'/'z_directory').mkdir(parents=True)
    (precedence/'one'/'a_bad.bin').write_bytes(b'\xffinvalid UTF-8')
    integration=base/'integration';(integration/'cat').mkdir(parents=True);(integration/'dog').mkdir()
    (integration/'cat'/'a.txt').write_bytes(b'cat dog cat\n')
    (integration/'cat'/'b.txt').write_bytes(b'cat words\n')
    (integration/'dog'/'z.txt').write_bytes(b'dog words words')
    return raw,codec,links

def configurations(raw,codec):
    yield 'large_binary',str(codec),dict(random_state=2026),False,None
    filters=[None,[],['missing'],['zebra','alpha','empty'],['Ωmega','éclair'],['alpha','alpha'],['.hidden'],['alpha ']]
    extensions=[None,[],['.txt'],['.TXT','','.gz'],['.txt',' .txt'],['.ext'],['.txt ']]
    for seed,shuffle,cats,exts,content in itertools.product([0,7,42],[False,True],filters,extensions,[False,True]):
        opts=dict(random_state=seed,shuffle=shuffle,categories=cats,allowed_extensions=exts,load_content=content,
                  description=None if seed==0 else '' if seed==7 else 'Description Ω\nwith null\x00end')
        yield 'structure',str(raw),opts,False,None
    aliases=['utf-8','UTF8','utf_8','utf-8-sig','ascii','us-ascii','latin-1','latin1','ISO-8859-1','latin','l1']
    for encoding,policy in itertools.product(aliases,['strict','ignore','replace']):
        diagnostic='load_files text decoding failed' if policy=='strict' and encoding not in aliases[6:] else None
        yield 'codec',str(codec),dict(encoding=encoding,decode_error=policy,shuffle=False),False,diagnostic
    for encoding in aliases:
        for content in [False,True]:
            diagnostic='load_files text decoding failed' if content and encoding in ['ascii','us-ascii'] else None
            yield 'valid_text',str(raw),dict(encoding=encoding,load_content=content),False,diagnostic
    for encoding in ['cp65001','u8','utf8_ucs2','UTF--8','  utf_8  ','8859','iso-ir-100','ANSI_X3.4-1968']:
        policy='replace' if encoding=='ANSI_X3.4-1968' else 'strict'
        yield 'codec_alias',str(raw),dict(encoding=encoding,decode_error=policy),False,None
    for encoding in ['u-t-f-8','la_tin1','usascii','utf8sig','iso88591']:
        yield 'malformed_alias',str(raw),dict(encoding=encoding),False,'load_files unsupported text encoding'
    for root in ['integration','integration/','./integration',Path('integration').absolute().as_posix()]:
        yield 'integration',root,dict(encoding='utf-8',random_state=42),True,None
    for content in [False,True]:
        yield 'empty','empty',dict(encoding='not-a-codec',load_content=content),False,None
        yield 'nested','nested',dict(load_content=content),False,'load_files cannot read content' if content else None
    for root,diagnostic in [('missing','load_files cannot list directory'),('rootfile','load_files cannot list directory'),
                            ('','load_files container path must be nonempty'),('bad\x00path','load_files path contains a null byte')]:
        yield 'invalid_path',root,{},False,diagnostic
    yield 'unknown_codec',str(raw),dict(encoding='not-a-codec'),False,'load_files unsupported text encoding'
    yield 'invalid_policy',str(raw),dict(decode_error='bad',load_content=False),False,'load_files unknown decode_error'
    yield 'trailing_policy',str(raw),dict(decode_error='strict ',load_content=False),False,'load_files unknown decode_error'
    yield 'ignored_codec',str(raw),dict(encoding='not-a-codec',load_content=False),False,None
    yield 'negative_seed',str(raw),dict(random_state=-1,shuffle=False),False,'load_files random_state must be nonnegative'
    for encoding in ['utf-8','not-a-codec']:
        yield 'read_before_decode','precedence',dict(encoding=encoding,shuffle=False),False,'load_files cannot read content'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];rejections=[];configs=[];byte_count=0;max_hash_error=0.
    saved=Path.cwd()
    with tempfile.TemporaryDirectory(prefix='fsk-load-files-') as folder:
        base=Path(folder);raw,codec,links=prepare(base)
        fixture_hashes={str(p.relative_to(base)).replace('\\','/'):sha(p) for p in base.rglob('*') if p.is_file()}
        os.chdir(base)
        try:
            for index,(name,root,opts,integration,diagnostic) in enumerate(configurations(raw,codec)):
                expected=None;error=None
                try:expected=load_files(root,**opts)
                except (OSError,ValueError,LookupError,TypeError) as caught:error=caught
                assert (error is not None)==(diagnostic is not None),(name,opts,error,diagnostic)
                run=subprocess.run([str(exe)],input=payload(root,opts,integration),capture_output=True,text=True)
                output=run.stdout+run.stderr
                if error is not None:
                    assert run.returncode!=0 and diagnostic in output,(name,opts,str(error),output[-3000:])
                    assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(name,output)
                    rejections.append(dict(name=name,options=opts,source_error=type(error).__name__,expected=diagnostic,passed=True))
                    continue
                assert run.returncode==0,(name,opts,output[-3000:])
                actual=parse(run.stdout)
                wanted=dict(target=expected.target,target_names=[s.encode('utf-8') for s in expected.target_names],
                    filenames=[s.encode('utf-8') for s in expected.filenames],
                    description=expected.DESCR.encode('utf-8') if expected.DESCR is not None else None)
                if 'data' in expected:wanted['data']=[s.encode('utf-8') if isinstance(s,str) else s for s in expected.data]
                if integration:wanted['hashing']=HashingVectorizer(n_features=32).transform(expected.data).toarray()
                assert actual.keys()==wanted.keys(),(name,opts,actual.keys(),wanted.keys())
                for field,value in wanted.items():
                    if field=='hashing':
                        np.testing.assert_allclose(actual[field],value,atol=2e-14,rtol=2e-14)
                        max_hash_error=max(max_hash_error,float(np.max(abs(actual[field]-value),initial=0)))
                    elif field=='target':np.testing.assert_array_equal(actual[field],value,err_msg=str((name,opts,field)))
                    else:
                        assert actual[field]==value,(name,opts,field,actual[field],value)
                        if isinstance(value,list):byte_count+=sum(map(len,value))
                        elif value is not None:byte_count+=len(value)
                    checks.append(dict(fixture=index,field=field,passed=True))
                configs.append(dict(name=name,options=opts,integration=integration))
                if (index+1)%100==0:print(index+1,'load_files configurations checked',flush=True)
        finally:os.chdir(saved)
    assert sha(exe)==digest
    source=Path(inspect.getfile(inspect.unwrap(load_files))).resolve()
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,fixtures=len(configs),
        comparison_groups=len(checks),compared_bytes=byte_count,checks=checks,configurations=configs,
        rejections=rejections,all_bytes_labels_and_order_exact=True,max_hashing_error=max_hash_error,
        fixture_files_sha256=fixture_hashes,directory_links_tested=links,sklearn=sklearn.__version__,source_sha256=sha(source),
        codec_source_sha256={'encodings/__init__.py':sha(encodings.__file__),
                             'encodings/aliases.py':sha(encodings.aliases.__file__)},
        executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'load_files groups;',len(rejections),'matched rejections')

if __name__=='__main__':main()
