"""Typed LabelEncoder adapters against installed sklearn, including empty fits."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.preprocessing import LabelEncoder

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for kind in range(3):
        empty=np.array([],dtype=[int,float,object][kind]);yield kind,empty,empty
    integers=[[-2147483647,2147483647,0,-1,1,-2147483647],[7]*19,list(range(-100,101))]
    reals=[[np.nan,np.inf,-np.inf,0.,-0.,1.,np.nan],[np.nan]*7,
           [np.inf,-np.inf,np.inf],[0.,-0.,np.nextafter(0.,1.),-np.nextafter(0.,1.)],
           [np.finfo(float).max,-np.finfo(float).max,1.e-300,-1.e-300]]
    strings=[['a','a ','','a\0','a\0b','a\0','  ','\n','\t'],
             ['Tokyo','tokyo','\u00e9','e\u0301','\u4e2d','\U0001f600','\U0001f601','\uffff'],
             ['x'*8192,'x'*8191,'x'*8191+'y',''],['']*9]
    for kind,sets in enumerate([integers,reals,strings]):
        for values in sets:
            a=np.array(values,dtype=[int,float,object][kind]);yield kind,a,a[::-1]
            yield kind,a,a[:0]
    pool=np.array(['','a','a ','A','\0','\n','\u00e9','\u4e2d','\U0001f600','a\0b','x'*129],object)
    for seed in [0,7,42,2026,314159]:
        rng=np.random.RandomState(seed)
        for n in [1,2,3,7,16,31,64,129,256]:
            for kind in range(3):
                if kind==0:a=rng.randint(-31,32,n)
                elif kind==1:
                    a=rng.normal(size=n);a[::5]=np.nan;a[1::11]=np.inf;a[2::13]=-np.inf
                else:a=pool[rng.randint(len(pool),size=n)]
                yield kind,a,a[rng.randint(n,size=n+3)]
    # Distinct values and long sorted runs exercise non-quadratic typed sorting.
    rng=np.random.RandomState(117)
    a=rng.normal(size=20000);yield 1,a,a[::37]
    a=np.array([f'label-{i:06d}' for i in range(10000,-1,-1)],object);yield 2,a,a[::41]

def parse(output,kind):
    lines=iter(output.splitlines());result={}
    for line in lines:
        if not line.strip():continue
        key,count=line.split();count=int(count)
        if kind==2 and key in ['classes','inverse']:
            values=[]
            for _ in range(count):
                length=int(next(lines));value=bytes.fromhex(next(lines).strip())
                assert len(value)==length;values.append(value.decode('utf-8'))
            result[key]=np.array(values,object)
        else:
            value=next(lines,'').split()
            assert len(value)==count,(key,count,len(value))
            result[key]=np.array(value,dtype=float if kind==1 and key in ['classes','inverse'] else int)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];numeric_values=0;string_bytes=0
    for index,(kind,a,q) in enumerate(fixtures()):
        source=LabelEncoder();encoded=source.fit_transform(a);query=source.transform(q)
        expected=dict(classes=source.classes_,inverse=source.inverse_transform(query),refit=LabelEncoder().fit(a).transform(a),
                      encoded=encoded,query=query)
        payload=[f'{kind} {len(a)} {len(q)}']
        if kind<2:
            if len(a):payload.append(' '.join(map(str,a)))
            if len(q):payload.append(' '.join(map(str,q)))
        else:
            for value in [*a,*q]:
                raw=value.encode('utf-8');payload.append(str(len(raw)))
                if raw:payload.append(' '.join(map(str,raw)))
        run=subprocess.run([str(exe)],input='\n'.join(payload)+'\n',capture_output=True,text=True)
        assert run.returncode==0,(index,kind,run.stdout[-200:],run.stderr[-3000:])
        actual=parse(run.stdout,kind);assert actual.keys()==expected.keys()
        for key,wanted in expected.items():
            np.testing.assert_array_equal(actual[key],wanted,err_msg=str((index,kind,key)))
            if kind==2 and key in ['classes','inverse']:string_bytes+=sum(len(v.encode('utf-8')) for v in wanted)
            else:numeric_values+=len(wanted)
            checks.append(dict(fixture=index,field=key,passed=True))
        configs.append(dict(kind=kind,training=len(a),query=len(q)))
    root=Path(sklearn.__file__).parent
    sources={p:sha(root/p) for p in ['preprocessing/_label.py','utils/_encode.py','utils/validation.py']}
    assert sha(exe)==digest
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,sklearn=sklearn.__version__,
        fixtures=len(configs),comparison_groups=len(checks),numeric_values=numeric_values,string_bytes=string_bytes,
        checks=checks,configurations=configs,source_sha256=sources,executable_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print(len(configs),'LabelEncoder fixtures /',len(checks),'groups passed exactly',flush=True)

if __name__=='__main__':main()
