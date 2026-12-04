"""Bit-exact sklearn MurmurHash integer, array and UTF-8/raw-byte contracts."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, itertools, json, os, subprocess, sys
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn
from sklearn.utils import murmurhash3_32


def inverse_word(target):
    mask=2**32-1
    def unxor(x,n):
        result=x
        for shift in range(n,32,n):result^=x>>shift
        return result
    def rotr(x,n):return ((x>>n)|(x<<(32-n)))&mask
    x=unxor(target,16)*pow(0xc2b2ae35,-1,2**32)&mask
    x=unxor(x,13)*pow(0x85ebca6b,-1,2**32)&mask;x=unxor(x,16)
    x=rotr(((x^4)-0xe6546b64)*pow(5,-1,2**32)&mask,13)
    x=rotr(x*pow(0x1b873593,-1,2**32)&mask,15)*pow(0xcc9e2d51,-1,2**32)&mask
    assert murmurhash3_32(x.to_bytes(4,'little'),positive=True)==target
    return x


def cases():
    seeds=[0,1,42,2147483648,4294967295]
    lengths=list(range(17))+[31,32,33,63,64,65,127,128,129,1024,4097]
    for seed,positive,n in itertools.product(seeds,[False,True],lengths):
        for pattern in (['random'] if n==0 else ['random','zero']):
            yield dict(mode=0,seed=seed,positive=positive,n=n,pattern=pattern)
    texts=['Hello World!','foo','a\0b ','caf\u00e9','e\u0301','\u03b1\u03b2\U0001f30d']
    for seed,positive,text in itertools.product(seeds,[False,True],texts):
        yield dict(mode=0,seed=seed,positive=positive,text=text)
    for seed,positive in itertools.product(seeds,[False,True]):
        yield dict(mode=0,seed=seed,positive=positive,n=256,pattern='all_bytes')
    rng=np.random.RandomState(42)
    keys=[-2147483648,-2147483647,-1,0,1,2147483646,2147483647,*map(int,rng.randint(-2147483648,2147483648,size=64,dtype=np.int32))]
    for i,(seed,positive,key) in enumerate(itertools.product(seeds,[False,True],keys)):
        yield dict(mode=1 if i%2 else 4,seed=seed,positive=positive,key=key)
    for seed,positive,key in itertools.product(seeds,[False,True],[False,True]):
        yield dict(mode=3,seed=seed,positive=positive,key=key)
    for rank,mode,empty,seed,positive in itertools.product(range(1,16),[2,5],[False,True],[0,4294967295],[False,True]):
        shape=[2 if i<min(rank,7) else 1 for i in range(rank)]
        if empty:shape[-1]=0
        yield dict(mode=mode,seed=seed,positive=positive,shape=shape)
    for n,seed,positive in itertools.product([0,1,3,33,129,1025,65537],[0,42,4294967295],[False,True]):
        yield dict(mode=2,seed=seed,positive=positive,shape=[n])
    for target,mode,positive in itertools.product([0,1,2147483647,2147483648,4294967295],[0,1,2,4],[False,True]):
        word=inverse_word(target);key=word if word<2147483648 else word-4294967296
        c=dict(mode=mode,seed=0,positive=positive,target=target,key=key)
        if mode==2:c['shape']=[1]
        yield c


def fixture(c):
    mode=c['mode'];seed=c['seed'];positive=c['positive'];shape=c.get('shape',[])
    text=f'{mode} {seed} {int(positive)} {len(shape)}\n'
    rng=np.random.RandomState(seed)
    if mode==0:
        if 'target' in c:data=inverse_word(c['target']).to_bytes(4,'little');key=data
        elif 'text' in c:key=c['text'];data=key.encode('utf-8')
        else:
            n=c['n'];data=rng.bytes(n) if c['pattern']=='random' else bytes(range(256)) if c['pattern']=='all_bytes' else bytes(n)
            key=data
        text+=str(len(data))+'\n'+''.join(str(b)+'\n' for b in data)
    elif mode in [1,3,4]:
        key=bool(c['key']) if mode==3 else np.int32(c['key']) if mode==4 else int(c['key'])
        text+=str(int(key))+'\n'
    else:
        size=int(np.prod(shape));flat=np.array([c['key']],dtype=np.int32) if 'target' in c else rng.randint(-2147483648,2147483648,size=size,dtype=np.int32)
        key=flat.reshape(shape,order='F')
        if mode==5:
            backing=np.full([2*shape[0],*shape[1:]],-999,dtype=np.int32)
            backing[::2]=key;key=backing[::2]
        text+=' '.join(map(str,shape))+'\n'
        if size:text+=' '.join(map(str,flat.tolist()))+'\n'
    original=key.copy() if isinstance(key,np.ndarray) else key
    expected=np.asarray(murmurhash3_32(key,seed=seed,positive=positive),dtype=np.int64).ravel(order='F').tolist()
    if isinstance(key,np.ndarray):np.testing.assert_array_equal(key,original)
    return text,expected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int);a=ap.parse_args()
    a.report.parent.mkdir(parents=True,exist_ok=True);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(a.executable);configs=list(cases())
    if a.workers>1:
        width=(len(configs)+a.workers-1)//a.workers
        def part(start):
            report=a.report.with_name(a.report.stem+f'_part{start}.json')
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--executable',str(a.executable.resolve()),
                '--report',str(report),'--start',str(start),'--stop',str(min(start+width,len(configs)))],stdin=subprocess.DEVNULL)
            result=json.loads(report.read_text());assert p.returncode==bool(result['failures']);return result
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            parts=list(pool.map(part,range(0,len(configs),width)))
        records=sorted((r for p in parts for r in p['records']),key=lambda r:r['index'])
        assert [r['index'] for r in records]==list(range(len(configs)))
        assert all(p['source_sha256']==parts[0]['source_sha256'] and p['executable_sha256']==digest for p in parts)
        result=dict(parts[0],configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']])
    else:
        chosen=configs[a.start:a.stop];payloads=[];expected=[]
        for c in chosen:
            data,want=fixture(c);payloads.append(data);expected.append(want)
        inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(str(len(chosen))+'\n'+''.join(payloads))
        p=subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        assert p.returncode==0,(p.returncode,p.stdout,p.stderr)
        blocks=[];lines=out.read_text().splitlines();current=None
        for line in lines:
            fields=line.split()
            if fields and fields[0]=='BEGIN':
                assert current is None;current=[]
            elif fields and fields[0]=='END':blocks.append(current);current=None
            else:
                assert current is not None;current.append(line)
        assert current is None and len(blocks)==len(chosen)
        records=[]
        for index,(c,data,want,block) in enumerate(zip(chosen,payloads,expected,blocks),a.start):
            rank=int(block[0]);shape=list(map(int,block[1].split())) if rank else []
            values=list(map(int,' '.join(block[2:] if rank else block[1:]).split()))
            differences=[]
            if shape!=c.get('shape',[]):differences.append('shape')
            if values!=want:differences.append('hash_values')
            records.append(dict(index=index,config=c,input_sha256=hashlib.sha256(data.encode()).hexdigest(),
                expected=want,actual=values,differences=differences))
        root=Path(sklearn.__file__).parent
        files=[root/'utils/murmurhash.pyx',root/'utils/src/MurmurHash3.cpp',root/'utils/src/MurmurHash3.h',
               *root.glob('utils/murmurhash*.pyd')]
        result=dict(configurations=len(records),records=records,failures=[r['index'] for r in records if r['differences']],
            numerical_certificates=0,sklearn=sklearn.__version__,numpy=np.__version__,
            executable=str(a.executable.resolve()),executable_sha256=digest,source_sha256={str(p):sha(p) for p in files},
            scope='Exact values and shapes; int64 return storage represents signed/unsigned uint32; int32 arrays through rank 15.')
    assert sha(a.executable)==digest;a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('MurmurHash:',len(result['records']),result['failures'],flush=True);raise SystemExit(bool(result['failures']))


if __name__=='__main__':main()
