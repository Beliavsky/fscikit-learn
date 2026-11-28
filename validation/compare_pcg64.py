"""Exact raw-bit, interval and boolean-shuffle comparisons with NumPy PCG64."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    jobs=[(0,64,0),(1,1,0),(0,3,0),(1,7,0)]
    jobs.extend((2,n,k) for n in [0,1,2,3,7,16,31,32,33,255,256,257,1001] for k in sorted({0,n//2,n}))
    jobs.extend((3,71,bound) for bound in [0,1,2,3,7,8,31,127,128,255,256,65535,65536,2147483647])
    jobs.extend([(0,129,0),(1,131,0)])
    seeds=[0,1,2,7,17,42,2026,314159,2147483647,2147483648,4294967294,4294967295]
    seeds.extend(map(int,np.random.RandomState(8527).randint(0,2**32,size=100,dtype=np.uint64)))
    groups=0;values=0
    for seed in seeds:
        rng=np.random.default_rng(seed);expected=[]
        payload=f'{seed} {len(jobs)}\n'+''.join(f'{a} {n} {k}\n' for a,n,k in jobs)
        for action,n,k in jobs:
            if action==0:expected.extend((16,int(v)) for v in rng.bit_generator.random_raw(n))
            elif action==1:expected.extend((10,int(v)) for v in rng.integers(0,2**32,size=n,dtype=np.uint32))
            elif action==2:
                mask=np.zeros(n,bool);mask[:k]=True;rng.shuffle(mask);expected.append((2,mask.astype(int)))
            else:
                # random_interval is the rejection-mask helper used by shuffle,
                # rather than Generator.integers' bounded multiplication helper.
                bitgen=rng.bit_generator.ctypes
                for _ in range(n):
                    if k==0:v=0
                    else:
                        mask=(1<<k.bit_length())-1
                        while True:
                            v=int(bitgen.next_uint32(bitgen.state)) & mask
                            if v<=k:break
                    expected.append((10,v))
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        assert run.returncode==0,(seed,run.stdout[-2000:],run.stderr[-2000:])
        lines=run.stdout.splitlines();assert len(lines)==len(expected),(len(lines),len(expected))
        for line,(radix,want) in zip(lines,expected):
            if radix==2:
                got=np.fromstring(line,sep=' ',dtype=int);np.testing.assert_array_equal(got,want,err_msg=str(seed));values+=len(got)
            else:assert int(line,radix)==want,(seed,line,want);values+=1
            groups+=1
    report=dict(verification_complete=True,numpy=np.__version__,seeds=len(seeds),comparison_groups=groups,
                exact_values=values,native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256((ROOT/'src/sklearn_pcg64_rng.f90').read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{groups} exact PCG64 groups / {values} values / {len(seeds)} seeds passed')
if __name__=='__main__':main()
