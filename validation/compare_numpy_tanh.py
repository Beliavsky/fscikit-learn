"""Bitwise NumPy 2.2.6 SIMD tanh regression, boundaries and broad finite inputs."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import numpy._core._multiarray_umath as source_umath

def main():
 p=argparse.ArgumentParser();p.add_argument('--executable',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
 assert np.__version__=='2.2.6'
 rng=np.random.default_rng(929)
 bounds=np.array([0.,.125,.25,.5,1.,2.,4.,8.,16.,32.,.7])
 x=np.concatenate([rng.uniform(-32,32,32768),rng.normal(size=32768),np.ldexp(rng.uniform(-1,1,32768),rng.integers(-1074,1024,32768)),bounds,-bounds,np.nextafter(bounds,np.inf),np.nextafter(bounds,-np.inf),np.nextafter(-bounds,np.inf),np.nextafter(-bounds,-np.inf),[np.inf,-np.inf,np.nan,-0.]])
 payload=str(len(x))+'\n'+'\n'.join(map(str,x))+'\n'
 proc=subprocess.run([str(a.executable.resolve())],input=payload,text=True,capture_output=True,check=True)
 actual=np.array([int(row,16)for row in proc.stdout.splitlines()],dtype=np.uint64)
 expected=np.tanh(x).view(np.uint64)
 np.testing.assert_array_equal(actual,expected)
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 report=dict(status='passed',cases=len(x),bitwise=True,numpy=np.__version__,inputs={str(p.resolve()):sha(p) for p in [root/'src/sklearn_numpy_tanh.f90',root/'app/reference_numpy_tanh_driver.f90',Path(__file__),Path(source_umath.__file__)]})
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(str(len(x))+' bitwise tanh cases PASS')
if __name__=='__main__':main()
