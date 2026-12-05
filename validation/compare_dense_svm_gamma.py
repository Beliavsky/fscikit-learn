"""Exact C-order dense SVM scale gamma against NumPy population variance."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,struct,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn

def fixtures():
 kinds=['ordinary','large','tiny','constant','decimal_constant','offset','cancellation','overflow','negative_zero']
 for n,p,kind in itertools.product([1,7,8,9,127,128,129,257],[1,3,17],kinds):yield dict(n=n,p=p,kind=kind)
 for p,kind in itertools.product([127,128,129,8191,8192,8193,16383,16384,16385,65537],kinds):yield dict(n=1,p=p,kind=kind)

 for (n,p),kind in itertools.product([(3,2731),(17,513),(129,129),(257,257)],kinds):yield dict(n=n,p=p,kind=kind)

def arrays(c):
 x=np.random.RandomState(129).normal(size=(c['n'],c['p']))
 if c['kind']=='large':x*=1e100
 if c['kind']=='tiny':x*=1e-160
 if c['kind']=='constant':x[:]=3.25
 if c['kind']=='decimal_constant':x[:]=.1
 if c['kind']=='offset':x+=1e14
 if c['kind']=='cancellation':x=np.resize([1e16,1.,-1e16,2.],x.shape)
 if c['kind']=='overflow':x*=1e300
 if c['kind']=='negative_zero':x[:]=-0.
 return np.array(x,order='C')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 assert np.getbufsize()==8192
 root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn.svm._base as source
 import numpy._core._methods as methods
 import numpy._core._multiarray_umath as kernel
 files=[Path(__file__),a.executable,root/'src/sklearn_libsvm_sparse.f90',root/'app/reference_dense_svm_gamma_driver.f90',Path(source.__file__),Path(methods.__file__),Path(kernel.__file__)]
 frozen={str(p.resolve()):sha(p) for p in files};records=[];encoded=[]
 with warnings.catch_warnings(),np.errstate(all='ignore'):
  warnings.simplefilter('ignore')
  for i,c in enumerate(fixtures()):
   x=arrays(c);variance=x.var();gamma=1/(x.shape[1]*variance) if variance!=0 else 1.
   records.append(dict(case=i,config=c,source=float(gamma),source_bits=struct.pack('>d',float(gamma)).hex(),differences=[]))
   encoded.append(f"{x.shape[0]} {x.shape[1]}\n"+' '.join(format(v,'.17g') for v in x.ravel(order='F'))+'\n')
 with tempfile.TemporaryDirectory(prefix='fsklearn-dense-svm-gamma-inputs-') as directory:
  inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt';inp.write_text(str(len(records))+'\n'+''.join(encoded))
  p=subprocess.run([str(a.executable.resolve()),str(inp),str(out)],stdin=subprocess.DEVNULL,capture_output=True,text=True);assert p.returncode==0,(p.stdout,p.stderr)
  lines=out.read_text().splitlines();assert len(lines)==len(records)
  for i,(record,line) in enumerate(zip(records,lines),1):
   ident,bits,state=line.split();assert int(ident)==i;value=struct.unpack('>d',bytes.fromhex(bits))[0];record.update(native=value,native_bits=bits.lower(),ieee_preserved=state=='1')
   if not ((np.isnan(value) and np.isnan(record['source'])) or bits.lower()==record['source_bits']):record['differences'].append('gamma_bits')
   if state!='1':record['differences'].append('IEEE')
 assert frozen=={p:sha(p) for p in frozen};failures=[r['case'] for r in records if r['differences']]
 result=dict(numpy_buffer_size=8192,configurations=len(records),failures=failures,records=records,inputs_sha256=frozen,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),contract='C-order NumPy population variance; exact finite/infinite gamma bits; NaN equivalence; whole IEEE status')
 a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('Dense SVM gamma',len(records),'cases; failures',failures,flush=True);raise SystemExit(bool(failures))
if __name__=='__main__':main()
