"""Mixture precision factors versus actual SciPy/sklearn, retaining difficult matrices."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,scipy.linalg
from scipy.linalg import lapack
import sklearn
from sklearn.mixture import _gaussian_mixture as source
from threadpoolctl import threadpool_info

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6' and scipy.__version__=='1.15.3'
    configs=list(itertools.product([1,2,3,5,8,16,17,31,32,33,64,65,129],[0,17],range(3)))
    matrices=[];inventory=[];wants=[];requests=[]
    for n,seed,mode in configs:
        rng=np.random.RandomState(seed+31*n);g=rng.normal(size=(n,n))
        if mode==1:
            q,_=np.linalg.qr(g);matrix=(q*np.logspace(0,-10,n))@q.T
        else:matrix=g@g.T+np.eye(n)*n
        if mode==2:matrix[np.triu_indices(n,1)]=1e4
        matrices.append(matrix);inventory.append(dict(n=n,seed=seed,mode=mode))
    for n,kind in [(3,0),(3,1),(33,0)]:
        matrix=np.eye(n)
        if kind:matrix[:]=1
        else:matrix[n//2,n//2]=-1
        matrices.append(matrix);inventory.append(dict(n=n,seed=None,mode='invalid'))
    for matrix,c in zip(matrices,inventory):
        _,info=lapack.dpotrf(matrix,lower=1,clean=1)
        if info:wants.append(dict(info=info))
        else:
            lower=scipy.linalg.cholesky(matrix,lower=True);pc=source._compute_precision_cholesky(matrix[None,:,:],'full')[0];precision=pc@pc.T
            wants.append(dict(info=0,values=[lower,pc,precision]))
        requests.append(str(c['n'])+'\n'+''.join(' '.join(format(float(v),'.17g')for v in row)+'\n'for row in matrix))
    payload=''.join(requests)
    with tempfile.TemporaryFile(mode='w+',encoding='utf8')as inp,tempfile.TemporaryFile(mode='w+',encoding='utf8')as output:
        inp.write(payload);inp.seek(0);proc=subprocess.run([a.executable],stdin=inp,stdout=output,stderr=subprocess.PIPE,text=True);output.seek(0);text=output.read()
    assert proc.returncode==0,proc.stderr
    lines=iter(text.splitlines());records=[];failures=[];bit_differences=[]
    for index,(c,matrix,want)in enumerate(zip(inventory,matrices,wants)):
        info=int(next(lines));assert info==want['info'],(c,info,want['info'])
        if info:records.append(dict(case=c,info=info,matching_rejection=True));continue
        n=c['n'];actual=[np.array([np.fromstring(next(lines),sep=' ')for _ in range(n)])for _ in range(3)];assert all(v.shape==(n,n)for v in actual)
        equal=[bool(np.allclose(x,y,rtol=3e-12,atol=3e-12))for x,y in zip(actual,want['values'])];bits=[bool(np.array_equal(x.view(np.uint64),y.view(np.uint64)))for x,y in zip(actual,want['values'])]
        if not all(equal):failures.append(index)
        if not all(bits):bit_differences.append(index)
        target=np.tril(matrix)+np.tril(matrix,-1).T;l,pc,p=actual;identity=np.eye(n)
        residuals=dict(cholesky=float(np.max(abs(l@l.T-target))/(1+np.max(abs(target)))),triangular=float(np.max(abs(pc.T@l-identity))),inverse=float(np.max(abs(target@p-identity))))
        residuals['triangular_backward']=float(np.linalg.norm(pc.T@l-identity,np.inf)/(1+np.linalg.norm(pc.T,np.inf)*np.linalg.norm(l,np.inf)))
        residuals['inverse_backward']=float(np.linalg.norm(target@p-identity,np.inf)/(1+np.linalg.norm(target,np.inf)*np.linalg.norm(p,np.inf)))
        assert residuals['cholesky']<3e-12 and residuals['triangular_backward']<3e-12 and residuals['inverse_backward']<3e-12,(c,residuals)
        records.append(dict(case=c,info=0,native=[v.tolist()for v in actual],source=[v.tolist()for v in want['values']],equal=equal,bit_equal=bits,residuals=residuals))
    assert next(lines,None)is None
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    libraries=threadpool_info()
    report=dict(cases=len(records),failures=failures,bit_differences=bit_differences,records=records,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,libraries=libraries,library_sha256={r['filepath']:sha(r['filepath'])for r in libraries},source_sha256=sha(source.__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),native_output_sha256=hashlib.sha256(text.encode()).hexdigest(),executable_sha256=sha(a.executable),validator_sha256=sha(__file__))
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Mixture precision:',len(records),'cases;',len(failures),'strict differences;',len(bit_differences),'bit differences',flush=True)
    return bool(failures)
if __name__=='__main__':raise SystemExit(main())
