"""Pair sparse nonfinite guards with sklearn; measure wide sparse input memory."""
from pathlib import Path
import argparse, hashlib, itertools, json, re, subprocess, warnings
import numpy as np
from scipy.sparse import csr_matrix, csc_matrix
from sklearn.ensemble import RandomTreesEmbedding
from check_minibatch_sparse_memory import peak_memory


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(a.executable);guards=[]
    i,j=np.indices((19,3));x=np.sin((i+1)*(j+1.));x[(i+j+2)%3==0]=0
    for bad,storage,method,borrow in itertools.product(range(3),[1,2],range(9),range(2)):
        model=RandomTreesEmbedding(n_estimators=3,max_depth=3,random_state=7)
        if method>=3:model.fit(x)
        model.set_params(random_state=np.random.RandomState(42) if borrow else 7)
        if method==8:model.set_params(warm_start=True,n_estimators=4)
        matrix=csr_matrix(x);matrix.data[0]=[np.nan,np.inf,np.finfo(float).max][bad]
        if storage==2:matrix=csc_matrix(matrix)
        message=None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                if method in [0,8]:model.fit(matrix)
                elif method in [1,2]:model.fit_transform(matrix)
                elif method==3:model.apply(matrix)
                elif method in [4,5]:model.transform(matrix)
                else:model.decision_path(matrix)
            except ValueError as e:message=str(e)
        run=subprocess.run([str(a.executable),'guard',*map(str,[bad,storage,method,borrow])],capture_output=True,text=True)
        output=run.stdout+run.stderr
        passed=message is not None and run.returncode!=0 and 'finite' in output and 'fscikit-learn:' in output and 'bad sparse input accepted' not in output and 'SIGFPE' not in output and 'Fortran runtime error' not in output
        guards.append(dict(bad=bad,storage=storage,method=method,borrow=borrow,source_error=message,native_returncode=run.returncode,passed=passed))
    memory=[]
    for storage in [1,2]:
        p=subprocess.Popen([str(a.executable),'memory',str(storage)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        stdout,stderr=p.communicate();peak=peak_memory(p)
        dense=re.search(r'dense_input_bytes\s+(\d+)',stdout)
        passed=p.returncode==0 and 'Wide sparse embedding input: PASS' in stdout and dense is not None and int(dense[1])==819200000 and 0<peak<128*1024**2
        memory.append(dict(storage=storage,n=512,p=200000,dense_input_bytes=int(dense[1]) if dense else None,peak_working_set_bytes=peak,limit_bytes=128*1024**2,returncode=p.returncode,stdout=stdout,stderr=stderr,passed=passed))
    assert sha(a.executable)==digest
    passed=all(r['passed'] for r in guards+memory)
    a.report.write_text(json.dumps(dict(passed=passed,guards=guards,memory=memory,native_sha256=digest,validator_sha256=sha(__file__)),indent=2)+'\n')
    print('Sparse input guards/memory:',passed,len(guards),'guards',[(r['storage'],r['peak_working_set_bytes']) for r in memory],flush=True)
    assert passed


if __name__=='__main__':main()
