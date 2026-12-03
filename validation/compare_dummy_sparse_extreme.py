"""Additional sparse Dummy weighted reductions across NumPy's large-array boundaries."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import scipy.sparse as sp
import compare_dummy_sparse as base

def fixtures():
    for seed in [7,2026]:
        rng=np.random.RandomState(seed)
        for n in [127,129,8191,8193,10001]:
            y=np.zeros((n,4),int);y[::3,0]=-3;y[1::3,1]=7;y[:,2]=1
            for wk in range(5):
                w=(np.ones(n) if wk==0 else np.resize([1e16,1.,-1e16,3.],n) if wk==1 else
                   np.full(n,1e308) if wk==2 else np.full(n,1e-320) if wk==3 else rng.uniform(.0001,10,n))
                for strategy in range(5):
                    yield dict(seed=seed,y=sp.csr_matrix(y),strategy=strategy,w=w.copy(),mode=0 if wk==0 else 1,
                        storage=(n+wk+strategy)%2,p=0,m=37,constant=np.array([-3,7,1,0]),score_mode=0)

if __name__=='__main__':
    frozen=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base.fixtures=fixtures;base.main()
    report=Path(sys.argv[sys.argv.index('--report')+1]);data=json.loads(report.read_text())
    assert frozen==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data['inputs_sha256'][str(Path(__file__))]=frozen;data['suite']='large_weight_reductions'
    report.write_text(json.dumps(data,indent=2)+'\n')
