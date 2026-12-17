"""Compare covariance composition rejection contracts with installed sklearn."""
from pathlib import Path
import argparse,json,subprocess,warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.covariance import EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV,MinCovDet
from sklearn.pipeline import Pipeline
from sklearn.frozen import FrozenEstimator

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    x=np.array([[np.sin(i),np.cos(.3*i),np.sin(.7*i)] for i in range(1,37)]);w=np.ones(36);records=[]
    for family,cls in enumerate([EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV,MinCovDet],1):
        for mode in ['unfitted','fit_weights','sparse_fit','score_weights','sparse_score','predict','score_samples']:
            chain=Pipeline([('cov',cls())]);source_exception=None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if mode=='unfitted':FrozenEstimator(cls()).fit(x)
                    elif mode=='fit_weights':chain.fit(x,cov__sample_weight=w)
                    elif mode=='sparse_fit':chain.fit(csr_matrix(x))
                    else:
                        chain.fit(x)
                        if mode=='score_weights':chain.score(x,w,sample_weight=w)
                        elif mode=='sparse_score':chain.score(csr_matrix(x))
                        else:getattr(chain,mode)(x)
            except (ValueError,TypeError,AttributeError) as exc:source_exception=type(exc).__name__
            assert source_exception,(family,mode)
            native=subprocess.run([str(args.executable.resolve()),mode,str(family)],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            assert native.returncode!=0 and 'ERROR STOP' in native.stdout,(family,mode,native.returncode,native.stdout)
            assert 'SIGFPE' not in native.stdout and 'Fortran runtime error' not in native.stdout,native.stdout
            records.append(dict(family=cls.__name__,mode=mode,source_exception=source_exception,native_output=native.stdout))
    args.report.write_text(json.dumps(dict(status='passed',guards=len(records),records=records),indent=2)+'\n');print(len(records),'covariance rejection contracts passed',flush=True)
if __name__=='__main__':main()
