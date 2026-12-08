"""Likelihood scores through dense/CSR pipelines and live frozen references."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA,FactorAnalysis,LatentDirichletAllocation
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.frozen import FrozenEstimator


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    rng=np.random.RandomState(619);x=rng.uniform(.1,2,(24,4));q=rng.uniform(.1,2,(3,4));records=[]
    for z in(x,q):z[:,2]+=1.7*z[:,0];z[:,3]+=.8*z[:,1]
    payload=''.join(' '.join(format(v,'.17g')for v in z.ravel(order='F'))+'\n'for z in(x,q))
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p.resolve()):sha(p)for p in [Path(__file__),a.executable]}
    for kind,layout,storage,labels in itertools.product(range(3),range(4),range(2),range(5)):
        base=[PCA(n_components=2,svd_solver='full'),FactorAnalysis(n_components=2,max_iter=4,svd_method='lapack',random_state=0),LatentDirichletAllocation(n_components=2,max_iter=4,batch_size=7,max_doc_update_iter=15,random_state=0)][kind]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if layout<2:
                model=Pipeline([('scale',StandardScaler(with_mean=False)),('reduce',base)])
                if layout==1:model=Pipeline([('nested',model)])
                model.fit(x)
            else:
                base.fit(x);model=FrozenEstimator(base)
                if layout==3:model=Pipeline([('frozen',model)]).fit(x)
        data=csr_matrix(q)if storage else q;y=[None,np.array([0.,1.]),np.array([0,1]),np.array([[0.,1.],[1.,0.]]),np.array([[0,1],[1,0]])][labels]
        try:
            want=float(model.score(data,y));samples=model.score_samples(data).tolist()if kind<2 else[];rejected=False;error=None
        except (ValueError,TypeError,AttributeError)as exc:want=None;samples=[];rejected=True;error=type(exc).__name__
        p=subprocess.run([str(a.executable),str(kind),str(layout),str(storage),str(labels)],input=payload,text=True,capture_output=True)
        differences=[]
        if rejected:
            passed=p.returncode!=0 and 'dense input'in p.stdout
            if not passed:differences.append('rejection')
            native=None
        else:
            assert p.returncode==0,(kind,layout,storage,labels,p.stdout,p.stderr)
            lines=p.stdout.splitlines();native=dict(score=float(lines[0]),samples=np.fromstring(lines[1],sep=' ').tolist())
            tol=3e-6 if kind==1 else 3e-7
            if not np.isclose(native['score'],want,atol=tol,rtol=tol):differences.append('score')
            if len(native['samples'])!=len(samples)or not np.allclose(native['samples'],samples,atol=tol,rtol=tol):differences.append('samples')
        records.append(dict(kind=kind,layout=layout,storage=storage,labels=labels,source_score=want,source_samples=samples,source_rejected=rejected,source_error=error,native=native,differences=differences,stdout=p.stdout,stderr=p.stderr))
    assert frozen=={p:sha(p)for p in frozen};failures=[i for i,r in enumerate(records)if r['differences']]
    a.report.write_text(json.dumps(dict(cases=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Likelihood bridge:',len(records),'cases;',len(failures),'strict failures');raise SystemExit(bool(failures))


if __name__=='__main__':main()
