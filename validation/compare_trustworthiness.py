"""Strict sklearn 1.6.1 trustworthiness dense/CSR, metrics, callbacks and ties."""
from pathlib import Path
import argparse,hashlib,inspect,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def callback(a,b):
    if sp.issparse(a):a=a.toarray().ravel()
    if sp.issparse(b):b=b.toarray().ravel()
    return float(np.sum(np.arange(1,len(a)+1)*np.abs(a-b)))

def vector(x):return ' '.join(format(v,'.17g') for v in np.asarray(x).ravel(order='F'))+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
    args=ap.parse_args();out=args.results_dir;out.mkdir(parents=True,exist_ok=True)
    assert sklearn.__version__=='1.6.1'
    report=dict(status='running',source_version=sklearn.__version__,source_hashes={p:sha(p) for p in {inspect.getsourcefile(o) for o in [trustworthiness,pairwise_distances,NearestNeighbors]}},cases=[],failures=[],source_guards=[])
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    configurations=[]
    metrics=['euclidean','l2','manhattan','l1','cityblock','cosine','minkowski','chebyshev','sqeuclidean','canberra','braycurtis','correlation','seuclidean','mahalanobis','hamming','jaccard','precomputed','haversine','callable','nan_euclidean']
    for seed in [0,42]:
      for n in [7,17,40]:
       for metric in metrics:
        for storage in range(4):
         if storage&1 and metric not in ['euclidean','l2','manhattan','l1','cityblock','cosine','callable']:continue
         configurations.append((seed,n,metric,storage,'random'))
    for seed in [0,42]:
      for n in [5,12,33,70]:
       for pattern in ['grid','duplicate','collapsed','boolean']:
        for metric in ['euclidean','manhattan','cosine','hamming','callable']:
         for storage in range(4):
          if storage&1 and metric=='hamming':continue
          configurations.append((seed,n,metric,storage,pattern))
    for number,(seed,n,metric,storage,pattern) in enumerate(configurations,1):
        rng=np.random.RandomState(seed);x=rng.normal(size=(n,2 if metric=='haversine' else 5));z=rng.normal(size=(n,20 if n==40 else 2))
        if pattern=='grid':x=rng.randint(-2,3,size=x.shape).astype(float);z=rng.randint(-2,3,size=z.shape).astype(float)
        if pattern=='duplicate':x[-3:]=x[0];z[-3:]=z[0]
        if pattern=='collapsed':x[:]=0;z[:]=0
        if pattern=='boolean':x=(x>0).astype(float);z=(z>0).astype(float)
        if metric in ['jaccard','hamming']:x=(x>0).astype(float)
        if metric=='braycurtis':x=np.abs(x)+.1
        if metric=='nan_euclidean':x[::3,0]=np.nan
        if metric=='precomputed':x=pairwise_distances(x)
        k=min(3,(n-1)//2);original=x.copy();embedded=z.copy()
        data=sp.csr_matrix(x) if storage&1 else x
        embedding=sp.csr_matrix(z) if storage&2 else z
        saved_csr=[(a,a.data.copy(),a.indices.copy(),a.indptr.copy()) for a in [data,embedding] if sp.issparse(a)]
        label=f'case_{number:04}'
        payload=vector([n,x.shape[1],z.shape[1],k,storage,int(metric=='callable')]).strip()+' '+('euclidean' if metric=='callable' else metric)+'\n'+vector(x)+vector(z)
        path=out/(label+'_input.txt');path.write_text(payload)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');expected=trustworthiness(data,embedding,n_neighbors=k,metric=callback if metric=='callable' else metric)
        np.testing.assert_array_equal(x,original);np.testing.assert_array_equal(z,embedded)
        for a,values,indices,indptr in saved_csr:
            np.testing.assert_array_equal(a.data,values);np.testing.assert_array_equal(a.indices,indices);np.testing.assert_array_equal(a.indptr,indptr)
        result=subprocess.run([str(args.executable.resolve()),str(path.resolve())],capture_output=True,text=True)
        (out/(label+'_actual.txt')).write_text(result.stdout+result.stderr)
        current=dict(case=number,seed=seed,n=n,metric=metric,storage=storage,pattern=pattern,n_neighbors=k,expected=float(expected),input_sha256=sha(path),source_warnings=[str(w.message) for w in caught]);report['cases'].append(current)
        if result.returncode:report['failures'].append(dict(case=number,reason='native failure'));save();continue
        actual=float(result.stdout.strip());current['actual']=actual;current['max_difference']=abs(actual-expected)
        if not np.isfinite(actual) or abs(actual-expected)>2e-15:report['failures'].append(dict(case=number,reason='numeric mismatch',difference=abs(actual-expected)))
        save()
    x=np.arange(21.).reshape(7,3);z=x[:,:2]
    guards=dict(neighbors_zero=lambda:trustworthiness(x,z,n_neighbors=0),neighbors_large=lambda:trustworthiness(x,z,n_neighbors=4),shape=lambda:trustworthiness(x,z[:6],n_neighbors=2),csr_precomputed=lambda:trustworthiness(sp.csr_matrix(np.ones((7,7))),z,n_neighbors=2,metric='precomputed'),csr_metric=lambda:trustworthiness(sp.csr_matrix(x),z,n_neighbors=2,metric='chebyshev'),nonfinite_embedding=lambda:trustworthiness(x,np.full_like(z,np.nan),n_neighbors=2))
    for name,action in guards.items():
        try:action()
        except (ValueError,TypeError,AttributeError,IndexError) as e:report['source_guards'].append(dict(case=name,exception=type(e).__name__,message=str(e)))
        else:raise AssertionError('Source accepted '+name)
    report['status']='failed' if report['failures'] else 'passed';save();print(f"{report['status']}: {len(configurations)} trustworthiness configurations, {len(report['failures'])} differences",flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
