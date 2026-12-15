"""Compare DBSCAN labels, core rows and owned components with sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, issparse
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances


def custom_distance(x,y):
    x=x.toarray().ravel() if issparse(x) else x
    y=y.toarray().ravel() if issparse(y) else y
    return np.sqrt(np.sum((x-y)**2))


def options(c):
    p=c['p'];v=c['variant'];kw={}
    if v==1:kw['metric_params']={'p':3.,'w':np.arange(1,p+1)/p}
    if v==2:kw['metric_params']={'V':np.arange(1,p+1,dtype=float)}
    if v==3:kw['metric_params']={'VI':np.diag(1/np.arange(1,p+1))}
    if v==4:kw.update(p=None,metric_params={'p':3.})
    if v in [5,7]:kw['p']=None
    if v==6:kw['metric']=custom_distance
    return kw


def fixtures():
    rng=np.random.RandomState(317)
    for n,p in [(9,2),(17,2),(31,18)]:
        x=np.round(rng.normal(size=(n,p)),1);x[rng.random_sample(x.shape)<.5]=0;x[-1]=x[0]
        for v,algorithm,storage,weighting in itertools.product(range(1,9),['auto','brute','kd_tree','ball_tree'],range(2),range(3)):
            metric={1:'minkowski',2:'seuclidean',3:'mahalanobis',4:'minkowski',5:'euclidean',6:'euclidean',7:'minkowski',8:'pyfunc'}[v]
            weights=[None,np.resize([2.,-1.,.5,0.,3.],n),np.resize([1e16,1.,-1e16,1.,2.,-2.,0.],n)][weighting]
            yield dict(n=n,p=p,variant=v,metric=metric,power=2.,algorithm=algorithm,storage=storage,weighting=weighting,eps=1.5,min_samples=2,leaf_size=3),x.copy(),csr_matrix(x) if storage else x.copy(),weights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--report', required=True, type=Path)
    a = ap.parse_args()
    records, accepted, payloads = [], [], []
    for case, dense, x, weights in fixtures():
        c = case
        text = (f'{c["n"]} {c["p"]} {int(bool(c["storage"]))} {int(weights is not None)} '
                f'{c["metric"]} {c["algorithm"]} {c["eps"]} {c["power"]} '
                f'{c["min_samples"]} {c["leaf_size"]} {c["variant"]}\n')
        text += '\n'.join(' '.join(map(str, row)) for row in dense) + '\n'
        text += ' '.join(map(str, np.ones(c['n']) if weights is None else weights)) + '\n'
        if issparse(x):
            text += (str(x.nnz) + '\n' + ' '.join(map(str, x.indptr + 1)) + '\n' +
                     ' '.join(map(str, x.indices + 1)) + '\n' + ' '.join(map(str, x.data)) + '\n')
        record = dict(case=c, differences=[])
        records.append(record)
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                kw=dict(eps=c['eps'],min_samples=c['min_samples'],metric=c['metric'],p=c['power'],algorithm=c['algorithm'],leaf_size=c['leaf_size']);kw.update(options(c));model=DBSCAN(**kw)
                model.fit(x, sample_weight=weights)
            except (ValueError, TypeError) as error:
                record['source_error'] = dict(type=type(error).__name__, message=str(error))
                native = subprocess.run([str(a.executable)], input=text, capture_output=True, text=True)
                record['native_returncode'] = native.returncode
                record['native_output'] = native.stdout + native.stderr
                if not native.returncode or 'fscikit-learn:' not in record['native_output'] or any(t in record['native_output'] for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):
                    record['differences'].append('Source rejection not matched')
                continue
        components = model.components_
        record['source'] = dict(labels=model.labels_.tolist(), core=(model.core_sample_indices_ + 1).tolist(),
                                components=(components.toarray() if issparse(components) else components).ravel().tolist())
        if issparse(components):
            record['source'].update(data=components.data.tolist(), indices=(components.indices + 1).tolist(),
                                    indptr=(components.indptr + 1).tolist())
        accepted.append(record)
        payloads.append(text)
    payload = ''.join(payloads)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.with_suffix('.in').write_text(payload)
    native = subprocess.run([str(a.executable)], input=payload, capture_output=True, text=True)
    a.report.with_suffix('.stdout').write_text(native.stdout)
    a.report.with_suffix('.stderr').write_text(native.stderr)
    lines = native.stdout.splitlines()
    for i, record in enumerate(accepted):
        chunk = lines[7*i:7*i+7]
        if len(chunk) != 7:
            record['differences'].append('missing native output')
            continue
        record['native'] = dict(metadata=chunk[0])
        for label, line in zip(['labels', 'core', 'components', 'data', 'indices', 'indptr'], chunk[1:]):
            values = np.fromstring(line, sep=' ')
            record['native'][label] = values.tolist()
            want = record['source'].get(label, [])
            try:
                if label in ['components', 'data']:
                    np.testing.assert_allclose(values, want, rtol=2e-12, atol=2e-12, equal_nan=True)
                else:
                    np.testing.assert_array_equal(values, want)
            except AssertionError:
                record['differences'].append(label)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result = dict(configurations=len(records), source_successes=len(accepted),
                  source_rejections=len(records)-len(accepted), native_returncode=native.returncode,
                  failed_configurations=sum(bool(r['differences']) for r in records), records=records,
                  sklearn=sklearn.__version__, numpy=np.__version__,
                  input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                  sha256={str(p): sha(p) for p in [Path(__file__), a.executable, Path('src/sklearn_dbscan.f90')]})
    a.report.write_text(json.dumps(result, indent=2) + '\n')
    print({k: v for k, v in result.items() if k not in ['records', 'sha256']})
    assert not result['failed_configurations'] and not native.returncode


if __name__ == '__main__':
    main()
