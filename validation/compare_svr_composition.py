"""SVR/NuSVR/LinearSVR constructor controls through target wrappers and pipelines, sklearn 1.6.1."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, itertools, json, os, subprocess, sys, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.svm import SVR, NuSVR, LinearSVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from compare_union_mixed import sparse

SOLVERS = ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']
MODES = [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]
SHAPES = [(1, 1, 0, 1, 1, 1), (2, 1, 1, 0, 0, 0), (2, 2, 0, 1, 1, 0), (2, 2, 1, 0, 1, 1)]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configurations():
    shapes=[(1,1,0,0,0,1),(2,1,0,1,1,0),(1,1,1,0,1,1),(2,1,1,1,0,1)]
    for seed,(graph,trans),shape,layout,kind,variant in itertools.product([17,61],MODES,shapes,range(3),range(3),range(2)):
        rank,k,inp,query,weighted,intercept=shape
        for kernel,limit in ([(0,1),(1,-1),(2,30),(3,200)] if kind<2 else [(0,1),(0,200)]):
            yield dict(seed=seed,graph=graph,trans=trans,rank=rank,k=k,input=inp,query=query,
                       weighted=weighted,intercept=intercept,layout=layout,kind=kind,variant=variant,
                       kernel=kernel,limit=limit,positive=variant,tol=1e-6)
    for (graph,trans),kind,inp in itertools.product(MODES,range(3),range(2)):
        yield dict(seed=17,graph=graph,trans=trans,rank=2,k=2,input=inp,query=inp,weighted=1,
                   intercept=1,layout=0,kind=kind,variant=0,kernel=1 if kind<2 else 0,limit=100,
                   positive=1,tol=1e-6)
    for (graph,trans),kind,inp,query in itertools.product(MODES,range(3),range(2),range(2)):
        yield dict(seed=17,graph=graph,trans=trans,rank=1,k=1,input=inp,query=query,weighted=1,
                   intercept=1,layout=0,kind=kind,variant=0,kernel=1 if kind<2 else 0,limit=0,
                   positive=1,tol=1e-6)
    for (graph,trans),inp,query in itertools.product(MODES,range(2),range(2)):
        yield dict(seed=17,graph=graph,trans=trans,rank=1,k=1,input=inp,query=query,weighted=1,
                   intercept=1,layout=0,kind=2,variant=1,kernel=0,limit=0,positive=1,tol=1e-6)
    for (graph,trans),inp,variant,(limit,tol) in itertools.product(MODES,range(2),range(2),[(-1,1e-6),(1,0.)]):
        yield dict(seed=17,graph=graph,trans=trans,rank=2,k=1,input=inp,query=inp,weighted=1,
                   intercept=1,layout=0,kind=2,variant=variant,kernel=0,limit=limit,positive=1,tol=tol)


def fixture(c):
    rng = np.random.RandomState(c['seed']); n = 19 if c['seed'] == 17 else 31
    x = rng.normal(1, .5, (n, 4)); q = rng.normal(1, .5, (4, 4))
    x[::3, ::2] = 0; q[::2, ::2] = 0
    y = x@np.array([[2., -1.], [-1.3, 3.], [.7, -.3], [.1, .4]])[:, :c['k']]+rng.normal(0, .03, (n, c['k']))
    weights = rng.uniform(.1, 2, n); weights[::7] = 0
    if c['kind']<2 and c['kernel']==3: q=q@x.T;x=x@x.T
    return sparse(x, c['layout']), sparse(q, c['layout']), y, weights


def source(c):
    x, q, y, weights = fixture(c)
    x = x if c['input'] else x.toarray(); q = q if c['query'] else q.toarray()
    options=dict(C=1.3,tol=c['tol'],max_iter=c['limit'])
    if c['kind']<2:
        options.update(kernel=['linear','rbf','poly','precomputed'][c['kernel']],gamma='auto' if c['variant'] else 'scale',degree=2,coef0=.2,shrinking=bool(c['positive']))
        if c['kind']==0:options['epsilon']=.07
        else:options['nu']=.4
    else:
        options.update(epsilon=.07,fit_intercept=bool(c['intercept']),random_state=17,
                       loss='squared_epsilon_insensitive' if c['variant'] else 'epsilon_insensitive',dual=False if c['variant'] else 'auto')
    leaf=[SVR,NuSVR,LinearSVR][c['kind']](**options)
    model = leaf if c['graph'] == 1 else TransformedTargetRegressor(regressor=leaf, transformer=StandardScaler() if c['trans'] else None)
    if c['graph']: model = Pipeline([('regression', model)])
    kwargs = ({'regression__sample_weight': weights} if c['graph'] else {'sample_weight': weights}) if c['weighted'] else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); model.fit(x, y[:, 0] if c['rank'] == 1 else y, **kwargs)
        final = model[-1] if c['graph'] else model
        fitted = final if c['graph'] == 1 else final.regressor_
        coef=fitted.coef_ if c['kind']==2 else fitted.dual_coef_
        if sp.issparse(coef):coef=coef.toarray()
        coef=np.atleast_2d(coef);bias=np.asarray(fitted.intercept_).reshape(-1)
        raw = np.asarray(fitted.predict(q)).reshape(q.shape[0], -1)
        pred = np.asarray(model.predict(q)).reshape(q.shape[0], -1)
        sx, _, _, _ = fixture(c); sx = sx if c['query'] else sx.toarray()
        train = np.asarray(model.predict(sx)).reshape(sx.shape[0], -1)
        scores = [model.score(sx, y), model.score(sx, y, sample_weight=weights)]
        support=[] if c['kind']==2 else fitted.support_.tolist()
        meta=[int(fitted.n_features_in_),int(fitted.n_iter_),len(support),-1 if c['kind']==2 else int(fitted.fit_status_)]
        parameters=[0. if c['kind']==2 else float(fitted._gamma),.4 if c['kind']==1 else .07]
    return dict(metadata=meta,support=support,parameters=parameters,
                matrices=[dict(shape=list(a.shape),data=a.ravel().tolist()) for a in [coef,bias[:,None],raw,pred,train]],
                scores=scores,warnings=[type(w.message).__name__ for w in caught])


def encode(c):
    x, q, y, weights = fixture(c)
    fields = [x.shape[0], x.shape[1], q.shape[0], c['k'], x.nnz, q.nnz]+[c[k] for k in
        ['kind', 'trans', 'rank', 'weighted', 'input', 'query', 'graph', 'positive', 'intercept']]+[c['kernel'], c['limit'], c['variant'], c['tol']]
    lines = [' '.join(map(str, fields))]
    for v in [x, q]:
        lines += [' '.join(map(str, v.indptr+1)), ' '.join(map(str, v.indices+1)), ' '.join(format(a, '.17g') for a in v.data)]
    lines += [' '.join(format(a, '.17g') for a in y.T.ravel()), ' '.join(format(a, '.17g') for a in weights)]
    return '\n'.join(lines)+'\n'


def parse(lines, i):
    meta = list(map(int, lines[i].split())); assert len(meta) == 4
    support=list(map(int,lines[i+1].split()));parameters=list(map(float,lines[i+2].split()));i+=3;values=[]
    for _ in range(5):
        shape = list(map(int, lines[i].split())); data = list(map(float, lines[i+1].split())); i += 2
        assert len(shape) == 2 and len(data) == np.prod(shape)
        values.append(dict(shape=shape, data=data))
    scores = list(map(float, lines[i].split())); assert len(scores) == 2
    return dict(metadata=meta, support=support, parameters=parameters, matrices=values, scores=scores), i+1


def differences(a, b):
    diff = [k for k in ['metadata', 'support'] if a[k] != b[k]]
    if not np.allclose(a['parameters'],b['parameters'],rtol=3e-13,atol=3e-13,equal_nan=True):diff.append('parameters')
    for i, (v, w) in enumerate(zip(a['matrices'], b['matrices'])):
        if v['shape'] != w['shape']: diff.append('shape:'+str(i))
        if len(v['data']) != len(w['data']) or not np.allclose(v['data'], w['data'], rtol=3e-6, atol=3e-6, equal_nan=True): diff.append('data:'+str(i))
    if not np.allclose(a['scores'], b['scores'], rtol=3e-6, atol=3e-6, equal_nan=True): diff.append('scores')
    return diff


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--executable', type=Path, required=True); ap.add_argument('--report', type=Path, required=True); a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    from sklearn.svm import _base, _classes
    paths = [Path(__file__), root/'validation/compare_union_mixed.py', root/'app/reference_svr_composition_driver.f90',
             Path(sys.executable), a.executable, Path(_classes.__file__), Path(_base.__file__), Path(sklearn.compose._target.__file__), *root.glob('src/*.f90')]
    frozen = {str(p.resolve()): sha(p) for p in paths}; records = []
    for c in configurations():
        try: records.append(dict(config=c, source=source(c)))
        except (ValueError, TypeError) as e: records.append(dict(config=c, source_error=str(e), source_error_type=type(e).__name__))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records, inputs_sha256=frozen), indent=2)+'\n')
    accepted = [r for r in records if 'source' in r]
    p = subprocess.run([str(a.executable.resolve())], input=''.join(encode(r['config']) for r in accepted), capture_output=True, text=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout); a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures = []; i = 0
    if p.returncode: failures.append(dict(returncode=p.returncode, stdout=p.stdout[-1000:], stderr=p.stderr[-3000:]))
    else:
        lines = p.stdout.splitlines()
        for number, r in enumerate(records):
            if 'source' not in r: continue
            r['native'], i = parse(lines, i); diff = differences(r['native'], r['source'])
            if diff: failures.append(dict(index=number, differences=diff))
        assert i == len(lines)
    errors = [(i, r) for i, r in enumerate(records) if 'source_error' in r]
    def reject(item):
        number, r = item; c = r['config']
        p = subprocess.run([str(a.executable.resolve())], input=encode(c), capture_output=True, text=True)
        if c['k']>1:
            expected='SVR matrix fit requires one response' if c['graph']==1 or c['input'] else 'TransformedTargetRegressor base has no joint multi-target fit'
        elif c['kind']==2 and c['limit']<0:expected='LinearSVR max_iter must be nonnegative'
        elif c['kind']==2 and c['tol']<=0:expected='linear SVM tolerance must be positive'
        elif c['kernel']==3 and c['input']:expected='kernel SVM precomputed inputs must be dense'
        else:expected='cannot use CSR input in kernel SVM trained on dense data'
        r.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr, native_error=expected)
        r['native_error_observed'] = bool(p.returncode) and expected in p.stdout and not any(s in p.stderr for s in ['SIGFPE', 'SIGSEGV', 'Fortran runtime error'])
        return number if not r['native_error_observed'] else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        failures += [dict(index=i, rejection=True) for i in pool.map(reject, errors) if i is not None]
    assert frozen == {p: sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records), accepted=len(accepted), rejected=len(errors), records=records,
        failures=failures, inputs_sha256=frozen, rtol=3e-6, atol=3e-6,
        versions=dict(sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__)), indent=2)+'\n')
    print('SVR composition:', len(records), 'configurations;', len(failures), 'failures', failures[:10], flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__': main()
