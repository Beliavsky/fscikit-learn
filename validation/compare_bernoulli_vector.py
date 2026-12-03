"""BernoulliNB vector-alpha broadcasting, dense/CSR and streaming vs sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy, sklearn
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import BernoulliNB
import sklearn.naive_bayes as source


def sparse(x, duplicate):
    if not duplicate:
        return csr_matrix(x)
    n, p = x.shape
    return csr_matrix((np.repeat(x.ravel()/2, 2),
        np.tile(np.repeat(np.arange(p), 2), n), np.arange(n+1)*2*p), shape=x.shape)


def block(x, q, y, w, classes, storage, duplicate, stream, raw, force, alpha, predict=1):
    n, p = x.shape
    lines = [f'{n} {p} {len(q)} {len(classes)} {storage} {duplicate} {stream} 1 '
             f'{int(not raw)} {force} 0 1 .3', ' '.join(map(str, alpha)), str(predict)]
    for a in [x, q]:
        lines += [' '.join(map(str, row)) for row in a]
    for a in [y, np.resize(classes, len(q)), classes, w]:
        lines += [' '.join(map(str, a))]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    binary_sha = sha(args.executable)
    fields = ['meta','classes','class_count','feature_count','feature_log_prob',
              'class_log_prior','joint','log_proba','proba','predict']
    cases = []; rejected_predictions = []; warnings_count = 0
    grid = itertools.product([0,7,42], [(1,1),(2,2),(3,3),(5,5),(1,4),(2,1),(5,1)],
                             range(4), range(4), range(3), [0,1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for seed, (k,p), kind, storage, smoothing, stream in grid:
            index = len(cases); n = 17; m = 5
            rng = np.random.RandomState(seed+13*p+31*k)
            x = rng.randint(0,2,(n,p)).astype(float); q = rng.randint(0,2,(m,p)).astype(float)
            raw = kind in (1,2)
            if kind == 1:
                x = rng.uniform(-.5,1.5,(n,p)); q = rng.uniform(-1,2,(m,p))
            if kind == 2:
                x = rng.randint(0,4,(n,p)).astype(float); q = rng.uniform(-1,3,(m,p))
            if kind == 3:
                x[:] = 0; q[:] = 0
            classes = np.arange(k)*7-9; y = np.resize(classes,n); rng.shuffle(y)
            w = rng.uniform(.1,2,n); w[::5] = 0
            if index % 11 == 0: w[::3] *= -1
            if index % 23 == 0: w[:] = 0
            alpha = (np.full(p,.3) if smoothing == 0 else
                     np.resize([0.,1e-12,.2,2.,.7],p) if smoothing == 1 else
                     np.resize([3.,.05,1.,.1,5.],p))
            force = (index // 2) % 2; duplicate = int(index % 3 == 0)
            model = BernoulliNB(alpha=alpha.copy(), force_alpha=bool(force),
                                binarize=None if raw else .3)
            snapshots = []; predict_ok = True
            batches = 3 if stream else 1
            for batch in range(batches):
                if batch == 1: model.alpha = model.alpha[::-1].copy()
                first = batch*n//batches; last = (batch+1)*n//batches
                xx = sparse(x[first:last],duplicate) if storage in (1,3) else x[first:last]
                qq = sparse(q,duplicate) if storage in (1,2) else q
                if stream:
                    model.partial_fit(xx,y[first:last],classes=classes,sample_weight=w[first:last])
                else:
                    model.fit(xx,y,sample_weight=w)
                joint = model._joint_log_likelihood(model._check_X(qq))
                try: prediction = model.predict(qq)
                except IndexError:
                    predict_ok = False; prediction = np.zeros(m)
                values = [[model.n_features_in_,len(model.classes_)], model.classes_,
                    model.class_count_,model.feature_count_,model.feature_log_prob_,
                    model.class_log_prior_,joint,model.predict_log_proba(qq),model.predict_proba(qq),prediction]
                snapshots.append({f:np.array(a,copy=True).ravel(order='F') for f,a in zip(fields,values)})
            lines = block(x,q,y,w,classes,storage,duplicate,stream,raw,force,alpha,int(predict_ok))
            if not predict_ok:
                for snapshot in snapshots: snapshot['predict'] = np.zeros(m)
                if len(rejected_predictions) < 8:
                    failing = lines.copy(); failing[2] = '1'; rejected_predictions.append(failing)
            cases.append((dict(seed=seed,classes=k,features=p,data=kind,storage=storage,
                duplicate=duplicate,stream=stream,smoothing=smoothing,force=force,
                predict_rejected=not predict_ok), lines, snapshots))
        warnings_count = len(caught)
    payload = '\n'.join(line for _,lines,_ in cases for line in lines)+'\n'
    process = subprocess.run([str(args.executable),'features'],input=payload,text=True,capture_output=True)
    assert process.returncode == 0, process.stderr+'\n'+process.stdout[-1000:]
    rows = iter(process.stdout.splitlines()); groups = fits = 0
    for label, _, snapshots in cases:
        for snapshot in snapshots:
            fits += 1
            for field in fields:
                actual = np.fromstring(next(rows),sep=' '); want = snapshot[field]
                if field in ('meta','classes','predict'):
                    np.testing.assert_array_equal(actual,want,err_msg=str((label,field)))
                else:
                    np.testing.assert_allclose(actual,want,rtol=3e-8,atol=3e-8,equal_nan=True,
                                               err_msg=str((label,field)))
                groups += 1
    assert next(rows,None) is None
    guards = []
    for lines in rejected_predictions:
        proc = subprocess.run([str(args.executable),'features'],input='\n'.join(lines)+'\n',
                              text=True,capture_output=True)
        assert proc.returncode != 0 and 'ERROR STOP' in proc.stderr and 'SIGFPE' not in proc.stderr
        guards.append(dict(kind='expanded_prediction',passed=True))
    for k,p in [(2,3),(3,2),(4,3)]:
        x = np.zeros((12,p)); q = x[:2]; y = np.arange(12)%k; alpha = np.full(p,.2)
        for storage in [0,1]:
            try: BernoulliNB(alpha=alpha).fit(x,y)
            except ValueError: pass
            else: raise AssertionError('source accepted incompatible broadcast')
            lines = block(x,q,y,np.ones(12),np.arange(k),storage,0,0,False,1,alpha)
            proc = subprocess.run([str(args.executable),'features'],input='\n'.join(lines)+'\n',
                                  text=True,capture_output=True)
            assert proc.returncode != 0 and 'ERROR STOP' in proc.stderr and 'SIGFPE' not in proc.stderr
            guards.append(dict(kind='incompatible_broadcast',classes=k,features=p,storage=storage,passed=True))
    assert binary_sha == sha(args.executable)
    report = dict(verification_complete=True,configurations=len(cases),fits=fits,groups=groups,
        guards=guards,source_warnings=warnings_count,sklearn=sklearn.__version__,numpy=np.__version__,
        scipy=scipy.__version__,executable_sha256=binary_sha,source_sha256=sha(source.__file__),
        validator_sha256=sha(__file__),input_sha256=hashlib.sha256(payload.encode()).hexdigest(),
        inventory=[label for label,_,_ in cases])
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Bernoulli vector alpha: {len(cases)} configurations, {fits} fits, {groups} groups, {len(guards)} guards PASS')


if __name__ == '__main__': main()
