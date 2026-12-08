"""Decomposition search parameters, clone isolation and sklearn numerical replay."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import scipy, sklearn
from sklearn.base import clone
from sklearn.decomposition import (IncrementalPCA, FastICA, FactorAnalysis, KernelPCA, NMF, MiniBatchNMF,
    LatentDirichletAllocation, SparsePCA, MiniBatchSparsePCA, DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder)

TYPES = (IncrementalPCA, FastICA, FactorAnalysis, KernelPCA, NMF, MiniBatchNMF,
    LatentDirichletAllocation, SparsePCA, MiniBatchSparsePCA, DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder)


def prototype(kind, p=3):
    if kind == 0: return IncrementalPCA(n_components=2, batch_size=7)
    if kind == 1: return FastICA(n_components=2, max_iter=1, random_state=0)
    if kind == 2: return FactorAnalysis(n_components=2, max_iter=1, svd_method='lapack', random_state=0)
    if kind == 3: return KernelPCA(n_components=2, kernel='rbf', gamma=.4, eigen_solver='dense', fit_inverse_transform=True, random_state=0)
    if kind == 4: return NMF(n_components=2, max_iter=1, init='random', solver='mu', tol=0, random_state=0)
    if kind == 5: return MiniBatchNMF(n_components=2, max_iter=1, batch_size=7, init='random', transform_max_iter=5, tol=0, max_no_improvement=None, random_state=0)
    if kind == 6: return LatentDirichletAllocation(n_components=2, max_iter=1, batch_size=7, max_doc_update_iter=15, random_state=0)
    if kind == 7: return SparsePCA(n_components=2, max_iter=1, alpha=.2, random_state=0)
    if kind == 8: return MiniBatchSparsePCA(n_components=2, max_iter=1, batch_size=7, alpha=.2, tol=0, max_no_improvement=None, random_state=0)
    if kind == 9: return DictionaryLearning(n_components=2, max_iter=1, alpha=.2, transform_algorithm='threshold', transform_alpha=.1, random_state=0)
    if kind == 10: return MiniBatchDictionaryLearning(n_components=2, max_iter=1, batch_size=7, alpha=.2, transform_algorithm='threshold', transform_alpha=.1, tol=0, max_no_improvement=None, random_state=0)
    dictionary = np.array([[np.sin(i*3+j)+.1*i for j in range(1,p+1)] for i in (1,2)])
    return SparseCoder(dictionary=dictionary, transform_algorithm='threshold', transform_alpha=.1, transform_n_nonzero_coefs=1)


# Constructor keys are checked against sklearn's own get_params inventory.
KEYS = {
    0: ['n_components', 'batch_size', 'whiten'],
    1: ['n_components', 'max_iter', 'random_state', 'algorithm', 'whiten', 'fun', 'whiten_solver', 'tol'],
    2: ['n_components', 'max_iter', 'tol', 'rotation', 'svd_method', 'iterated_power', 'random_state', 'noise_variance_init'],
    3: ['n_components', 'degree', 'iterated_power', 'random_state', 'max_iter', 'tol', 'gamma', 'coef0', 'alpha', 'remove_zero_eig', 'fit_inverse_transform', 'eigen_solver', 'kernel'],
    4: ['n_components', 'max_iter', 'random_state', 'tol', 'alpha_W', 'alpha_H', 'l1_ratio', 'beta_loss', 'shuffle', 'solver', 'init'],
    5: ['n_components', 'batch_size', 'max_iter', 'random_state', 'max_no_improvement', 'fresh_restarts_max_iter', 'transform_max_iter', 'beta_loss', 'tol', 'alpha_W', 'alpha_H', 'l1_ratio', 'forget_factor', 'fresh_restarts', 'init'],
    6: ['n_components', 'max_iter', 'batch_size', 'evaluate_every', 'max_doc_update_iter', 'random_state', 'doc_topic_prior', 'topic_word_prior', 'learning_decay', 'learning_offset', 'total_samples', 'perp_tol', 'mean_change_tol', 'learning_method'],
    7: ['n_components', 'max_iter', 'random_state', 'alpha', 'ridge_alpha', 'tol', 'method'],
    8: ['n_components', 'batch_size', 'max_iter', 'max_no_improvement', 'random_state', 'alpha', 'ridge_alpha', 'tol', 'method', 'shuffle'],
    9: ['n_components', 'max_iter', 'random_state', 'alpha', 'tol', 'fit_algorithm', 'positive_dict', 'transform_algorithm', 'transform_n_nonzero_coefs', 'transform_max_iter', 'transform_alpha', 'split_sign', 'positive_code'],
    10: ['n_components', 'batch_size', 'random_state', 'max_iter', 'max_no_improvement', 'alpha', 'tol', 'fit_algorithm', 'positive_dict', 'shuffle', 'transform_algorithm', 'transform_n_nonzero_coefs', 'transform_max_iter', 'transform_alpha', 'split_sign', 'positive_code'],
    11: ['transform_algorithm', 'transform_n_nonzero_coefs', 'transform_max_iter', 'transform_alpha', 'split_sign', 'positive_code'],
}


def arrays():
    rng = np.random.RandomState(619)
    return rng.uniform(.1,2,size=(17,3)), rng.uniform(.1,2,size=(3,3))


def fixtures():
    values = dict(n_components=[1, None], batch_size=[5], whiten=[True], max_iter=[3],
        random_state=[7], algorithm=['deflation'], fun=['cube','exp'], whiten_solver=['eigh'], tol=[.02],
        rotation=[None,'varimax','quartimax'], svd_method=['randomized'], iterated_power=[0],
        noise_variance_init=[None,[1.2,.9,1.1]], degree=[2], max_no_improvement=[None,2],
        max_doc_update_iter=[3], gamma=[None,.2], coef0=[.2], alpha=[.4], remove_zero_eig=[True],
        fit_inverse_transform=[False], eigen_solver=['randomized','arpack'], kernel=['poly'],
        alpha_W=[.03], alpha_H=['same',.02], l1_ratio=[.3], beta_loss=['frobenius','kullback-leibler','itakura-saito',1.5],
        shuffle=[True], solver=['cd'], init=[None,'nndsvda'], fresh_restarts_max_iter=[3],
        transform_max_iter=[None,7], forget_factor=[.4], fresh_restarts=[True],
        evaluate_every=[1], doc_topic_prior=[None,.2], topic_word_prior=[None,.3], learning_decay=[.6],
        learning_offset=[4.], total_samples=[1000.], perp_tol=[.2], mean_change_tol=[.1],
        learning_method=['online'], ridge_alpha=[.04], method=['cd'], fit_algorithm=['cd'],
        positive_dict=[True], transform_algorithm=['lasso_cd','omp'], transform_n_nonzero_coefs=[None,1],
        transform_alpha=[None,.4], split_sign=[True], positive_code=[True])
    for kind in range(12):
        yield dict(kind=kind, parameters={})
        for key in KEYS[kind]:
            choices = values[key]
            if key == 'n_components' and kind == 6: choices = [1]
            if key == 'n_components' and kind in (4,5): choices = [1,None,'auto']
            if key == 'batch_size' and kind == 0: choices = [None,5]
            if key == 'whiten' and kind == 1: choices = [False,'arbitrary-variance']
            if key == 'iterated_power' and kind == 3: choices = ['auto',0]
            if key == 'max_iter' and kind == 3: choices = [None,100]
            if key == 'transform_max_iter' and kind in (9,10,11): choices = [7]
            for value in choices:
                parameters = {key: value}
                if key in ('positive_dict','positive_code') and kind in (9,10): parameters['fit_algorithm']='cd'
                yield dict(kind=kind, parameters=parameters)


def canonical(key, value, kind):
    if value is None:
        if key == 'noise_variance_init': return None
        if key == 'init': return 'auto'
        if key == 'rotation': return 'none'
        return -1 if key in ('max_no_improvement','gamma','doc_topic_prior','topic_word_prior','transform_alpha') or key == 'n_components' and kind == 2 else 0
    if key == 'n_components' and value == 'auto': return 0
    if key == 'iterated_power' and value == 'auto': return -1
    if key == 'alpha_H' and value == 'same': return -1
    if key == 'beta_loss' and isinstance(value,str): return {'frobenius':2,'kullback-leibler':1,'itakura-saito':0}[value]
    if key == 'whiten' and kind == 1 and value is False: return 'none'
    return value.tolist() if isinstance(value,np.ndarray) else value


def request(c):
    x,q = arrays()
    text = f"17 3 {c['kind']} {len(c['parameters'])}\n"
    text += ''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in (x,q))
    for key,v in c['parameters'].items():
        tag = 5 if v is None else 3 if isinstance(v,bool) else 2 if isinstance(v,int) else 1 if isinstance(v,float) else 4 if isinstance(v,str) else 6
        text += f'{key} {tag}\n'
        if tag == 3: text += ('T' if v else 'F')+'\n'
        elif tag == 6: text += str(len(v))+'\n'+' '.join(map(str,v))+'\n'
        elif tag != 5: text += str(v)+'\n'
    return text


def source(c):
    x,q = arrays();proto = prototype(c['kind']);assert set(KEYS[c['kind']]) <= set(proto.get_params())
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always');proto.fit(x);before=proto.transform(q).copy()
        model=clone(proto).set_params(**c['parameters'])
        config = {k:canonical(k,model.get_params()[k],c['kind']) for k in KEYS[c['kind']]}
        fit=model.fit_transform(x);train=model.transform(x);query=model.transform(q)
        inverse=model.inverse_transform(query) if hasattr(model,'inverse_transform') and (c['kind'] != 3 or model.fit_inverse_transform) else np.empty(0)
        names=model.get_feature_names_out().tolist();after=proto.transform(q)
    assert np.array_equal(before,after)
    flat=lambda a: a.ravel(order='F').tolist()
    return dict(config=config, metadata=[fit.shape[1],query.shape[1],len(names),int(inverse.size>0)],
        fit=flat(fit), train=flat(train), query=flat(query), inverse=flat(inverse), names=names,
        warnings=[str(v.message) for v in notes])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,root/'app/reference_decomposition_parameters_driver.f90',root/'src/sklearn_decomposition_search.f90',root/'src/sklearn_search_adapters.f90']
    files += [Path(sklearn.__file__).parent/p for p in ['base.py','decomposition/_fastica.py','decomposition/_factor_analysis.py','decomposition/_kernel_pca.py','decomposition/_nmf.py','decomposition/_lda.py','decomposition/_sparse_pca.py','decomposition/_dict_learning.py','decomposition/_incremental_pca.py']]
    frozen={str(p.resolve()):sha(p) for p in files};cases=list(fixtures());expected=[source(c) for c in cases]
    payload=''.join(request(c) for c in cases);proc=subprocess.run([str(args.executable)],input=payload,text=True,capture_output=True)
    args.report.with_suffix('.stdout').write_text(proc.stdout);args.report.with_suffix('.stderr').write_text(proc.stderr)
    rows=iter(proc.stdout.splitlines());records=[]
    for number,(c,want) in enumerate(zip(cases,expected),1):
        header=next(rows,None);assert header==f'CASE {number}',(number,header,proc.returncode,proc.stderr[-2000:])
        config={}
        for _ in range(int(next(rows))):
            key=next(rows).strip();raw=next(rows).strip();target=want['config'][key]
            config[key]=None if raw=='NONE' else raw=='T' if isinstance(target,bool) else raw if isinstance(target,str) else np.fromstring(raw,sep=' ').tolist() if isinstance(target,list) else float(raw)
        metadata=list(map(int,next(rows).split()));actual=dict(config=config,metadata=metadata)
        for field in ('fit','train','query'):actual[field]=np.fromstring(next(rows),sep=' ').tolist()
        actual['names']=[next(rows).strip() for _ in range(metadata[2])];actual['inverse']=np.fromstring(next(rows),sep=' ').tolist()
        before=np.fromstring(next(rows),sep=' ');after=np.fromstring(next(rows),sep=' ');assert np.array_equal(before,after),(c,'prototype isolation')
        differences=[]
        for field in ('config','metadata','names','fit','train','query','inverse'):
            a,b=actual[field],want[field]
            if field in ('config','metadata','names'): passed=a==b
            else: passed=len(a)==len(b) and np.allclose(a,b,atol=3e-6 if c['kind'] in (1,2) else 3e-8,rtol=3e-6 if c['kind'] in (1,2) else 3e-7 if c['kind'] in (3,4) else 3e-8,equal_nan=True)
            if not passed:differences.append(field)
        records.append(dict(case=c,native=actual,source=want,differences=differences,prototype_unchanged=True))
    assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr)
    assert frozen=={p:sha(p) for p in frozen}
    failures=[i for i,r in enumerate(records) if r['differences']]
    args.report.write_text(json.dumps(dict(cases=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Decomposition parameters:',len(records),'cases;',len(failures),'strict failures');raise SystemExit(bool(failures))


if __name__=='__main__':main()
