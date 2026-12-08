"""Joint target-regressor CV/search routing against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from sklearn.linear_model import MultiTaskElasticNet,MultiTaskLasso,MultiTaskElasticNetCV,MultiTaskLassoCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,cross_validate,cross_val_predict


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def configurations():
    for seed,kind,shape,graph in itertools.product([17,61],range(6),range(2),range(3)):
        for weighted in range(2 if kind==5 else 1):
            yield dict(seed=seed,kind=kind,k=shape+2 if kind<4 else shape+1,rank=2 if kind<4 or shape else 1,graph=graph,weighted=weighted)
    for seed,shape in itertools.product([17,61],range(2)):
        yield dict(seed=seed,kind=4,k=shape+1,rank=shape+1,graph=3,weighted=0)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(24,3))
    y=x@rng.normal(size=(3,c['k']))+rng.normal(scale=.1,size=(24,c['k']))+np.arange(c['k'])+2
    w=rng.uniform(.1,2,24);w[::7]=0
    return x,y,w


def source(c):
    x,y,w=fixture(c);yy=y[:,0] if c['rank']==1 else y;kind=c['kind']
    common=dict(alpha=.03,tol=1e-9,max_iter=2000,warm_start=True)
    cv=dict(alphas=[.1,.01],cv=3,n_alphas=4,eps=.05,tol=1e-9,max_iter=2000)
    base=[MultiTaskElasticNet(**common),MultiTaskLasso(**common),MultiTaskElasticNetCV(l1_ratio=[.25,.75],**cv),
          MultiTaskLassoCV(**cv),GaussianProcessRegressor(alpha=.1,kernel=RBF(.7),optimizer=None),KernelRidge(alpha=.1,kernel='linear',gamma=.4)][kind]
    first='alpha';first_values=[.01,.1]
    if kind==0:second='l1_ratio';second_values=[.25,.75]
    elif kind==1:second='tol';second_values=[1e-4,1e-9]
    elif kind==2:first='alphas';first_values=[None,[.1,.01]];second='l1_ratio';second_values=[.5,[.25,.75]]
    elif kind==3:first='alphas';first_values=[None,[.1,.01]];second='tol';second_values=[1e-4,1e-9]
    elif kind==4:first_values=[.03,.2];second='normalize_y';second_values=[False,True]
    else:first_values=[.1,[.2] if c['k']==1 else [.2,.4]];second='kernel';second_values=['linear','rbf']
    target=TransformedTargetRegressor(regressor=base,transformer=StandardScaler(with_mean=kind<4,with_std=kind<4))
    model=target;prefix='regressor__';weight_name='sample_weight'
    if c['graph'] in [1,2]:
        model=Pipeline([('scale',StandardScaler()),('target',target)]);prefix='target__regressor__';weight_name='target__sample_weight'
        if c['graph']==2:model=Pipeline([('inner',model)]);prefix='inner__'+prefix;weight_name='inner__'+weight_name
    elif c['graph']==3:model=base;prefix=''
    kwargs={weight_name:w} if c['weighted'] else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(x,2*yy+1,**kwargs)
        result=cross_validate(model,x,yy,cv=3,scoring='neg_mean_squared_error',return_train_score=True,params=kwargs,error_score='raise')
        oof=cross_val_predict(model,x,yy,cv=3,params=kwargs)
        search=GridSearchCV(model,{prefix+first:first_values,prefix+second:second_values},cv=3,scoring='neg_mean_squared_error',error_score='raise').fit(x,yy,**kwargs)
    split=np.column_stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)])
    arrays=[result['test_score'],result['train_score'],oof,split,search.cv_results_['mean_test_score'],search.predict(x),
            np.array([search.best_index_+1,search.best_score_,search.score(x,yy)]),model.predict(x)]
    return [np.asarray(v).ravel(order='F').tolist() for v in arrays]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--oracles',type=Path);ap.add_argument('--write-oracles',type=Path);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    cases=list(configurations());versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__);official=Path(sklearn.__file__).parent
    files=[Path(__file__),*[official/p for p in ['compose/_target.py','linear_model/_coordinate_descent.py','gaussian_process/_gpr.py','kernel_ridge.py','model_selection/_search.py','model_selection/_validation.py','pipeline.py']]]
    hashes={str(p.resolve()):sha(p) for p in files}
    if a.oracles:
        oracle=json.loads(a.oracles.read_text());assert oracle['inputs_sha256']==hashes and oracle['versions']==versions
        assert [r['case'] for r in oracle['records']]==cases;expected=[r['expected'] for r in oracle['records']]
    else:
        expected=[]
        for i,c in enumerate(cases):
            expected.append(source(c))
            if (i+1)%22==0:print('Joint target search Source',i+1,'/',len(cases),flush=True)
        if a.write_oracles:a.write_oracles.write_text(json.dumps(dict(versions=versions,inputs_sha256=hashes,records=[dict(case=c,expected=e) for c,e in zip(cases,expected)]),indent=2)+'\n')
    chunks=[]
    for c in cases:
        x,y,w=fixture(c);chunks.append('\n'.join([f"24 3 {c['k']} {c['kind']} {c['graph']} {c['rank']} {c['weighted']} {c['seed']}",
          ' '.join(map(repr,x.ravel(order='F').tolist())),' '.join(map(repr,y.ravel(order='F').tolist())),' '.join(map(repr,w.tolist()))]))
    a.report.parent.mkdir(parents=True,exist_ok=True);inputs=a.report.with_suffix('.input.txt');inputs.write_text('\n'.join(chunks)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=inputs.read_text(),capture_output=True,text=True);stdout=a.report.with_suffix('.stdout.txt');stdout.write_text(p.stdout)
    lines=p.stdout.splitlines();names=['test_scores','train_scores','oof','grid_splits','grid_means','refit','selection_score','prototype'];records=[];failures=[]
    for i,(c,want) in enumerate(zip(cases,expected)):
        checks=[]
        if len(lines)>=8*(i+1):
            for name,line,ref in zip(names,lines[8*i:8*(i+1)],want):
                got=np.fromstring(line,sep=' ');ref=np.asarray(ref);passed=got.shape==ref.shape and np.allclose(got,ref,rtol=3e-7,atol=3e-8)
                checks.append(dict(name=name,passed=bool(passed),actual=got.tolist(),expected=ref.tolist()))
        passed=len(checks)==8 and all(r['passed'] for r in checks);row=dict(case=c,passed=passed,checks=checks);records.append(row)
        if not passed:
            failures.append(row)
            if len(failures)<=10:print('FAIL',c,[r['name'] for r in checks if not r['passed']],flush=True)
    files += [root/'src/sklearn_search_adapters.f90',root/'src/sklearn_matrix_models.f90',root/'app/reference_target_joint_search_driver.f90',a.executable,inputs,stdout]
    if a.oracles:files.append(a.oracles)
    if a.write_oracles:files.append(a.write_oracles)
    result=dict(passed=p.returncode==0 and not failures and len(lines)==8*len(cases),returncode=p.returncode,stderr=p.stderr,versions=versions,configurations=len(cases),groups=sum(len(r['checks']) for r in records),records=records,failures=failures,inputs_sha256={str(p.resolve()):sha(p) for p in files})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Joint target search',len(cases),'cases;',len(failures),'failures; returncode',p.returncode,flush=True)
    if p.returncode:print(p.stderr[-1800:],flush=True)
    raise SystemExit(not result['passed'])


if __name__=='__main__':main()
