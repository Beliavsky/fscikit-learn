"""Nested alpha/ratio grids for four sklearn 1.6.1 coordinate-CV estimators."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from sklearn.linear_model import ElasticNetCV,LassoCV,MultiTaskElasticNetCV,MultiTaskLassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def configurations():
    for seed,kind,shape,graph,weighted,variant in itertools.product([17,61],range(4),range(2),range(3),range(2),range(2)):
        if kind>=2 and weighted:continue
        yield dict(seed=seed,kind=kind,k=1 if kind<2 else shape+1,rank=shape+1 if kind<2 else 2,graph=graph,weighted=weighted,variant=variant)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(24,3));y=x@rng.normal(size=(3,c['k']))+rng.normal(scale=.1,size=(24,c['k']))
    y+=np.arange(c['k'])+1;w=rng.uniform(.1,2,24);w[::7]=0
    return x,y,w


def leaf(model):
    if isinstance(model,Pipeline):return leaf(model.steps[-1][1])
    if isinstance(model,TransformedTargetRegressor):return leaf(model.regressor_)
    return model


def state(model):
    m=leaf(model);mse=np.asarray(m.mse_path_)
    if mse.ndim==2:mse=mse[None,:,:]
    alphas=np.asarray(m.alphas_)
    if alphas.ndim==1 and mse.shape[0]>1:alphas=np.tile(alphas,(mse.shape[0],1))
    return [np.array([m.alpha_,getattr(m,'l1_ratio_',1.)]),np.asarray(m.coef_).ravel(order='C'),np.atleast_1d(m.intercept_),
            alphas.ravel(order='C'),mse.transpose(1,2,0).ravel(order='F')]


def source(c):
    x,y,w=fixture(c);yy=y[:,0] if c['rank']==1 else y;kind=c['kind'];lasso=kind%2==1
    options=dict(cv=3,n_alphas=4,eps=.05,tol=1e-9,max_iter=2000,random_state=c['seed'],
                 selection='random' if c['variant'] else 'cyclic',fit_intercept=not c['weighted'],alphas=[.1,.01,.1,.3])
    if not lasso:options['l1_ratio']=[.25,.75]
    if kind<2:options.update(positive=bool(c['variant']),precompute=True if c['variant'] else 'auto')
    base=[ElasticNetCV,LassoCV,MultiTaskElasticNetCV,MultiTaskLassoCV][kind](**options)
    graph=c['graph'];model=base;prefix='';weight_name='sample_weight'
    if graph==1 or (graph==2 and kind>=2):
        model=Pipeline([('scale',StandardScaler()),('cv',base)]);prefix='cv__';weight_name='cv__sample_weight'
        if graph==2:model=Pipeline([('inner',model)]);prefix='inner__cv__';weight_name='inner__cv__sample_weight'
    elif graph==2:
        model=TransformedTargetRegressor(regressor=base,transformer=StandardScaler());prefix='regressor__'
    kwargs={weight_name:w} if c['weighted'] else {}
    grid={prefix+'alphas':[None,[.3,.03,.003]],prefix+('fit_intercept' if lasso else 'l1_ratio'):[False,True] if lasso else [.5,[.2,.8]]}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(x,2*yy+1,**kwargs);before=state(model)
        search=GridSearchCV(model,grid,cv=3,scoring='neg_mean_squared_error',error_score='raise').fit(x,yy,**kwargs)
    splits=np.column_stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)])
    metadata=np.zeros((8,len(search.cv_results_['params'])))
    for j,item in enumerate(search.cv_results_['params']):
        alpha=item[prefix+'alphas']
        if alpha is not None:metadata[0,j]=1;metadata[1:4,j]=alpha
        if lasso:metadata[7,j]=item[prefix+'fit_intercept']
        else:
            ratio=np.atleast_1d(item[prefix+'l1_ratio']);metadata[4,j]=len(ratio);metadata[5:5+len(ratio),j]=ratio
    return [np.asarray(v).ravel(order='F').tolist() for v in before+[splits,search.cv_results_['mean_test_score'],metadata,search.predict(x),
            np.array([search.best_index_+1,search.best_score_,search.score(x,yy)]),model.predict(x)]+state(search.best_estimator_)]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--oracles',type=Path);ap.add_argument('--write-oracles',type=Path);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    cases=list(configurations());versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__);official=Path(sklearn.__file__).parent
    source_files=[Path(__file__),*[official/p for p in ['linear_model/_coordinate_descent.py','model_selection/_search.py','compose/_target.py','pipeline.py']]]
    hashes={str(p.resolve()):sha(p) for p in source_files}
    if a.oracles:
        oracle=json.loads(a.oracles.read_text());assert oracle['versions']==versions and oracle['inputs_sha256']==hashes
        assert [r['case'] for r in oracle['records']]==cases;expected=[r['expected'] for r in oracle['records']]
    else:
        expected=[]
        for i,c in enumerate(cases):
            expected.append(source(c))
            if (i+1)%48==0:print('Coordinate CV Source oracles',i+1,'/',len(cases),flush=True)
        if a.write_oracles:a.write_oracles.write_text(json.dumps(dict(versions=versions,inputs_sha256=hashes,records=[dict(case=c,expected=e) for c,e in zip(cases,expected)]),indent=2)+'\n')
    chunks=[]
    for c in cases:
        x,y,w=fixture(c);chunks.append('\n'.join([f"24 3 {c['k']} {c['kind']} {c['graph']} {c['rank']} {c['weighted']} {c['variant']} {c['seed']}",
             ' '.join(map(repr,x.ravel(order='F').tolist())),' '.join(map(repr,y.ravel(order='F').tolist())),' '.join(map(repr,w.tolist()))]))
    a.report.parent.mkdir(parents=True,exist_ok=True);inputs=a.report.with_suffix('.input.txt');inputs.write_text('\n'.join(chunks)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=inputs.read_text(),capture_output=True,text=True);stdout=a.report.with_suffix('.stdout.txt');stdout.write_text(p.stdout)
    lines=p.stdout.splitlines();records=[];failures=[]
    names=['prototype_selection','prototype_coef','prototype_intercept','prototype_alphas','prototype_mse','splits','means','candidate_values','prediction','selection_score','prototype_prediction',
           'selected_selection','selected_coef','selected_intercept','selected_alphas','selected_mse']
    for i,(c,want) in enumerate(zip(cases,expected)):
        checks=[]
        if len(lines)>=16*(i+1):
            for name,line,ref in zip(names,lines[16*i:16*(i+1)],want):
                got=np.fromstring(line,sep=' ');ref=np.asarray(ref);passed=got.shape==ref.shape and np.allclose(got,ref,rtol=5e-7,atol=5e-8)
                checks.append(dict(name=name,passed=bool(passed),actual=got.tolist(),expected=ref.tolist()))
        passed=len(checks)==16 and all(v['passed'] for v in checks);row=dict(case=c,passed=passed,checks=checks);records.append(row)
        if not passed:
            failures.append(row)
            if len(failures)<=10:print('FAIL',c,[v['name'] for v in checks if not v['passed']],flush=True)
    files=source_files+[root/'src/sklearn_search_adapters.f90',root/'src/sklearn_matrix_models.f90',root/'app/reference_coordinate_cv_parameter_driver.f90',a.executable,inputs,stdout]
    if a.oracles:files.append(a.oracles)
    if a.write_oracles:files.append(a.write_oracles)
    result=dict(passed=p.returncode==0 and not failures and len(lines)==16*len(cases),returncode=p.returncode,stderr=p.stderr,versions=versions,
                configurations=len(cases),groups=sum(len(r['checks']) for r in records),records=records,failures=failures,inputs_sha256={str(p.resolve()):sha(p) for p in files})
    a.report.write_text(json.dumps(result,indent=2)+'\n');print('Coordinate CV parameters',len(cases),'cases;',len(failures),'failures; returncode',p.returncode,flush=True)
    if p.returncode:print(p.stderr[-2000:],flush=True)
    raise SystemExit(not result['passed'])


if __name__=='__main__':main()
