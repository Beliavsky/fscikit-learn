"""Target-transformer parameter search against local sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import numpy as np
import sklearn
import scipy
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer, FunctionTransformer
from sklearn.model_selection import cross_validate, cross_val_predict, GridSearchCV


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configurations():
    for seed, kind, shape, graph, weighted in itertools.product([17, 61], range(6), [(1, 1), (1, 2), (2, 2)], range(3), range(2)):
        for variant in range([1, 1, 3, 2, 5, 4][kind]):
            yield dict(seed=seed, kind=kind, k=shape[0], rank=shape[1], graph=graph, weighted=weighted, variant=variant)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(24,3))
    y=np.exp(.25*x@rng.normal(size=(3,c['k'])))+.5
    weights=rng.uniform(.1,2,24);weights[::7]=0
    return x,y,weights


def transformer(c):
    kind=c['kind'];v=c['variant'];values=[False,True]
    if kind==0:model=StandardScaler();name='with_std'
    elif kind==1:model=MinMaxScaler();name='clip'
    elif kind==2:model=RobustScaler();name=['with_centering','with_scaling','unit_variance'][v]
    elif kind==3:
        model=PowerTransformer();name=['method','standardize'][v]
        if v==0:values=['yeo-johnson','box-cox']
    elif kind==4:
        model=QuantileTransformer(n_quantiles=5,subsample=12 if v==3 else None,random_state=17)
        name=['n_quantiles','output_distribution','ignore_implicit_zeros','random_state','subsample'][v]
        values=[[5,9],['uniform','normal'],[False,True],[17,61],[12,None]][v]
    else:
        model=FunctionTransformer();name=['validate','accept_sparse','check_inverse','feature_names_out'][v]
        if v==3:values=[None,'one-to-one']
    return model,name,values


def source(c,x,y,w):
    trans,name,values=transformer(c)
    target=TransformedTargetRegressor(regressor=ElasticNet(alpha=.03,l1_ratio=.4,fit_intercept=False,tol=1e-11,max_iter=2000,warm_start=True),transformer=trans)
    model=target;prefix=''
    if c['graph']:
        model=Pipeline([('scale',StandardScaler()),('target',target)]);prefix='target__'
        if c['graph']==2:model=Pipeline([('inner',model)]);prefix='inner__target__'
    kwargs={prefix+'sample_weight':w} if c['weighted'] else {}
    yy=y[:,0] if c['rank']==1 else y;observed=[];failure=None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            model.fit(x,2*yy+1,**kwargs)
            cv=cross_validate(model,x,yy,cv=3,return_train_score=True,params=kwargs,error_score='raise')
            mse=cross_validate(model,x,yy,cv=3,scoring='neg_mean_squared_error',params=kwargs,error_score='raise')
            oof=cross_val_predict(model,x,yy,cv=3,params=kwargs)
            observed=[cv['test_score'],cv['train_score'],mse['test_score'],oof]
            grid={prefix+'regressor__alpha':[.01,.07],prefix+'transformer__'+name:values,prefix+'check_inverse':[False,True]}
            search=GridSearchCV(model,grid,cv=3,scoring='neg_mean_squared_error',error_score='raise').fit(x,yy,**kwargs)
            split=np.column_stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)])
            observed += [split,search.cv_results_['mean_test_score'],search.predict(x),
                         np.array([search.best_index_+1,search.best_score_,search.score(x,yy)]),model.predict(x)]
        except Exception as error:
            failure=dict(type=type(error).__name__,message=str(error))
    return dict(case=c,expected=[np.asarray(v).ravel(order='F').tolist() for v in observed],source_exception=failure)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--oracles',type=Path);ap.add_argument('--write-oracles',type=Path);ap.add_argument('--limit',type=int)
    a=ap.parse_args();root=Path(__file__).resolve().parents[1];cases=list(configurations())
    if a.limit:cases=cases[:a.limit]
    source_files=[Path(__file__),Path(sklearn.__file__).parent/'compose/_target.py',Path(sklearn.__file__).parent/'preprocessing/_data.py',
                  Path(sklearn.__file__).parent/'preprocessing/_function_transformer.py',Path(sklearn.__file__).parent/'model_selection/_search.py',
                  Path(sklearn.__file__).parent/'model_selection/_validation.py',Path(sklearn.__file__).parent/'pipeline.py',
                  Path(sklearn.__file__).parent/'linear_model/_coordinate_descent.py']
    versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
    source_hashes={str(p.resolve()):sha(p) for p in source_files}
    if a.oracles:
        oracle=json.loads(a.oracles.read_text());assert oracle['versions']==versions and oracle['inputs_sha256']==source_hashes
        expected=oracle['records'];assert [r['case'] for r in expected]==cases
    else:
        expected=[]
        for i,c in enumerate(cases):
            expected.append(source(c,*fixture(c)))
            if (i+1)%72==0:print('Source oracles',i+1,'/',len(cases),flush=True)
        if a.write_oracles:
            a.write_oracles.write_text(json.dumps(dict(versions=versions,inputs_sha256=source_hashes,records=expected),indent=2)+'\n')
    chunks=[]
    for c in cases:
        x,y,w=fixture(c)
        chunks.append('\n'.join([f"24 3 {c['k']} {c['kind']} {c['variant']} {c['graph']} {c['rank']} {c['weighted']}",
                      ' '.join(map(repr,x.ravel(order='F').tolist())),' '.join(map(repr,y.ravel(order='F').tolist())),' '.join(map(repr,w.tolist()))]))
    a.report.parent.mkdir(parents=True,exist_ok=True)
    input_path=a.report.with_suffix('.input.txt');input_path.write_text('\n'.join(chunks)+'\n')
    native=[];runs=[];cursor=0
    while cursor<len(cases):
        p=subprocess.run([str(a.executable.resolve())],input='\n'.join(chunks[cursor:])+'\n',capture_output=True,text=True)
        numeric=[]
        for line in p.stdout.splitlines():
            if not line.strip():continue
            try:numeric.append(np.array([float(v) for v in line.split()]))
            except ValueError:pass
        complete=len(numeric)//9
        assert complete<=len(cases)-cursor
        log=a.report.with_name(a.report.stem+f'_native_{len(runs)}.json')
        log.write_text(json.dumps(dict(first_case=cursor,completed_cases=complete,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr),indent=2)+'\n')
        runs.append(dict(path=str(log.resolve()),sha256=sha(log)))
        for j in range(complete):native.append(dict(values=numeric[9*j:9*j+9],returncode=0,stdout='',stderr=''))
        cursor+=complete
        if p.returncode:
            assert cursor<len(cases),'Native failure after all cases completed'
            native.append(dict(values=numeric[9*complete:],returncode=p.returncode,stdout=p.stdout[-1000:],stderr=p.stderr));cursor+=1
        else:
            assert cursor==len(cases) and len(numeric)==9*complete,'Unexpected successful native output count'
    records=[];failures=[];accepted=0;rejected=0
    names=['r2','train_r2','mse','oof','search_splits','search_means','refit','selection_score','prototype']
    for c,ref,actual in zip(cases,expected,native):
        checks=[]
        for name,got,want in zip(names,actual['values'],ref['expected']):
            want=np.asarray(want);passed=got.shape==want.shape and np.allclose(got,want,rtol=3e-7,atol=3e-8)
            checks.append(dict(name=name,passed=bool(passed),actual=got.tolist(),expected=want.tolist()))
        failure=ref['source_exception']
        if failure:
            rejected+=1
            matched=(failure['type']=='ValueError' and 'nan' in failure['message'].lower() and c['kind']==3 and actual['returncode']!=0
                     and ('score predictions must be finite' if not ref['expected'] else 'error metric targets must be finite') in actual['stdout'] and not any(v in actual['stderr'] for v in ['SIGFPE','SIGSEGV','Fortran runtime error']))
        else:
            accepted+=1;matched=actual['returncode']==0 and len(actual['values'])==9
        passed=matched and len(checks)==len(ref['expected']) and all(v['passed'] for v in checks)
        row=dict(case=c,passed=passed,source_exception=failure,native_returncode=actual['returncode'],checks=checks)
        records.append(row)
        if not passed:
            failures.append(row)
            if len(failures)<=15:print('FAIL',c,failure,[v['name'] for v in checks if not v['passed']],flush=True)
    inputs=source_files+[root/'app/reference_target_parameter_driver.f90',root/'src/sklearn_search_adapters.f90',root/'src/sklearn_matrix_models.f90',a.executable,input_path]
    if a.oracles:inputs.append(a.oracles)
    if a.write_oracles:inputs.append(a.write_oracles)
    result=dict(passed=not failures,versions=versions,configurations=len(cases),accepted=accepted,rejected=rejected,
                groups=sum(len(r['checks']) for r in records),failures=failures,records=records,native_runs=runs,inputs_sha256={str(p.resolve()):sha(p) for p in inputs})
    a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Target parameters:',len(cases),'cases;',accepted,'accepted;',rejected,'rejected;',len(failures),'failures',flush=True)
    raise SystemExit(not result['passed'])


if __name__=='__main__':main()
