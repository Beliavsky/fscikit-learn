"""Tuple-valued feature/target ranges and finite randomized searches vs sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from sklearn.preprocessing import MinMaxScaler,RobustScaler,StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,cross_validate,cross_val_predict


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def configurations():
    for seed,kind,shape,location,weighted,control,randomized in itertools.product([17,61],range(2),[(1,1),(1,2),(2,2)],range(5),range(2),range(2),range(2)):
        yield dict(seed=seed,kind=kind,k=shape[0],rank=shape[1],location=location,weighted=weighted,control=control,randomized=randomized)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(24,3))
    y=np.exp(.25*x@rng.normal(size=(3,c['k'])))+.5
    w=rng.uniform(.1,2,24);w[::7]=0
    return x,y,w


def source(c):
    x,y,w=fixture(c);yy=y[:,0] if c['rank']==1 else y
    if c['kind']==0:
        scale=MinMaxScaler(clip=bool(c['control']));suffix='feature_range'
        ranges=[(0.,1.),(-2.,3.),(1,4)];features=[(0.,1.),(-1,2)]
    else:
        scale=RobustScaler(unit_variance=bool(c['control']));suffix='quantile_range'
        ranges=[(25.,75.),(10.,90.),(20,80)];features=[(20.,80.),(5,95)]
    base=ElasticNet(alpha=.03,l1_ratio=.4,tol=1e-10,max_iter=2000,fit_intercept=False,warm_start=True)
    target=TransformedTargetRegressor(regressor=base,transformer=scale)
    location=c['location'];feature_name=None
    if location==0:
        model=Pipeline([('scale',scale),('regression',base)])
        range_name='scale__'+suffix;alpha_name='regression__alpha';weight_name='regression__sample_weight'
    elif location==1:
        model=target;range_name='transformer__'+suffix;alpha_name='regressor__alpha';weight_name='sample_weight'
    else:
        model=Pipeline([('scale',scale if location==4 else StandardScaler()),('target',target)])
        range_name='target__transformer__'+suffix;alpha_name='target__regressor__alpha';weight_name='target__sample_weight'
        if location==4:feature_name='scale__'+suffix
        if location==3:
            model=Pipeline([('inner',model)]);range_name='inner__'+range_name;alpha_name='inner__'+alpha_name;weight_name='inner__'+weight_name
    kwargs={weight_name:w} if c['weighted'] else {}
    grid={range_name:ranges,alpha_name:[.01,.07]}
    if feature_name:grid[feature_name]=features
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');model.fit(x,2*yy+1,**kwargs)
        cv=cross_validate(model,x,yy,cv=3,return_train_score=True,params=kwargs,error_score='raise')
        mse=cross_validate(model,x,yy,cv=3,scoring='neg_mean_squared_error',params=kwargs,error_score='raise')
        oof=cross_val_predict(model,x,yy,cv=3,params=kwargs)
        if c['randomized']:search=RandomizedSearchCV(model,grid,n_iter=4,random_state=c['seed'],cv=3,scoring='neg_mean_squared_error',error_score='raise')
        else:search=GridSearchCV(model,grid,cv=3,scoring='neg_mean_squared_error',error_score='raise')
        search.fit(x,yy,**kwargs)
    splits=np.column_stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)])
    metadata=np.zeros((5,len(search.cv_results_['params'])))
    for j,item in enumerate(search.cv_results_['params']):
        metadata[:2,j]=item[range_name];metadata[2,j]=item[alpha_name]
        if feature_name:metadata[3:,j]=item[feature_name]
    arrays=[cv['test_score'],cv['train_score'],mse['test_score'],oof,splits,search.cv_results_['mean_test_score'],metadata,search.predict(x),
            np.array([search.best_index_+1,search.best_score_,search.score(x,yy)]),model.predict(x)]
    return [np.asarray(v).ravel(order='F').tolist() for v in arrays]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--oracles',type=Path);ap.add_argument('--write-oracles',type=Path);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];cases=list(configurations());versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
    official=Path(sklearn.__file__).parent
    source_files=[Path(__file__),*[official/p for p in ['preprocessing/_data.py','linear_model/_coordinate_descent.py','compose/_target.py',
                 'pipeline.py','model_selection/_search.py','model_selection/_validation.py']]]
    source_hashes={str(p.resolve()):sha(p) for p in source_files}
    if a.oracles:
        oracle=json.loads(a.oracles.read_text());assert oracle['inputs_sha256']==source_hashes and oracle['versions']==versions
        assert [r['case'] for r in oracle['records']]==cases;expected=[r['expected'] for r in oracle['records']]
    else:
        expected=[]
        for i,c in enumerate(cases):
            expected.append(source(c))
            if (i+1)%80==0:print('Range Source oracles',i+1,'/',len(cases),flush=True)
        if a.write_oracles:a.write_oracles.write_text(json.dumps(dict(versions=versions,inputs_sha256=source_hashes,records=[dict(case=c,expected=e) for c,e in zip(cases,expected)]),indent=2)+'\n')
    chunks=[]
    for c in cases:
        x,y,w=fixture(c)
        chunks.append('\n'.join([f"24 3 {c['k']} {c['kind']} {c['location']} {c['rank']} {c['weighted']} {c['control']} {c['randomized']} {c['seed']}",
                      ' '.join(map(repr,x.ravel(order='F').tolist())),' '.join(map(repr,y.ravel(order='F').tolist())),' '.join(map(repr,w.tolist()))]))
    a.report.parent.mkdir(parents=True,exist_ok=True);input_path=a.report.with_suffix('.input.txt');input_path.write_text('\n'.join(chunks)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=input_path.read_text(),capture_output=True,text=True)
    stdout_path=a.report.with_suffix('.stdout.txt');stdout_path.write_text(p.stdout)
    lines=p.stdout.splitlines();records=[];failures=[]
    names=['r2','train_r2','mse','oof','search_splits','search_means','candidate_vectors','refit','selection_score','prototype']
    for i,(c,ref) in enumerate(zip(cases,expected)):
        checks=[]
        if len(lines)>=10*(i+1):
            for name,line,want in zip(names,lines[10*i:10*(i+1)],ref):
                got=np.fromstring(line,sep=' ');want=np.asarray(want)
                passed=got.shape==want.shape and np.allclose(got,want,rtol=3e-8,atol=3e-9)
                checks.append(dict(name=name,passed=bool(passed),actual=got.tolist(),expected=want.tolist()))
        passed=len(checks)==10 and all(r['passed'] for r in checks)
        row=dict(case=c,passed=passed,checks=checks);records.append(row)
        if not passed:
            failures.append(row)
            if len(failures)<=10:print('FAIL',c,[r['name'] for r in checks if not r['passed']],flush=True)
    files=source_files+[root/'src/sklearn_parameter_space.f90',root/'src/sklearn_search_adapters.f90',root/'app/reference_range_parameter_driver.f90',a.executable,input_path,stdout_path]
    if a.oracles:files.append(a.oracles)
    if a.write_oracles:files.append(a.write_oracles)
    report=dict(passed=p.returncode==0 and not failures and len(lines)==10*len(cases),returncode=p.returncode,stderr=p.stderr,versions=versions,
                configurations=len(cases),groups=sum(len(r['checks']) for r in records),records=records,failures=failures,inputs_sha256={str(p.resolve()):sha(p) for p in files})
    a.report.write_text(json.dumps(report,indent=2)+'\n');print('Range parameters',len(cases),'cases;',len(failures),'failures; returncode',p.returncode,flush=True)
    if p.returncode:print(p.stderr[-1800:],flush=True)
    raise SystemExit(not report['passed'])


if __name__=='__main__':main()
