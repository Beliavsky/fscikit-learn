"""Joint target fitting, inverse predictions and cold refits vs sklearn 1.6.1."""
from pathlib import Path
import argparse,copy,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.linear_model import MultiTaskElasticNet,MultiTaskLasso,MultiTaskElasticNetCV,MultiTaskLassoCV
from sklearn.tree import DecisionTreeRegressor,ExtraTreeRegressor
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.dummy import DummyRegressor


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def configurations():
    for seed,kind,k,weighted,transform,query in itertools.product([17,61],range(12),[1,2,3],range(2),range(2),range(2)):
        if kind in [4,5,6,7] and query:continue  # Native tree/forest feature queries remain dense.
        yield dict(seed=seed,kind=kind,k=k,weighted=weighted,transform=transform,query=query)


def fixture(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(18,3));x[abs(x)<.3]=0
    y=x@rng.normal(size=(3,c['k']))+rng.normal(scale=.05,size=(18,c['k']))+np.arange(c['k'])+1
    q=rng.normal(size=(7,3));q[:2]=x[:2];w=rng.uniform(.1,2,18);w[::7]=0
    return x,y,q,w


def source(c):
    x,y,q,w=fixture(c);kind=c['kind'];seed=c['seed'];k=c['k']
    base=[MultiTaskElasticNet(alpha=.03,tol=1e-9,max_iter=2000,warm_start=True),
          MultiTaskLasso(alpha=.03,tol=1e-9,max_iter=2000,warm_start=True),
          MultiTaskElasticNetCV(alphas=[.1,.01],l1_ratio=[.25,.75],cv=3,tol=1e-9,max_iter=2000),
          MultiTaskLassoCV(alphas=[.1,.01],cv=3,tol=1e-9,max_iter=2000),
          DecisionTreeRegressor(max_depth=3,random_state=seed),ExtraTreeRegressor(max_depth=3,random_state=seed),
          RandomForestRegressor(n_estimators=5,max_depth=3,random_state=seed,warm_start=True),
          ExtraTreesRegressor(n_estimators=5,max_depth=3,random_state=seed,warm_start=True),
          GaussianProcessRegressor(alpha=.1,kernel=RBF(.7),optimizer=None,normalize_y=True),
          KernelRidge(alpha=np.arange(1,k+1)*.1,kernel='linear'),KNeighborsRegressor(n_neighbors=3,weights='distance',algorithm='brute'),DummyRegressor()][kind]
    values=[];failure=None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            base.fit(x,2*y+1)
            model=TransformedTargetRegressor(regressor=base,transformer=StandardScaler() if not c['transform'] else MinMaxScaler(feature_range=(-2,3)))
            kwargs=dict(sample_weight=w) if c['weighted'] else {}
            model.fit(x,y,**kwargs);query=csr_matrix(q) if c['query'] else q
            pred=model.predict(query);transformed=np.asarray(model.regressor_.predict(query)).reshape(7,k)
            values=[pred,transformed,np.array([model.score(x,y),model.score(x,y,sample_weight=w)])]
            copied=copy.deepcopy(model);model.fit(x,3*y-2,**kwargs)
            values += [model.predict(query),copied.predict(query),np.array([k,k,x.shape[1]])]
        except Exception as error:failure=dict(type=type(error).__name__,message=str(error))
    return dict(case=c,expected=[np.asarray(v).ravel(order='F').tolist() for v in values],exception=failure)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--oracles',type=Path);ap.add_argument('--write-oracles',type=Path);a=ap.parse_args();root=Path(__file__).resolve().parents[1]
    cases=list(configurations());versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__);official=Path(sklearn.__file__).parent
    source_files=[Path(__file__),*[official/p for p in ['compose/_target.py','linear_model/_coordinate_descent.py','ensemble/_forest.py',
                  'tree/_classes.py','gaussian_process/_gpr.py','kernel_ridge.py','neighbors/_regression.py','dummy.py']]]
    hashes={str(p.resolve()):sha(p) for p in source_files}
    if a.oracles:
        oracle=json.loads(a.oracles.read_text());assert oracle['versions']==versions and oracle['inputs_sha256']==hashes
        refs=oracle['records'];assert [r['case'] for r in refs]==cases
    else:
        refs=[]
        for i,c in enumerate(cases):
            refs.append(source(c))
            if (i+1)%80==0:print('Joint target Source oracles',i+1,'/',len(cases),flush=True)
        if a.write_oracles:a.write_oracles.write_text(json.dumps(dict(versions=versions,inputs_sha256=hashes,records=refs),indent=2)+'\n')
    names=['prediction','transformed','scores','refit','owned_copy','dimensions'];records=[];failures=[];native_runs=[]
    for i,(c,ref) in enumerate(zip(cases,refs)):
        x,y,q,w=fixture(c);data='\n'.join([f"18 3 {c['k']} 7 {c['kind']} {c['weighted']} {c['transform']} {c['query']} {c['seed']}",
             ' '.join(map(repr,x.ravel(order='F').tolist())),' '.join(map(repr,y.ravel(order='F').tolist())),
             ' '.join(map(repr,q.ravel(order='F').tolist())),' '.join(map(repr,w.tolist()))])+'\n'
        p=subprocess.run([str(a.executable.resolve())],input=data,capture_output=True,text=True);failure=ref['exception'];checks=[]
        if failure:
            expected=None
            if c['kind']<4:
                expected='squeezes a singleton target' if c['k']==1 else 'multi-task fit does not accept sample_weight' if c['weighted'] else None
            elif c['kind']==8:
                expected='GPR fit does not accept sample_weight' if c['weighted'] else 'regressor has no native CSR matrix predict bridge' if c['query'] else None
            elif c['kind']==10 and c['weighted']:
                expected='voting base has no native weighted fit' if c['k']==1 else 'KNeighborsRegressor fit does not accept sample_weight'
            matched=(expected is not None and failure['type'] in ['TypeError','ValueError'] and p.returncode!=0 and expected in p.stdout
                     and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error']))
        else:
            lines=p.stdout.splitlines();matched=p.returncode==0 and len(lines)==6
            if matched:
                for name,line,want in zip(names,lines,ref['expected']):
                    got=np.fromstring(line,sep=' ');want=np.asarray(want);passed=got.shape==want.shape and np.allclose(got,want,rtol=3e-7,atol=3e-8)
                    checks.append(dict(name=name,passed=bool(passed),actual=got.tolist(),expected=want.tolist()))
        passed=matched and (bool(failure) or (len(checks)==6 and all(v['passed'] for v in checks)))
        row=dict(case=c,passed=passed,exception=failure,returncode=p.returncode,checks=checks,stdout=p.stdout if failure or not passed else '',stderr=p.stderr)
        records.append(row)
        if not passed:
            failures.append(row)
            if len(failures)<=12:print('FAIL',c,failure,[v['name'] for v in checks if not v['passed']],p.stdout[-150:],flush=True)
    files=source_files+[root/'src/sklearn_compose.f90',root/'src/sklearn_matrix_regression.f90',root/'app/reference_target_joint_driver.f90',a.executable]
    if a.oracles:files.append(a.oracles)
    if a.write_oracles:files.append(a.write_oracles)
    result=dict(passed=not failures,versions=versions,configurations=len(cases),accepted=sum(r['exception'] is None for r in refs),
                rejected=sum(r['exception'] is not None for r in refs),groups=sum(len(r['checks']) for r in records),records=records,failures=failures,
                inputs_sha256={str(p.resolve()):sha(p) for p in files})
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Joint target comparison',len(cases),'cases;',result['accepted'],'accepted;',result['rejected'],'rejected;',len(failures),'failures',flush=True)
    raise SystemExit(not result['passed'])


if __name__=='__main__':main()
