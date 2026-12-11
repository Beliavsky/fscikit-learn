"""Raw installed sklearn reference for matrix-target sequential selection."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import Ridge,LinearRegression,RidgeClassifier,MultiTaskElasticNet
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor,KNeighborsClassifier
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score,mean_squared_error
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for seed,n,p in [(7,36,5),(42,42,6)]:
        rng=np.random.default_rng(seed);x=rng.normal(size=(n,p));y=np.column_stack([2*x[:,1]-x[:,3],-x[:,1]+3*x[:,3],x[:,1]+x[:,3]])
        y+=rng.normal(size=y.shape)*.15
        for kind in range(8):
            target=(y>0).astype(int) if kind in [3,4,6] else y
            for k in [1,2,3]:
                for storage in range(3):
                    for backward in range(2):
                        yield dict(case=f'{seed}_{kind}_{k}_{storage}_{backward}_0',x=x,y=target[:,:k],kind=kind,storage=storage,backward=backward,mode=0,callback=0,plan=0,scoring='auto')
            for mode in [1,2,3,4]:
                for backward in range(2):
                    yield dict(case=f'{seed}_{kind}_extra_{mode}_{backward}',x=x,y=target[:,:2],kind=kind,storage=0,backward=backward,mode=mode,callback=0,plan=0,scoring='auto')
            for storage in range(3):
                for callback in [0,1]:
                    scoring='f1_micro' if kind in [3,4,6] else 'neg_mean_absolute_error'
                    yield dict(case=f'{seed}_{kind}_callback_{storage}_{callback}',x=x,y=target[:,:2],kind=kind,storage=storage,backward=0,mode=0,callback=callback,plan=1,scoring=scoring)
        # Response scorers exercise list and array metadata on multilabel targets.
        for kind,scoring in [(3,'roc_auc'),(3,'average_precision'),(3,'neg_log_loss'),(4,'roc_auc'),(4,'average_precision'),(6,'roc_auc')]:
            yield dict(case=f'{seed}_{kind}_response_{scoring}',x=x,y=(y[:,:2]>0).astype(int),kind=kind,storage=0,backward=0,mode=0,callback=0,plan=0,scoring=scoring)

def source(case):
    c=case;n,p=c['x'].shape;calls=0
    base={0:lambda:Ridge(alpha=.7,solver='lsqr',tol=1.e-12),1:LinearRegression,
          2:lambda:DecisionTreeRegressor(max_depth=3,random_state=7),3:lambda:DecisionTreeClassifier(max_depth=3,random_state=7),
          4:lambda:RidgeClassifier(alpha=.7,solver='lsqr',tol=1.e-12),5:lambda:KNeighborsRegressor(3,algorithm='brute'),
          6:lambda:KNeighborsClassifier(3,algorithm='brute'),7:lambda:MultiTaskElasticNet(alpha=.03,l1_ratio=.4,tol=1.e-10,max_iter=2000)}[c['kind']]()
    def callback(model,x,y):
        nonlocal calls
        calls+=1
        prediction=model.predict(x)
        return accuracy_score(y,prediction) if c['kind'] in [3,4,6] else -mean_squared_error(y,prediction)
    target=2 if c['mode']==0 else 'auto' if c['mode'] in [1,3] else .6 if c['mode']==2 else 1.
    cv=3
    if c['plan']:
        folds=list(KFold(3).split(c['x']));cv=[folds[i] for i in [2,0,2,1]]
    model=SequentialFeatureSelector(base,n_features_to_select=target,direction='backward' if c['backward'] else 'forward',cv=cv,
          tol=.01 if c['mode']==3 else None,scoring=callback if c['callback'] else None if c['scoring']=='auto' else c['scoring'])
    x=csr_matrix(c['x']) if c['storage']==1 else csc_matrix(c['x']) if c['storage']==2 else c['x']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            transformed=model.fit_transform(x,c['y']);transformed=transformed.toarray() if hasattr(transformed,'toarray') else transformed
            inverse=model.inverse_transform(transformed)
            result=dict(accepted=True,count=int(model.n_features_to_select_),calls=calls,mask=model.get_support().astype(int).tolist(),transformed=transformed.tolist(),inverse=inverse.tolist())
        except Exception as e:
            result=dict(accepted=False,error_type=type(e).__name__,message=str(e))
    result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    return result

def write_input(c,path):
    n,p=c['x'].shape;k=c['y'].shape[1]
    with path.open('w') as f:
        f.write(' '.join(map(str,[n,p,k,c['kind'],c['storage'],c['backward'],c['mode'],c['callback'],c['plan']]))+'\n'+c['scoring']+'\n')
        np.savetxt(f,c['y'],fmt='%.17g');np.savetxt(f,c['x'],fmt='%.17g')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--reference-cache',type=Path);args=parser.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['feature_selection/_sequential.py','model_selection/_validation.py','metrics/_scorer.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_sequential_matrix_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},executable_sha256=sha(args.executable),cases=[],failures=[],matching_rejections=[])
    cached={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text())
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        assert old['status']=='passed';cached={c['case']:c for c in old['cases']}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for i,c in enumerate(fixtures(),1):
        path=out/(c['case']+'.txt');write_input(c,path);h=sha(path)
        if cached:
            previous=cached[c['case']];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(c['case']+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n')
        output=out/(c['case']+'_actual.txt');proc=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
        (out/(c['case']+'_native.log')).write_text(proc.stdout+proc.stderr)
        item=dict(case=c['case'],input_sha256=h,source=expected,native_returncode=proc.returncode)
        if not expected['accepted']:
            if proc.returncode and 'fscikit-learn:' in proc.stderr+proc.stdout:report['matching_rejections'].append(c['case'])
            else:report['failures'].append(dict(case=c['case'],field='rejection',native=proc.stdout+proc.stderr))
        elif proc.returncode:
            report['failures'].append(dict(case=c['case'],field='native_execution',message=proc.stdout+proc.stderr))
        else:
            lines=output.read_text().splitlines();count,calls=map(int,lines[0].split());mask=list(map(int,lines[1].split()));n=len(c['x'])
            actual=dict(count=count,calls=calls,mask=mask,transformed=np.array([list(map(float,line.split())) for line in lines[2:2+n]]),inverse=np.array([list(map(float,line.split())) for line in lines[2+n:]]))
            item['actual_sha256']=sha(output)
            for field,value in actual.items():
                wanted=np.asarray(expected[field]);value=np.asarray(value)
                if value.shape!=wanted.shape or not np.allclose(value,wanted,rtol=0,atol=1.e-14,equal_nan=True):report['failures'].append(dict(case=c['case'],field=field))
        report['cases'].append(item)
        if i%50==0:save();print(f'{i} cases; {len(report["failures"])} differences',flush=True)
    report['status']='failed' if report['failures'] else 'passed';save()
    print(f'{len(report["cases"])} cases; {len(report["matching_rejections"])} matching rejections; {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
