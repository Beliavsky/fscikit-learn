"""Raw sklearn 1.6.1 explicit-fold calibration reference corpus."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','LOKY_MAX_CPU_COUNT']:os.environ.setdefault(key,'1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC,NuSVC
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,MinMaxScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,AdaBoostClassifier
from sklearn.linear_model import RidgeClassifier,RidgeClassifierCV,SGDClassifier,Perceptron,PassiveAggressiveClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parents[1]

def arrays(c):
    rng=np.random.RandomState(c['seed']);n=36 if c['seed']==7 else 42
    y=np.resize(np.array([11,-7,4,19])[:c['k']],n);x=np.abs(rng.normal(size=(n,4)))
    x[:,0]+=.7*np.searchsorted(np.sort(np.unique(y)),y);x[::3,3]=0
    q=np.abs(rng.normal(size=(7,4)));truth=np.resize(np.sort(np.unique(y)),7)
    w=1+np.arange(n)%5*.13;w[0]=0;qw=np.arange(1,8,dtype=float)
    if c['pairwise']:
        if c['family']==6:
            query=np.sqrt(np.sum((q[:,None,:]-x[None,:,:])**2,axis=2));x=np.sqrt(np.sum((x[:,None,:]-x[None,:,:])**2,axis=2))
        else:query=q@x.T;x=x@x.T
        q=query
    return x,y,q,w,truth,qw

def plan(c,y):
    ids=np.arange(len(y));folds=list(StratifiedKFold(3).split(np.empty((len(y),1)),y));kind=c['plan']
    if kind==0:return folds
    if kind==1:return [(a[::-1],b[::-1]) for a,b in folds[::-1]]
    if kind==2:return [folds[i] for i in [2,0,2,1]]
    if kind==3:return [(a,b[::2]) for a,b in folds]
    if kind==4:return [(np.r_[a,a[:3]],b) for a,b in folds]
    first=np.min(y)
    if kind==5:return [(ids[y!=first],ids),(ids,ids)]
    if kind==6:return [(ids[y!=first],ids[y==first]),(ids[y==first],ids[y!=first])]
    if kind==7:return [(ids,ids)]
    return [(ids[::-1],ids[::-1])]

def fixtures():
    for k in [2,3]:
        for family in [2,3,6,7,9,14,17]:
            for shape in [0,1,2,3]:
                for method in [0,1]:
                    for ensemble in [0,1]:
                        for weighted in [0,1]:
                            for storage in [0,1]:
                                for kind in [0,1,5,6]:
                                    yield dict(case=f'{k}_{family}_{shape}_{method}_{ensemble}_{weighted}_{storage}_{kind}',seed=7,k=k,family=family,method=method,ensemble=ensemble,weighted=weighted,storage=storage,plan=kind,pairwise=0,trained=1,prefit=0,shape=shape)
                                yield dict(case=f'prefit_{k}_{family}_{shape}_{method}_{ensemble}_{weighted}_{storage}',seed=7,k=k,family=family,method=method,ensemble=ensemble,weighted=weighted,storage=storage,plan=0,pairwise=0,trained=1,prefit=1,shape=shape)
    for k in [2,3]:
        for family in [2,20]:
            for method in [0,1]:
                for ensemble in [0,1]:
                    for weighted in [0,1]:
                        for storage in [0,1]:
                            for prefit in [0,1]:
                                for kind in ([0] if prefit else [0,1]):
                                    yield dict(case=f'pca_{k}_{family}_{method}_{ensemble}_{weighted}_{storage}_{prefit}_{kind}',seed=7,k=k,family=family,method=method,ensemble=ensemble,weighted=weighted,storage=storage,plan=kind,pairwise=0,trained=1,prefit=prefit,shape=4)
    for family in [0,1,6]:
        for shape in [2,5,6]:
            for method in [0,1]:
                for ensemble in [0,1]:
                    for storage in [0,1]:
                        for prefit in [0,1]:
                            for kind in ([0] if prefit else [0,4,5,6]):
                                yield dict(case=f'pair_{family}_{shape}_{method}_{ensemble}_{storage}_{prefit}_{kind}',seed=7,k=3,family=family,method=method,ensemble=ensemble,weighted=1,storage=storage,plan=kind,pairwise=1,trained=1,prefit=prefit,shape=shape)

    for family in [2,7,20]:
        for method in [0,1]:
            for ensemble in [0,1]:
                for storage in [0,1]:
                    for prefit in [0,1]:
                        for kind in ([0] if prefit else [0,5]):
                            yield dict(case=f'frozen_{family}_{method}_{ensemble}_{storage}_{prefit}_{kind}',seed=7,k=3,family=family,method=method,ensemble=ensemble,weighted=1,storage=storage,plan=kind,pairwise=0,trained=2,prefit=prefit,shape=4 if family==20 else 0)

def leaf(c):
    f=c['family']
    if f==0:return SVC(C=1.3,gamma=.4,tol=1.e-6,random_state=17,max_iter=10000,kernel='precomputed' if c['pairwise'] else 'rbf')
    if f==1:return NuSVC(nu=.1,gamma=.4,tol=1.e-6,random_state=17,max_iter=10000,kernel='precomputed' if c['pairwise'] else 'rbf')
    if f==2:return LogisticRegression(C=.7,solver='newton-cg',max_iter=1000,tol=1.e-10,warm_start=True)
    if f==3:return MultinomialNB()
    if f==6:return KNeighborsClassifier(3,weights='distance',algorithm='brute',metric='precomputed' if c['pairwise'] else 'minkowski')
    if f==20:return GaussianNB()
    if f==7:return DecisionTreeClassifier(max_depth=3,random_state=17)
    if f==8:return ExtraTreeClassifier(max_depth=3,random_state=17)
    if f==9:return RandomForestClassifier(n_estimators=7,max_depth=3,random_state=17,warm_start=True)
    if f==10:return ExtraTreesClassifier(n_estimators=7,max_depth=3,random_state=17,warm_start=True)
    if f==11:return RidgeClassifier(alpha=.7,solver='lsqr',tol=1.e-10)
    if f==12:return RidgeClassifierCV()
    if f==13:return LinearSVC(C=.7,tol=1.e-10,max_iter=10000)
    if f==14:return SGDClassifier(loss='log_loss',random_state=17,max_iter=20,tol=None,warm_start=True)
    if f==15:return Perceptron(random_state=17,max_iter=20,tol=None,warm_start=True)
    if f==16:return PassiveAggressiveClassifier(random_state=17,max_iter=20,tol=None,warm_start=True)
    if f==17:return MLPClassifier(hidden_layer_sizes=(3,),solver='adam',max_iter=15,random_state=17,warm_start=True,tol=0.)
    if f==18:return DummyClassifier(strategy='prior')
    return AdaBoostClassifier(n_estimators=7,random_state=17)


def estimator(c):
    base=leaf(c);shape=c['shape'];scale=StandardScaler(with_mean=not c['storage'])
    if shape==5:return Pipeline([('clf',base)])
    if shape==6:return Pipeline([('inner',Pipeline([('clf',base)]))])
    if shape==0:return Pipeline([('transform',scale),('clf',base)])
    if shape==1:return Pipeline([('transform',MinMaxScaler()),('clf',base)])
    if shape==2:return Pipeline([('transform','passthrough'),('clf',base)])
    if shape==3:return Pipeline([('transform',scale),('clf',Pipeline([('polynomial',PolynomialFeatures()),('clf',base)]))])
    return Pipeline([('transform',PCA(n_components=2,svd_solver='covariance_eigh')),('clf',base)])

def source(c):
    x,y,q,w,truth,qw=arrays(c);base=estimator(c)
    train=csr_matrix(x) if c['storage'] else x;query=csr_matrix(q) if c['storage'] else q
    folds=plan(c,y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if c['trained']:
                base.fit(train,y)
            if c['trained']==2:base=FrozenEstimator(base)
            model=CalibratedClassifierCV(base,method='isotonic' if c['method'] else 'sigmoid',cv='prefit' if c['prefit'] else folds,ensemble=bool(c['ensemble']))
            model.fit(train,y,**({'sample_weight':w} if c['weighted'] else {}))
            p=model.predict_proba(query);pred=model.predict(query);score=model.score(query,truth,sample_weight=qw)
            indices=[];aa=[];bb=[];encoder=LabelEncoder().fit(model.classes_)
            for pair in model.calibrated_classifiers_:
                count=len(pair.calibrators);values=encoder.transform(pair.estimator.classes_)[:count]+1
                if len(model.classes_)==2:values=values+1
                indices.append(values.tolist())
                if not c['method']:
                    aa.append([float(cal.a_) for cal in pair.calibrators]);bb.append([float(cal.b_) for cal in pair.calibrators])
            result=dict(accepted=True,prototype_unchanged=True,classes=model.classes_.tolist(),prediction=pred.tolist(),proba=p.tolist(),score=float(score),pairs=len(model.calibrated_classifiers_),maps=len(model.calibrated_classifiers_[0].calibrators),indices=indices,a=aa,b=bb)
        except Exception as e:result=dict(accepted=False,error_type=type(e).__name__,message=str(e))
    result['warnings']=[dict(category=a.category.__name__,message=str(a.message)) for a in caught]
    return result

def write_input(c,path):
    x,y,q,w,truth,qw=arrays(c);folds=plan(c,y)
    with path.open('w') as f:
        keys=['family','method','ensemble','prefit','weighted','trained','storage','pairwise','shape']
        f.write('1\n'+f'{len(x)} {x.shape[1]} {len(q)} '+' '.join(str(c[k]) for k in keys)+f' {len(folds)}\n')
        for a in [x,y,w,q,truth,qw]:f.write(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n')
        for a,b in folds:
            f.write(f'{len(a)} {len(b)}\n'+' '.join(map(str,a+1))+'\n'+' '.join(map(str,b+1))+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path);parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--reference-cache',type=Path);parser.add_argument('--source-only',action='store_true');args=parser.parse_args();assert args.source_only or args.executable;out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['calibration.py','utils/_response.py','model_selection/_validation.py','pipeline.py','utils/_tags.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_calibration_pipeline_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},executable_sha256=sha(args.executable) if args.executable else None,cases=[],failures=[],matching_rejections=[])
    cached={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text())
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        assert old['status'] in ['passed','source_generated'];cached={c['case']:c for c in old['cases']}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    prepared=[]
    for i,c in enumerate(fixtures(),1):
        path=out/(c['case']+'.txt');write_input(c,path);h=sha(path)
        if cached:
            previous=cached[c['case']];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(c['case']+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n')
        prepared.append((c,path,h,expected))
        if i%100==0:print(f'{i} Source cases prepared',flush=True)
    if args.source_only:
        report['cases']=[dict(case=c['case'],input_sha256=h,source=expected) for c,path,h,expected in prepared]
        report['status']='source_generated';save();return
    accepted=[row for row in prepared if row[3]['accepted']]
    batch=out/'accepted_batch.txt';batch_output=out/'accepted_batch_actual.txt'
    with batch.open('w') as f:
        f.write(str(len(accepted))+'\n')
        for c,path,h,expected in accepted:f.write(path.read_text().split('\n',1)[1])
    batch_proc=subprocess.run([str(args.executable),str(batch),str(batch_output)],capture_output=True,text=True)
    (out/'accepted_batch_native.log').write_text(batch_proc.stdout+batch_proc.stderr)
    batched={}
    if batch_proc.returncode==0:
        lines=iter(batch_output.read_text().splitlines())
        for c,path,h,expected in accepted:
            header=next(lines);pairs=int(header.split()[3]);count=4+pairs*(1+2*(c['method']==0))
            batched[c['case']]='\n'.join([header,*[next(lines) for _ in range(count)]])+'\n'
        assert list(lines)==[]
    for i,(c,path,h,expected) in enumerate(prepared,1):
        output=out/(c['case']+'_actual.txt')
        if c['case'] in batched:
            output.write_text(batched[c['case']]);proc=batch_proc
        else:
            proc=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
        (out/(c['case']+'_native.log')).write_text(proc.stdout+proc.stderr)
        item=dict(case=c['case'],input_sha256=h,source=expected,native_returncode=proc.returncode)
        if not expected['accepted']:
            if proc.returncode and 'fscikit-learn:' in proc.stderr+proc.stdout:report['matching_rejections'].append(c['case'])
            else:report['failures'].append(dict(case=c['case'],field='rejection',native=proc.stdout+proc.stderr))
        elif proc.returncode:
            report['failures'].append(dict(case=c['case'],field='native_execution',message=proc.stdout+proc.stderr))
        else:
            lines=iter(output.read_text().splitlines());ident,unchanged,k,pairs,maps=map(int,next(lines).split())
            actual=dict(prototype_unchanged=bool(unchanged),classes=list(map(int,next(lines).split())),prediction=list(map(int,next(lines).split())),proba=np.fromstring(next(lines),sep=' ').reshape((7,k),order='F').tolist(),score=float(next(lines)),pairs=pairs,maps=maps,indices=[],a=[],b=[])
            for f in range(pairs):
                fields=list(map(int,next(lines).split()));assert fields[0]==len(fields)-1;actual['indices'].append(fields[1:])
                if c['method']==0:
                    actual['a'].append(list(map(float,next(lines).split())));actual['b'].append(list(map(float,next(lines).split())))
            assert list(lines)==[]
            item['actual_sha256']=sha(output)
            for field,value in actual.items():
                if field in ['proba','a','b']:
                    good=len(value)==len(expected[field]) and all(np.allclose(x,y,rtol=3.e-6,atol=3.e-6,equal_nan=True) for x,y in zip(value,expected[field]))
                else:good=value==expected[field]
                if not good:report['failures'].append(dict(case=c['case'],field=field))
        report['cases'].append(item)
        if i%50==0:save();print(f'{i} cases; {len(report["failures"])} differences',flush=True)
    report['status']='source_generated' if args.source_only else 'failed' if report['failures'] else 'passed';save()
    print(f'{len(report["cases"])} cases; {len(report["matching_rejections"])} matching rejections; {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
