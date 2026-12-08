"""No-target likelihood and estimator-callback search against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import issparse
from scipy.stats import rankdata
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV
from sklearn.decomposition import PCA,TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from compare_decomposition_parameters import prototype


def fixtures():
    for kind,family,layout,with_y,seed in itertools.product(range(3),range(4),range(4),range(2),(0,7)):
        yield dict(kind=kind,family=family,layout=layout,custom=0,with_y=with_y,seed=seed)
    for kind,family,layout,with_y in itertools.product(range(14),range(4),range(5),range(2)):
        yield dict(kind=kind,family=family,layout=layout,custom=1,with_y=with_y,seed=0)
    for kind,family,with_y in itertools.product(range(3),range(4),range(2)):
        yield dict(kind=kind,family=family,layout=5,custom=0,with_y=with_y,seed=0)


def arrays(c):
    rng=np.random.RandomState(619+c['seed']);x=rng.uniform(.1,2,size=(48,4));q=rng.uniform(.1,2,size=(3,4))
    for a in (x,q):a[:,2]+=1.7*a[:,0];a[:,3]+=.8*a[:,1]
    return x,q


def estimator(kind,p):
    if kind==0:return PCA(n_components=2,svd_solver='full',random_state=0)
    if kind==13:return TruncatedSVD(n_components=2,algorithm='randomized',random_state=0)
    old={1:2,2:6,3:0,4:1,5:3,6:4,7:5,8:7,9:8,10:9,11:10,12:11}[kind]
    model=prototype(old,p)
    if kind in (1,2):model.set_params(max_iter=4)
    return model


def energy(estimator,x,y=None):
    a=estimator.transform(x)
    return -float(a.multiply(a).sum()if issparse(a)else np.sum(a*a))/len(x)


def request(c):
    return ' '.join(map(str,[c[k]for k in ('family','kind','layout','custom','with_y','seed')]+[48,4]))+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in arrays(c))


def source(c):
    x,q=arrays(c);kind,layout=c['kind'],c['layout'];width=2 if c['custom']and layout==4 else 4
    model=estimator(kind,width);prefix=''
    if layout in (1,2):
        model=Pipeline([('scale',StandardScaler(with_mean=False)),('reduce',model)]);prefix='reduce__'
        if layout==2:model=Pipeline([('nested',model)]);prefix='nested__'+prefix
    elif layout==3:
        if c['custom']:
            model=FeatureUnion([('reduce',model),('raw','passthrough')],transformer_weights={'reduce':1.3,'raw':-.25});prefix='reduce__'
        else:
            columns=ColumnTransformer([('scale',StandardScaler(with_mean=False),[3,1])],remainder='passthrough')
            model=Pipeline([('features',columns),('reduce',model)]);prefix='reduce__'
    elif layout==4:
        model=ColumnTransformer([('reduce',model,[3,1])],remainder='passthrough');prefix='reduce__'
    if layout==5:
        with warnings.catch_warnings():warnings.simplefilter('ignore');model.fit(x)
        model=Pipeline([('frozen',FrozenEstimator(model))]);grid={}
    else:
        key='transform_alpha'if kind==12 else'n_components';grid={prefix+key:[.1,.7]if kind==12 else[1,2]}
        if c['custom']:
            if kind==12:grid[prefix+'split_sign']=[False,True]
        elif kind==0:grid[prefix+'whiten']=[False,True]
        elif kind==1:grid[prefix+'noise_variance_init']=[np.full(width,.5),np.full(width,1.5)]
        elif kind==2:grid[prefix+'learning_method']=['batch','online']
    options=dict(cv=3,scoring=energy if c['custom']else None,return_train_score=True,error_score='raise')
    family=c['family']
    if family==0:search=GridSearchCV(model,grid,**options)
    elif family==1:search=RandomizedSearchCV(model,grid,n_iter=3,random_state=c['seed'],**options)
    elif family==2:search=HalvingGridSearchCV(model,grid,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**options)
    else:search=HalvingRandomSearchCV(model,grid,n_candidates=1 if layout==5 else 2 if c['custom']else 4,factor=2,min_resources=16,max_resources=48,random_state=c['seed'],**options)
    with warnings.catch_warnings(record=True)as notes:
        warnings.simplefilter('always');search.fit(x,np.ones(48)if c['with_y']else None)
        value=search.score(q,np.array([0.])if c['with_y']else None);z=search.transform(q)
        inv=hasattr(search.best_estimator_,'inverse_transform');samples=hasattr(search.best_estimator_,'score_samples')
        inverse=search.inverse_transform(z)if inv else np.empty(0)
        ll=search.score_samples(q)if samples else np.empty(0)
    r=search.cv_results_;nc=len(r['params']);flat=lambda a:np.asarray(a.toarray()if issparse(a)else a).ravel(order='F').tolist()
    return dict(metadata=[nc,int(search.best_index_)+1,float(search.best_score_),float(value),z.shape[1],int(issparse(z)),int(inv),int(samples)],
        split_test=flat(np.column_stack([r[f'split{i}_test_score']for i in range(3)])),split_train=flat(np.column_stack([r[f'split{i}_train_score']for i in range(3)])),
        mean=flat(r['mean_test_score']),ranks=flat(r['rank_test_score']),transform=flat(z),inverse=flat(inverse),samples=flat(ll),
        iterations=int(search.n_iterations_)if family>=2 else 0,resources=search.n_resources_ if family>=2 else [],candidates=search.n_candidates_ if family>=2 else [],warnings=[str(n.message)for n in notes])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),Path(__file__).with_name('compare_decomposition_parameters.py'),args.executable,root/'app/reference_target_free_search_driver.f90']
    files += [root/'src'/p for p in ('sklearn_search.f90','sklearn_search_adapters.f90','sklearn_pipeline.f90','sklearn_feature_composition.f90','sklearn_frozen.f90')]
    files += [Path(sklearn.__file__).parent/p for p in ('model_selection/_search.py','model_selection/_search_successive_halving.py','pipeline.py','frozen/_frozen.py')]
    frozen={str(p.resolve()):sha(p)for p in files};cases=list(fixtures());expected=[]
    for i,c in enumerate(cases):
        expected.append(source(c))
        if(i+1)%100==0:print('Source target-free fixtures',i+1,flush=True)
    payload=''.join(request(c)for c in cases);proc=subprocess.run([str(args.executable)],input=payload,text=True,capture_output=True)
    args.report.with_suffix('.stdout').write_text(proc.stdout);args.report.with_suffix('.stderr').write_text(proc.stderr)
    rows=iter(proc.stdout.splitlines());records=[]
    for number,(c,want)in enumerate(zip(cases,expected),1):
        header=next(rows,None);assert header==f'CASE {number}',(number,c,header,proc.returncode,proc.stderr[-3000:])
        actual=dict(metadata=np.fromstring(next(rows),sep=' ').tolist())
        for field in ('split_test','split_train','mean','ranks','transform','inverse','samples'):actual[field]=np.fromstring(next(rows),sep=' ').tolist()
        actual['iterations']=int(next(rows));actual['resources']=list(map(int,next(rows).split()));actual['candidates']=list(map(int,next(rows).split()))
        differences=[];tolerance=3e-6 if c['kind']==1 else 3e-7
        for field in ('split_test','split_train','mean','transform','inverse','samples'):
            if len(actual[field])!=len(want[field])or not np.allclose(actual[field],want[field],atol=tolerance,rtol=tolerance,equal_nan=True):differences.append(field)
        for field in ('ranks','iterations','resources','candidates'):
            if actual[field]!=want[field]:differences.append(field)
        a,b=actual['metadata'],want['metadata']
        if any(a[i]!=b[i]for i in(0,1,4,5,6,7)):differences.append('metadata')
        if not np.allclose(a[2:4],b[2:4],atol=tolerance,rtol=tolerance,equal_nan=True):differences.append('score')
        replay=rankdata(-np.array(actual['mean']),method='min').tolist();assert replay==actual['ranks']
        records.append(dict(case=c,native=actual,source=want,differences=differences,native_rank_replay=True))
    assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr)
    assert frozen=={p:sha(p)for p in frozen}
    failures=[i for i,r in enumerate(records)if r['differences']]
    args.report.write_text(json.dumps(dict(cases=len(records),failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Target-free search:',len(records),'cases;',len(failures),'strict failures');raise SystemExit(bool(failures))


if __name__=='__main__':main()
