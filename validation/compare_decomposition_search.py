"""Dense scalar/multi-target GridSearchCV over decomposition compositions."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, warnings
import numpy as np
import scipy, sklearn
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics.pairwise import rbf_kernel
from compare_decomposition_parameters import prototype


def fixtures():
    for kind,layout,rank,weighted,prefit in itertools.product(range(12),range(5),(1,2),range(2),range(2)):
        yield dict(kind=kind,layout=layout,rank=rank,weighted=weighted,prefit=prefit)
    for rank,weighted,prefit in itertools.product((1,2),range(2),range(2)):
        yield dict(kind=3,layout=5,rank=rank,weighted=weighted,prefit=prefit)


def arrays(c):
    rng=np.random.RandomState(619);x=rng.uniform(.1,2,size=(24,3));q=rng.uniform(.1,2,size=(3,3))
    x[[0,8,16]]=[.01,.04,.02]
    y=np.column_stack((1+2*x[:,0]-x[:,1],x[:,2]+.2*x[:,0]))
    weights=np.linspace(.2,2,24);weights[:2]=0
    if c['layout']==5:q=rbf_kernel(q,x,gamma=.4);x=rbf_kernel(x,x,gamma=.4)
    return x,q,y,weights


def request(c):
    data=arrays(c)
    return ' '.join(map(str,[24,data[0].shape[1]]+[c[k] for k in ('kind','layout','rank','weighted','prefit')]))+'\n'+''.join(' '.join(format(v,'.17g')for v in a.ravel(order='F'))+'\n'for a in data)


def source(c):
    kind,layout=c['kind'],c['layout'];width=2 if layout==2 else 3
    reduce=prototype(kind,width)
    if layout==5:reduce.set_params(kernel='precomputed',fit_inverse_transform=False)
    if layout==1:
        transform=FeatureUnion([('reduce',reduce),('raw','passthrough')],transformer_weights={'reduce':1.3,'raw':-.25});prefix='features__reduce__';name='features'
    elif layout==2:
        transform=ColumnTransformer([('reduce',reduce,[2,0])],remainder='passthrough');prefix='features__reduce__';name='features'
    else:transform=reduce;prefix='reduce__';name='reduce'
    model=Pipeline(([('scale',StandardScaler(with_mean=False))]if layout!=5 else [])+[(name,transform),('tail',Ridge(alpha=.3))])
    weightkey='tail__sample_weight'
    if layout==3:model=Pipeline([('nested',model)]);prefix='nested__'+prefix;weightkey='nested__'+weightkey
    if layout==4:model=TransformedTargetRegressor(regressor=model,transformer=StandardScaler());prefix='regressor__'+prefix
    count='transform_alpha'if kind==11 else'n_components';counts=[.1,.7]if kind==11 else[1,2]
    option,options=[('whiten',[False,True]),('whiten',['unit-variance','arbitrary-variance']),('noise_variance_init',[np.full(width,.5),np.full(width,1.5)]),('gamma',[.2,.6]),('solver',['mu','cd']),('beta_loss',[2.,1.]),('learning_method',['batch','online']),('alpha',[.1,.7]),('alpha',[.1,.7]),('alpha',[.1,.7]),('alpha',[.1,.7]),('transform_algorithm',['threshold','lasso_cd'])][kind]
    grid={prefix+count:counts,prefix+option:options}
    if layout==5:grid={prefix+count:counts,'tail__alpha':[.03,.3]}
    x,q,y,weights=arrays(c);target=y[:,0]if c['rank']==1 else y
    kwargs={weightkey:weights}if c['weighted']else{}
    with warnings.catch_warnings(record=True)as notes:
        warnings.simplefilter('always')
        if c['prefit']:model.fit(x,target,**kwargs);before=model.predict(q).copy()
        search=GridSearchCV(model,grid,cv=3,scoring='neg_mean_squared_error',return_train_score=True).fit(x,target,**kwargs)
        prediction=search.predict(q)
        if c['prefit']:assert np.array_equal(before,model.predict(q))
    r=search.cv_results_;flat=lambda a:np.asarray(a).ravel(order='F').tolist()
    return dict(best_index=int(search.best_index_)+1,best_score=float(search.best_score_),
        split_test=flat(np.column_stack([r[f'split{i}_test_score']for i in range(3)])),
        split_train=flat(np.column_stack([r[f'split{i}_train_score']for i in range(3)])),
        mean=flat(r['mean_test_score']),std=flat(r['std_test_score']),ranks=flat(r['rank_test_score']),
        prediction=flat(prediction),warnings=[str(v.message)for v in notes])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    assert(sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),Path(__file__).with_name('compare_decomposition_parameters.py'),args.executable,root/'app/reference_decomposition_search_driver.f90']
    paths += [root/'src'/p for p in ('sklearn_decomposition_search.f90','sklearn_search_adapters.f90','sklearn_matrix_models.f90','sklearn_feature_composition.f90')]
    paths += [Path(sklearn.__file__).parent/p for p in ('model_selection/_search.py','model_selection/_validation.py','pipeline.py','compose/_column_transformer.py','compose/_target.py')]
    frozen={str(p.resolve()):sha(p)for p in paths};cases=list(fixtures());expected=[source(c)for c in cases]
    payload=''.join(request(c)for c in cases);proc=subprocess.run([str(args.executable)],input=payload,text=True,capture_output=True)
    args.report.with_suffix('.stdout').write_text(proc.stdout);args.report.with_suffix('.stderr').write_text(proc.stderr)
    rows=iter(proc.stdout.splitlines());records=[]
    for number,(c,want)in enumerate(zip(cases,expected),1):
        header=next(rows,None);assert header==f'CASE {number}',(number,header,proc.returncode,proc.stderr[-3000:])
        best=next(rows).split();actual=dict(best_index=int(best[0]),best_score=float(best[1]))
        for field in ('split_test','split_train','mean','std','ranks','prediction'):actual[field]=np.fromstring(next(rows),sep=' ').tolist()
        assert next(rows).strip()=='prototype unchanged'
        differences=[]
        for field in actual:
            if field in ('best_index','ranks'):passed=actual[field]==want[field]
            else:passed=np.shape(actual[field])==np.shape(want[field])and np.allclose(actual[field],want[field],atol=3e-7,rtol=3e-7,equal_nan=True)
            if not passed:differences.append(field)
        replayed=rankdata(-np.asarray(actual['mean']),method='min').tolist()
        assert replayed==actual['ranks'] and actual['best_index']==int(np.argmin(replayed))+1
        records.append(dict(case=c,native=actual,source=want,differences=differences,prototype_unchanged=True,
            native_score_rank_replay=True,max_mean_difference=float(np.max(np.abs(np.asarray(actual['mean'])-want['mean'])))))
    assert proc.returncode==0 and next(rows,None)is None,(proc.returncode,proc.stderr)
    assert frozen=={p:sha(p)for p in frozen}
    failures=[i for i,r in enumerate(records)if r['differences']]
    args.report.write_text(json.dumps(dict(cases=len(records),candidate_fits=len(records)*13,failures=failures,records=records,inputs_sha256=frozen),indent=2)+'\n')
    print('Decomposition GridSearch:',len(records),'cases;',len(failures),'strict failures');raise SystemExit(bool(failures))


if __name__=='__main__':main()
