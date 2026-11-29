"""Histogram recursion, inspection dispatch, grids and ICE vs sklearn 1.6.1."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['LOKY_MAX_CPU_COUNT']='1'
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import warnings
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence
from sklearn.inspection._partial_dependence import _grid_from_X
from sklearn.utils._response import _get_response_values
from sklearn.utils import Bunch

ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for seed,loss,case in itertools.product([0,17],
            ['squared_error','absolute_error','quantile','poisson','gamma','binary','multiclass','one_class'],range(22)):
        rng=np.random.RandomState(seed+917);n=73;p=4
        x=rng.normal(size=(n,p));signal=x[:,0]+x[:,1]*x[:,2]
        y=signal
        kind=int(loss in ['binary','multiclass','one_class'])
        if loss in ['poisson','gamma']:y=np.exp(.3*signal)
        if loss=='binary':y=np.where(signal>0,7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,[-.4,.4])]
        if loss=='one_class':y=np.full(n,7)
        if case%4==1:x[rng.uniform(size=x.shape)<.12]=np.nan
        if case==21:x[0,0]=-np.inf;x[-1,0]=np.inf
        w=rng.uniform(.2,2,size=n);w[::13]=0
        pw=rng.uniform(.2,2,size=n);pw[::7]=-.1
        features=[0] if case%3 else [p-1,0]
        if case in [16,17]:features=[0,0]
        if case==2:features=[]
        grid=rng.normal(size=(7,len(features)))
        if len(features):grid[0]=np.nan;grid[1]=-np.inf;grid[-1]=np.inf
        operation=int(case>=3);method='auto';response='auto';which='average';fit_weighted=False;pd_weighted=False;refit=0
        if case in [4,16,18,19,20]:method='recursion'
        if case in [5,9,11,14,17,21]:method='brute'
        if case in [6,11,19]:which='both'
        if case==7:which='individual'
        if case in [8,20]:pd_weighted=True
        if case==9:response='decision_function'
        if case in [10,11]:fit_weighted=True
        if case==13:refit=1
        if case==14:refit=3
        if case==15:refit=2
        if case==18:response='predict_proba'
        categorical=np.zeros(p,bool)
        if case in [6,12]:x[:,1]=np.arange(n)%3;categorical[1]=True
        mono=np.zeros(p,int)
        if case==14 and loss!='multiclass':mono[0]=1
        c=dict(operation=operation,kind=kind,loss=loss,case=case,seed=seed,steps=6,min_leaf=3,leaves=9,bins=15,
               fit_weighted=fit_weighted,balanced=kind and case in [1,12],early=case==12,refit=refit,
               rate=.2,l2=.3,fraction=.45 if case%2 else 1.,validation=.25 if case==12 else 0.,
               method=method,response=response,which=which,resolution=3 if case not in [6,12] else 4,
               pd_weighted=pd_weighted,limits=[.05,.95])
        yield c,x,y,w,pw,np.array(features,int),grid,categorical,mono


    for n,loss,case in itertools.product([2,7],['binary','one_class'],range(8)):
        x=np.column_stack([np.arange(n,dtype=float),np.sin(np.arange(n,dtype=float))])
        y=np.full(n,7) if loss=='one_class' else np.where(np.arange(n)%2,7,-3)
        c=dict(operation=1,kind=1,loss=loss,case=30+case,seed=0,steps=3,min_leaf=1,leaves=3,bins=7,
               fit_weighted=False,balanced=False,early=False,refit=0,rate=.2,l2=.3,fraction=1.,validation=0.,
               method='auto' if case%2 else 'brute',response='decision_function' if case>=4 else 'auto',
               which=['average','both','individual'][case%3],resolution=3 if case%2 else 2,
               pd_weighted=False,limits=[.05,.95])
        yield c,x,y,np.ones(n),np.ones(n),np.array([0]),np.zeros((1,1)),np.zeros(2,bool),np.zeros(2,int)


def encode(c,x,y,w,pw,features,grid,categorical,mono):
    n,p=x.shape
    def line(values):return ' '.join(map(str,values))
    header=[c['operation'],c['kind'],n,p,c['steps'],c['seed'],c['min_leaf'],c['leaves'],c['bins'],
            int(c['fit_weighted']),int(c['balanced']),int(c['early']),c['refit']]
    lines=[line(header),line([c['loss'],c['rate'],c['l2'],c['fraction'],c['validation']])]
    lines.extend(line(row) for row in x)
    lines.extend([line(y),line(w),line(pw),line(mono),'0',
                  line([len(features),len(grid),c['resolution'],int(c['pd_weighted'])]),
                  line([c['method'],c['response'],c['which'],*c['limits']])])
    if len(features):lines.append(line(features+1))
    lines.append(line(categorical.astype(int)))
    if len(features):lines.extend(line(row) for row in grid)
    return '\n'.join(lines)+'\n'


def fit_model(c,x,y,w,mono):
    kw=dict(max_iter=c['steps'],random_state=c['seed'],min_samples_leaf=c['min_leaf'],max_leaf_nodes=c['leaves'],
            max_bins=c['bins'],learning_rate=c['rate'],l2_regularization=c['l2'],max_features=c['fraction'],
            early_stopping=c['early'],validation_fraction=c['validation'] or None,
            monotonic_cst=mono if np.any(mono) else None)
    if c['kind']:model=HistGradientBoostingClassifier(**kw,class_weight='balanced' if c['balanced'] else None)
    else:model=HistGradientBoostingRegressor(**kw,loss=c['loss'],quantile=.5 if c['loss']=='quantile' else None)
    model.fit(x,y,**({'sample_weight':w} if c['fit_weighted'] or c['refit'] else {}))
    if c['refit']:
        if c['refit']==2:
            model=HistGradientBoostingClassifier(**kw,class_weight='balanced' if c['balanced'] else None) if c['kind'] else HistGradientBoostingRegressor(**kw,loss=c['loss'],quantile=.5 if c['loss']=='quantile' else None)
        elif c['refit']==3:model=copy.deepcopy(model)
        model.fit(x,y)
    return model


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--limit',type=int);args=ap.parse_args()
    checks=0;rejects=0;cases=0;maximum=0.;rejection_types={};shape_failures=[];shape_groups=0
    for c,x,y,w,pw,features,grid,categorical,mono in fixtures():
        before_checks=checks;shape_failure=False
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=fit_model(c,x,y,w,mono)
            try:
                if c['operation']==0:expected=model._compute_partial_dependence_recursion(grid,features)
                else:expected=partial_dependence(model,x,features,percentiles=tuple(c['limits']),grid_resolution=c['resolution'],
                         categorical_features=categorical,kind=c['which'],method=c['method'],response_method=c['response'],
                         sample_weight=pw if c['pd_weighted'] else None)
                error=None
            except (ValueError,NotImplementedError) as failure:
                if c['operation']==1 and 'cannot reshape' in str(failure) and c['kind']:
                    # Preserve the intended fixed-rank result, following the
                    # established callback API. Use actual source responses,
                    # and label this identity separately from public parity.
                    source_grid,axes=_grid_from_X(x[:,features],tuple(c['limits']),categorical[features],c['resolution'])
                    responses=[]
                    response_method=['predict_proba','decision_function'] if c['response']=='auto' else c['response']
                    for point in source_grid:
                        data=x.copy()
                        for j,feature in enumerate(features):data[:,feature]=point[j]
                        values,_=_get_response_values(model,data,response_method=response_method)
                        responses.append(np.asarray(values).reshape(len(x),-1))
                    individual=np.stack(responses,axis=2).transpose(1,0,2)
                    average=np.average(individual,axis=1,weights=pw if c['pd_weighted'] else None)
                    expected=Bunch(grid_values=axes)
                    if c['which']!='individual':expected.average=average.reshape((-1,*[len(v) for v in axes]))
                    if c['which']!='average':expected.individual=individual.reshape((-1,len(x),*[len(v) for v in axes]))
                    shape_failures.append(dict(**c,message=str(failure)));shape_failure=True;error=None
                else:error=type(failure).__name__
        run=subprocess.run([str(args.executable.resolve())],input=encode(c,x,y,w,pw,features,grid,categorical,mono),
                           text=True,capture_output=True)
        if error:
            assert run.returncode!=0 and 'fscikit-learn:' in run.stdout+run.stderr,(c,error,run.stdout,run.stderr)
            rejects+=1;rejection_types[error]=rejection_types.get(error,0)+1
        else:
            assert run.returncode==0,(c,run.stdout,run.stderr)
            lines=run.stdout.splitlines()
            def array(i):return np.fromstring(lines[i],sep=' ')
            def check(actual,want):
                nonlocal checks,maximum
                np.testing.assert_allclose(actual,want,rtol=3e-10,atol=3e-10,equal_nan=True,err_msg=str(c))
                mask=np.isfinite(actual)&np.isfinite(want)
                maximum=max(maximum,float(np.max(abs(actual[mask]-want[mask]),initial=0)));checks+=1
            if c['operation']==0:
                np.testing.assert_array_equal(array(0),expected.shape);checks+=1
                check(array(1).reshape(expected.shape,order='F'),expected)
                assert len(lines)==2
            else:
                axes=expected.grid_values;assert int(lines[0])==len(axes);checks+=1
                for i,want in enumerate(axes):check(array(1+i),want)
                offset=1+len(axes);has_average,has_individual=map(int,lines[offset].split());offset+=1
                assert bool(has_average)==('average' in expected) and bool(has_individual)==('individual' in expected);checks+=1
                points=int(np.prod([len(axis) for axis in axes]))
                for name,flag in [('average',has_average),('individual',has_individual)]:
                    if not flag:continue
                    want=expected[name].reshape((-1,points) if name=='average' else (-1,len(x),points))
                    np.testing.assert_array_equal(array(offset),want.shape);checks+=1;offset+=1
                    check(array(offset).reshape(want.shape,order='F'),want);offset+=1
                assert offset==len(lines),(offset,len(lines),c)
        if shape_failure:shape_groups+=checks-before_checks
        cases+=1
        if cases%88==0:print(f'{cases} histogram partial-dependence fixtures checked',flush=True)
        if args.limit and cases>=args.limit:break
    source=Path(sklearn.__file__).parent
    report=dict(verification_complete=True,sklearn=sklearn.__version__,numpy=np.__version__,fixtures=cases,
                comparison_groups=checks,literal_comparison_groups=checks-shape_groups,
                source_binary_shape_identity_groups=shape_groups,source_shape_failures=shape_failures,rejections=rejects,rejection_types=rejection_types,max_absolute_error=maximum,
                native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),
                source_sha256={p:hashlib.sha256((source/p).read_bytes()).hexdigest() for p in [
                    'ensemble/_hist_gradient_boosting/gradient_boosting.py','ensemble/_hist_gradient_boosting/_predictor.pyx',
                    'inspection/_partial_dependence.py']})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} histogram partial-dependence groups / {cases} fixtures; {rejects} matched rejections')
if __name__=='__main__':main()
