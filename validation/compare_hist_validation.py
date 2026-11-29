"""Compare validation-stopped histogram boosting with installed sklearn 1.6.1.

Also check each native path against its allowed feature groups; this catches
accidental reuse of sibling state even when aggregate predictions look close.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from compare_hist_boosting import ROOT, encode
from sklearn.model_selection import train_test_split


def fixtures():
    for seed,loss,case in itertools.product([0,7,17,42],
            ['squared_error','absolute_error','quantile','poisson','gamma','binary','multiclass','one_class'],range(12)):
        rng=np.random.RandomState(seed+551);n=111;p=4
        x=rng.normal(size=(n,p));q=rng.normal(size=(17,p));signal=x[:,0]+.7*x[:,1]*x[:,2]
        y=signal+.3*rng.normal(size=n)
        if loss in ['poisson','gamma']:y=np.exp(.3*signal)
        if loss=='binary':y=np.where(signal>0,7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,[-.5,.5])]
        if loss=='one_class':y=np.full(n,7)
        if case%3==1:x[rng.uniform(size=x.shape)<.1]=np.nan;q[0]=np.nan
        w=rng.uniform(.1,2,size=n);w[::17]=0
        mono=np.zeros(p,int)
        if case==6 and loss!='multiclass':mono[0]=1
        interaction=[None,'no_interactions','pairwise',[[0,1],[1,2]]][case%4]
        validation=[.1,.25,.6,17,None,.2,.1,.25,None,.1,.25,.5][case]
        initial_validation=validation
        if case==7:initial_validation=None
        if case==8:initial_validation=.25
        if case==9:initial_validation=.5
        early=case!=10
        c=dict(kind=int(loss in ['binary','multiclass','one_class']),loss=loss,seed=seed,case=case,
               max_iter=12,max_leaves=9,max_depth=4,min_leaf=3,max_bins=15,rate=.2,l2=.3,tol=1e-5,
               quantile=.3,early=early,initial_early=early if case!=11 else False,patience=3,
               weighted=bool(case%2),balanced=case%4==1,warm=2 if case>=5 else 0,
               max_features=.45 if case%2 else 1.,initial_fraction=1.,validation=validation,
               initial_validation=initial_validation,initial_seed=seed if case!=9 else seed+7)
        yield c,x,q,y,w,mono,interaction,False
    # Large categorical-index groups combine held-out loss with seeded masks.
    for seed,loss in itertools.product([0,17],['squared_error','binary','multiclass']):
        rng=np.random.RandomState(seed+623);n=150;p=67
        x=rng.normal(size=(n,p));q=rng.normal(size=(17,p));signal=x[:,33]+x[:,1]*x[:,65]
        y=signal
        if loss=='binary':y=np.where(signal>0,7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,[-.5,.5])]
        c=dict(kind=int(loss!='squared_error'),loss=loss,seed=seed,case=70,max_iter=12,max_leaves=9,
               max_depth=4,min_leaf=3,max_bins=15,rate=.2,l2=.3,tol=1e-5,quantile=.3,early=True,
               initial_early=True,patience=3,weighted=False,balanced=False,warm=2,max_features=.45,
               initial_fraction=.9,validation=.25,initial_validation=.25,initial_seed=seed)
        yield c,x,q,y,np.ones(n),np.zeros(p,int),[[1,33,65],[0,2]],False
    # Only held-out targets are extreme: training gradients stay in float32 range.
    for loss,weighted in itertools.product(['squared_error','absolute_error','quantile','poisson','gamma'],[False,True]):
        seed=0;n=45;p=3;rng=np.random.RandomState(211)
        x=rng.normal(size=(n,p));q=rng.normal(size=(11,p))
        y=np.ones(n)*(10 if loss=='poisson' else .1)
        split_seed=np.random.RandomState(seed).randint(np.iinfo(np.uint32).max,dtype='u8')
        train,validation_ids=train_test_split(np.arange(n),test_size=.2,random_state=int(split_seed))
        y[validation_ids[0]]=1e308
        w=np.ones(n)*2
        if weighted:w[validation_ids[0]]=0
        c=dict(kind=0,loss=loss,seed=seed,case=80,max_iter=6,max_leaves=3,max_depth=2,min_leaf=3,
               max_bins=15,rate=.2,l2=.3,tol=1e-7,quantile=.3,early=True,initial_early=True,
               patience=3,weighted=weighted,balanced=False,warm=0,max_features=.5,initial_fraction=1.,
               validation=.2,initial_validation=.2,initial_seed=seed)
        yield c,x,q,y,w,np.zeros(p,int),None,False


def group_sets(interaction,p):
    if interaction is None:return [set(range(p))]
    if interaction=='no_interactions':groups=[{j} for j in range(p)]
    elif interaction=='pairwise':groups=list(map(set,itertools.combinations(range(p),2)))
    else:groups=list(map(set,interaction))
    rest=set(range(p))-set().union(*groups)
    if rest:groups.append(rest)
    return groups


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--limit',type=int);args=ap.parse_args()
    exe=args.executable.resolve();checks=0;paths=0;cases=0;max_error=0.
    for c,x,q,y,w,mono,interaction,changed in fixtures():
        kw=dict(max_iter=c['max_iter'],max_leaf_nodes=c['max_leaves'],max_depth=c['max_depth'],
                min_samples_leaf=c['min_leaf'],max_bins=c['max_bins'],learning_rate=c['rate'],
                l2_regularization=c['l2'],random_state=c['seed'],early_stopping=c['early'],
                validation_fraction=c['validation'],n_iter_no_change=c['patience'],tol=c['tol'],
                monotonic_cst=mono if np.any(mono) else None,interaction_cst=interaction,max_features=c['max_features'])
        if c['kind']:model=HistGradientBoostingClassifier(**kw,class_weight='balanced' if c['balanced'] else None)
        else:model=HistGradientBoostingRegressor(**kw,loss=c['loss'],quantile=.3 if c['loss']=='quantile' else None)
        fit_kw={'sample_weight':w} if c['weighted'] else {}
        if c['warm']:
            model.set_params(max_iter=c['warm'],interaction_cst=None if changed else interaction,
                             max_features=c['initial_fraction'],validation_fraction=c['initial_validation'],
                             early_stopping=c['initial_early'],random_state=c['initial_seed']);model.fit(x,y,**fit_kw)
            model.set_params(max_iter=c['max_iter'],warm_start=True,interaction_cst=interaction,max_features=c['max_features'],
                             validation_fraction=c['validation'],early_stopping=c['early'],random_state=c['seed'])
        model.fit(x,y,**fit_kw)
        mode=0;groups=[]
        if interaction=='no_interactions':mode=1
        elif interaction=='pairwise':mode=2
        elif interaction is not None:mode=3;groups=interaction
        def controls(value):
            if value is None:return 0.,0
            return (0.,value) if isinstance(value,int) else (value,0)
        fraction,count=controls(c['validation']);initial_fraction,initial_count=controls(c['initial_validation'])
        extra=f"{fraction} {count} {initial_fraction} {initial_count} {int(c['initial_early'])} {c['initial_seed']}\n"
        payload=encode(c,x,q,y,w,mono)+extra+f"{c['max_features']} {c['initial_fraction']}\n"+f'{mode} {len(groups)} {int(changed)}\n'
        for group in groups:
            payload+=str(len(group))+'\n'
            if group:payload+=' '.join(str(j+1) for j in group)+'\n'
        run=subprocess.run([str(exe)],input=payload,text=True,capture_output=True,cwd=ROOT)
        assert run.returncode==0,(c,run.stdout,run.stderr)
        lines=run.stdout.splitlines();niter,nt,p=map(int,lines[0].split())
        def a(i):return np.fromstring(lines[i],sep=' ')
        expected={0:np.array([model.n_iter_,model.n_trees_per_iteration_,p]),
                  1:model._baseline_prediction.ravel(),2:model._raw_predict(x).ravel(order='F'),
                  3:model._raw_predict(q).ravel(order='F'),
                  4:np.stack(list(model._staged_raw_predict(q)),axis=2).ravel(order='F'),5:model.predict(q),
                  7:model.train_score_,9:model._bin_mapper.n_bins_non_missing_}
        if c['kind']:expected.update({6:model.predict_proba(q).ravel(order='F'),8:model.classes_})
        for idx,want in expected.items():
            actual=a(idx)
            if idx in [0,8,9] or idx==5 and c['kind']:np.testing.assert_array_equal(actual,want,err_msg=str(c))
            else:
                np.testing.assert_allclose(actual,want,rtol=3e-10,atol=3e-10,err_msg=f'{c}, field {idx}')
                max_error=max(max_error,float(np.max(abs(actual-want),initial=0)))
            checks+=1
        for j in range(p):np.testing.assert_array_equal(a(10+j),model._bin_mapper.bin_thresholds_[j]);checks+=1
        for k in range(nt):
            np.testing.assert_array_equal(a(10+p+k),[len(t[k].nodes) for t in model._predictors]);checks+=1
        np.testing.assert_allclose(a(10+p+nt),model.validation_score_,rtol=3e-10,atol=3e-10,equal_nan=True)
        checks+=1
        offset=11+p+nt
        allowed=group_sets(interaction,p)
        for k in range(nt):
            for stage in range(niter):
                features=a(offset).astype(int)-1;left=a(offset+1).astype(int)-1;right=a(offset+2).astype(int)-1
                offset+=3
                source=model._predictors[stage][k].nodes
                np.testing.assert_array_equal(left,np.where(source['is_leaf'], -1, source['left'].astype(int)))
                np.testing.assert_array_equal(right,np.where(source['is_leaf'], -1, source['right'].astype(int)))
                np.testing.assert_array_equal(features[left>=0],source['feature_idx'][left>=0]);checks+=3
                stack=[(0,set())]
                while stack:
                    node,used=stack.pop()
                    if left[node]<0:
                        constraint=[set(range(p))] if changed and stage<c['warm'] else allowed
                        assert any(used<=group for group in constraint),(c,used,constraint)
                        paths+=1;continue
                    used=used|{features[node]}
                    stack.extend([(left[node],used),(right[node],used)])
        assert offset==len(lines),(offset,len(lines))
        cases+=1
        if args.limit and cases>=args.limit:break
        if cases%112==0:print(f'{cases} validation-stopped histogram fixtures passed',flush=True)
    source=Path(sklearn.__file__).parent
    files=['ensemble/_hist_gradient_boosting/gradient_boosting.py','ensemble/_hist_gradient_boosting/grower.py']
    native=['src/sklearn_histogram_tree.f90','src/sklearn_hist_gradient_boosting.f90',
            'app/reference_hist_validation_driver.f90','validation/compare_hist_validation.py','src/sklearn_resampling.f90','src/sklearn_pcg64_rng.f90']
    report=dict(verification_complete=True,fixtures=cases,comparison_groups=checks,validated_leaf_paths=paths,
                max_absolute_error=max_error,rtol=3e-10,atol=3e-10,sklearn=sklearn.__version__,numpy=np.__version__,
                executable=str(exe),native_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
                inputs_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in native})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} comparison groups, {paths} validated leaf paths / {cases} fixtures passed')

if __name__=='__main__':main()
