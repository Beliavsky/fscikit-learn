"""Compare scored/automatic-stopped histogram boosting with installed sklearn 1.6.1.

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
    from compare_hist_validation import fixtures as base_fixtures
    reg_names=['loss','default','r2','explained_variance','neg_mean_squared_error',
               'neg_root_mean_squared_error','neg_mean_absolute_error','neg_median_absolute_error',
               'neg_mean_absolute_percentage_error','max_error','neg_max_error',
               'neg_mean_squared_log_error','neg_root_mean_squared_log_error',
               'neg_mean_poisson_deviance','neg_mean_gamma_deviance']
    for c,x,q,y,w,mono,interaction,changed in base_fixtures():
        if c['seed'] not in [0,17] or c['case'] not in [0,1,2,5]:continue
        names=reg_names if not c['kind'] else ['loss','default','accuracy','balanced_accuracy','neg_mean_squared_error','r2','neg_mean_absolute_error']
        if c['loss'] in ['binary','multiclass']:names=names+['neg_log_loss']
        if c['loss'] in ['binary','one_class']:names=names+['roc_auc']
        for name in names:
            if name in ['max_error','neg_max_error'] and c['weighted']:continue
            d=dict(c,max_iter=8,scoring=name,initial_scoring=name,early_mode='explicit',initial_mode='explicit')
            if c['case']==2:d.update(validation=None,initial_validation=None)
            target=y.copy()
            if not c['kind'] and c['loss'] not in ['poisson','gamma']:
                target=np.exp(.2*target)
            yield d,x,q,target,w,mono,interaction,changed
    # Accuracy scorers are also legal on integer-valued regression responses.
    for seed,name in itertools.product([0,17],['accuracy','balanced_accuracy']):
        n=9;x=np.zeros((n,1));y=np.tile(np.arange(3),3).astype(float)
        c=dict(kind=0,loss='squared_error',seed=seed,case=88,max_iter=4,max_leaves=3,
               max_depth=2,min_leaf=20,max_bins=9,rate=.2,l2=0.,tol=0.,quantile=.3,early=True,
               initial_early=True,patience=2,weighted=seed==17,balanced=False,warm=0,
               max_features=1.,initial_fraction=1.,validation=None,initial_validation=None,
               initial_seed=seed,scoring=name,initial_scoring=name,early_mode='explicit',initial_mode='explicit')
        yield c,x,x[:3],y,np.ones(n),np.zeros(1,int),None,False
    # Cached scorers retain their identity when a warm fit changes scoring.
    for c,x,q,y,w,mono,interaction,changed in base_fixtures():
        if c['seed'] not in [0,17] or c['case']!=5:continue
        for scoring in ['neg_mean_squared_error','unused_scorer']:
            d=dict(c,max_iter=8,scoring=scoring,initial_scoring='default',
                   early_mode='explicit',initial_mode='explicit')
            yield d,x,q,y,w,mono,interaction,changed
    # Source's auto boundary uses original sample count, before holdout splitting.
    # Named scorers use a seeded (stratified for classification) 10,000-row subset.
    for seed,loss,n,validation,name in itertools.product([0,17],['squared_error','binary','multiclass'],
            [10000,10001,12003],[None,.1],['loss','default']):
        rng=np.random.RandomState(881);p=3
        x=rng.normal(size=(n,p));q=rng.normal(size=(7,p));signal=x[:,0]+.5*x[:,1]
        y=signal+.2*rng.normal(size=n)
        if loss=='binary':y=np.where(signal>0,7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,[-.4,.6])]
        c=dict(kind=int(loss!='squared_error'),loss=loss,seed=seed,n=n,case=90,max_iter=4,max_leaves=3,
               max_depth=2,min_leaf=200,max_bins=9,rate=.2,l2=.3,tol=1e-7,quantile=.3,early=False,
               initial_early=False,patience=2,weighted=seed==17,balanced=loss=='multiclass',warm=0,
               max_features=.7,initial_fraction=1.,validation=validation,initial_validation=validation,
               initial_seed=seed,scoring=name,initial_scoring=name,early_mode='auto',initial_mode='auto')
        w=rng.uniform(.1,2,size=n);w[::19]=0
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
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--limit',type=int)
    ap.add_argument('--large-only',action='store_true');args=ap.parse_args()
    exe=args.executable.resolve();checks=0;paths=0;cases=0;max_error=0.;seen_scores=set();auto_cases=0;subsampled=0
    for c,x,q,y,w,mono,interaction,changed in fixtures():
        if args.large_only and c['case']!=90:continue
        kw=dict(max_iter=c['max_iter'],max_leaf_nodes=c['max_leaves'],max_depth=c['max_depth'],
                min_samples_leaf=c['min_leaf'],max_bins=c['max_bins'],learning_rate=c['rate'],
                l2_regularization=c['l2'],random_state=c['seed'],early_stopping='auto' if c['early_mode']=='auto' else c['early'],
                scoring=None if c['scoring']=='default' else c['scoring'],
                validation_fraction=c['validation'],n_iter_no_change=c['patience'],tol=c['tol'],
                monotonic_cst=mono if np.any(mono) else None,interaction_cst=interaction,max_features=c['max_features'])
        if c['kind']:model=HistGradientBoostingClassifier(**kw,class_weight='balanced' if c['balanced'] else None)
        else:model=HistGradientBoostingRegressor(**kw,loss=c['loss'],quantile=.3 if c['loss']=='quantile' else None)
        fit_kw={'sample_weight':w} if c['weighted'] else {}
        if c['warm']:
            model.set_params(max_iter=c['warm'],interaction_cst=None if changed else interaction,
                             max_features=c['initial_fraction'],validation_fraction=c['initial_validation'],
                             scoring=None if c['initial_scoring']=='default' else c['initial_scoring'],
                             early_stopping='auto' if c['initial_mode']=='auto' else c['initial_early'],random_state=c['initial_seed']);model.fit(x,y,**fit_kw)
            model.set_params(max_iter=c['max_iter'],warm_start=True,interaction_cst=interaction,max_features=c['max_features'],
                             validation_fraction=c['validation'],scoring=None if c['scoring']=='default' else c['scoring'],
                             early_stopping='auto' if c['early_mode']=='auto' else c['early'],random_state=c['seed'])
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
        payload+=f"{c['scoring']} {c['initial_scoring']} {c['early_mode']} {c['initial_mode']}\n"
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
        np.testing.assert_array_equal(a(offset),[int(model.do_early_stopping_)]);checks+=1
        offset+=1
        assert offset==len(lines),(offset,len(lines))
        cases+=1;seen_scores.add(c['scoring'])
        auto_cases+=int(c['early_mode']=='auto')
        training_rows=len(y)
        if model.do_early_stopping_ and c['validation'] is not None:
            training_rows-=c['validation'] if isinstance(c['validation'],int) else int(np.ceil(len(y)*c['validation']))
        subsampled+=int(model.do_early_stopping_ and c['scoring']!='loss' and training_rows>10000)
        if args.limit and cases>=args.limit:break
        if cases%112==0:print(f'{cases} scored histogram fixtures passed',flush=True)
    source=Path(sklearn.__file__).parent
    files=['ensemble/_hist_gradient_boosting/gradient_boosting.py','ensemble/_hist_gradient_boosting/grower.py',
           '_loss/loss.py','_loss/link.py','metrics/_scorer.py','metrics/_regression.py',
           'metrics/_classification.py','metrics/_ranking.py','utils/_indexing.py']
    native=['src/sklearn_histogram_tree.f90','src/sklearn_hist_gradient_boosting.f90',
            'app/reference_hist_scoring_driver.f90','validation/compare_hist_scoring.py','src/sklearn_resampling.f90','src/sklearn_pcg64_rng.f90']
    report=dict(verification_complete=True,fixtures=cases,comparison_groups=checks,validated_leaf_paths=paths,
                large_only=args.large_only,numpy_reduction_buffer=np.getbufsize(),scorers=sorted(seen_scores),
                auto_fixtures=auto_cases,subsampled_training_scores=subsampled,
                max_absolute_error=max_error,rtol=3e-10,atol=3e-10,sklearn=sklearn.__version__,numpy=np.__version__,
                executable=str(exe),native_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
                inputs_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in native})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} comparison groups, {paths} validated leaf paths / {cases} fixtures passed')

if __name__=='__main__':main()
