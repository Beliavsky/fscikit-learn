"""Compare categorical histogram boosting with installed sklearn 1.6.1.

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
    for seed,loss,case in itertools.product([0,17],
            ['squared_error','absolute_error','quantile','poisson','gamma','binary','multiclass','one_class'],range(17)):
        rng=np.random.RandomState(seed+991);n=360;p=4
        if case==7:n=1200
        x=rng.normal(size=(n,p));q=rng.normal(size=(13,p));signal=np.zeros(n)
        categorical=[[0],[1],[3],[0,2],[1,3],[0,1,2,3]][case%6]
        if case==12:categorical=[]
        for j in range(p):
            if j not in categorical:signal+=x[:,j]/(j+1);continue
            card=[2,3,5,9][case%4]
            if case==7:card=255
            levels=np.linspace(-7.5,9.25,card)
            ids=rng.randint(card,size=n);qid=rng.randint(card,size=len(q))
            x[:,j]=levels[ids];q[:,j]=levels[qid]
            signal+=(np.sin(ids*2.1)+.2*ids)/(j+1)
            q[0,j]=999;q[1,j]=np.nan;q[2,j]=-999
            if case==2:
                x[-5:,j]=123.25
            if case==3:x[:,j]=np.nan
            if case in [4,16] and j==categorical[0]:
                x[:,j]=3.25;x[::3,j]=np.nan
            if case==1:x[rng.uniform(size=n)<.15,j]=np.nan
        if case in [4,16]:signal[np.isnan(x[:,categorical[0]])]+=4 if case==4 else -4
        y=signal+.2*rng.normal(size=n)
        if loss in ['poisson','gamma']:y=np.exp(.2*signal)
        if loss=='binary':y=np.where(signal>np.median(signal),7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,np.quantile(signal,[.3,.7]))]
        if loss=='one_class':y=np.full(n,7)
        validation=.25 if case in [5,8,9,13] else None
        if case==5:
            split_seed=int(np.random.RandomState(seed).randint(np.iinfo(np.uint32).max,dtype='u8'))
            _,heldout=train_test_split(np.arange(n),test_size=validation,random_state=split_seed,
                                      stratify=y if loss in ['binary','multiclass','one_class'] else None)
            x[heldout[:3],categorical[0]]=321.5
        w=rng.uniform(.1,2,size=n);w[::17]=0
        if case==6:w[x[:,categorical[0]]==np.min(x[:,categorical[0]])]=0
        mono=np.zeros(p,int)
        if case==14:
            numerical=[j for j in range(p) if j not in categorical]
            if numerical and loss!='multiclass':mono[numerical[0]]=1
        interaction=[None,'no_interactions','pairwise',[[0,1],[1,2]]][case%4]
        scoring='default' if case in [8,9] else 'loss'
        c=dict(kind=int(loss in ['binary','multiclass','one_class']),loss=loss,seed=seed,n=n,case=case,
               max_iter=6,max_leaves=7,max_depth=4,min_leaf=3,max_bins=255 if case==7 else 15,
               rate=.2,l2=.3,tol=1e-7,quantile=.3,early=case not in [0,7],initial_early=case not in [0,7],
               patience=3,weighted=case%2==1 or case==6,balanced=case in [1,8,9],warm=2 if case in [10,11,15] else 0,
               max_features=.45 if case in [9,13,15] else 1.,initial_fraction=1.,validation=validation,
               initial_validation=validation,initial_seed=seed,scoring=scoring,initial_scoring=scoring,
               early_mode='explicit',initial_mode='explicit',categorical=categorical,
               categorical_mode=2 if case in [2,7,15] else 1,level_change=1 if case==10 else 2 if case==11 else 0)
        yield c,x,q,y,w,mono,interaction,False

    # Categorical reordering combines with high-index, overlapping feature sets.
    for seed,loss,mode in itertools.product([0,17],['squared_error','binary','multiclass'],[1,2]):
        rng=np.random.RandomState(seed+1171);n=420;p=67;categorical=[1,33,65]
        x=rng.normal(size=(n,p));q=rng.normal(size=(13,p));signal=x[:,0].copy()
        for j in categorical:
            ids=rng.randint(5,size=n);x[:,j]=np.array([-8.,-2.5,0.,3.25,17.])[ids]
            q[:,j]=rng.choice([-8.,-2.5,0.,3.25,17.],size=len(q));q[0,j]=999;q[1,j]=np.nan
            signal+=np.sin(ids*1.8)
        y=signal+.1*rng.normal(size=n)
        if loss=='binary':y=np.where(signal>0,7,-3)
        if loss=='multiclass':y=np.array([-3,7,11])[np.digitize(signal,[-.5,.5])]
        x[rng.uniform(size=x.shape)<.01]=np.nan
        c=dict(kind=int(loss!='squared_error'),loss=loss,seed=seed,n=n,case=70,
               max_iter=6,max_leaves=7,max_depth=4,min_leaf=3,max_bins=15,rate=.2,l2=.3,tol=1e-7,
               quantile=.3,early=True,initial_early=True,patience=3,weighted=mode==2,balanced=False,
               warm=2,max_features=.45,initial_fraction=.9,validation=.25,initial_validation=.25,
               initial_seed=seed,scoring='loss',initial_scoring='loss',early_mode='explicit',initial_mode='explicit',
               categorical=categorical,categorical_mode=mode,level_change=0)
        yield c,x,q,y,rng.uniform(.1,2,size=n),np.zeros(p,int),[[1,33,65],[0,2]],False


def initial_x(c,x):
    result=x.copy()
    for j in c['categorical']:
        if c['level_change']==1:
            result[result[:,j]==np.nanmax(result[:,j]),j]=np.nanmin(result[:,j])
        elif c['level_change']==2:result[:20,j]=999
    return result



def finite_error(actual,expected):
    actual,expected=np.broadcast_arrays(actual,expected)
    finite=np.isfinite(actual)&np.isfinite(expected)
    return float(np.max(np.abs(actual[finite]-expected[finite]),initial=0))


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
    ap.add_argument('--case',type=int);args=ap.parse_args()
    exe=args.executable.resolve();checks=0;paths=0;cases=0;max_error=0.;seen_scores=set();category_nodes=0;one_category_nodes=0;recursion_cases=0;vocabulary_changes=0
    for c,x,q,y,w,mono,interaction,changed in fixtures():
        if args.case is not None and c['case']!=args.case:continue
        kw=dict(categorical_features=c['categorical'],max_iter=c['max_iter'],max_leaf_nodes=c['max_leaves'],max_depth=c['max_depth'],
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
                             early_stopping='auto' if c['initial_mode']=='auto' else c['initial_early'],random_state=c['initial_seed']);model.fit(initial_x(c,x),y,**fit_kw)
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
        payload+=f"{c['categorical_mode']} {c['level_change']}\n"
        if c['categorical_mode']==1:
            payload+=' '.join(str(int(j in c['categorical'])) for j in range(x.shape[1]))+'\n'
        elif c['categorical_mode']==2:
            ids=c['categorical']+c['categorical'][:1] if c['case']==15 else c['categorical']
            payload+=str(len(ids))+'\n'+' '.join(str(j+1) for j in ids)+'\n'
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
                max_error=max(max_error,finite_error(actual,want))
            checks+=1
        for j in range(p):np.testing.assert_array_equal(a(10+j),model._bin_mapper.bin_thresholds_[j]);checks+=1
        for k in range(nt):
            np.testing.assert_array_equal(a(10+p+k),[len(t[k].nodes) for t in model._predictors]);checks+=1
        np.testing.assert_allclose(a(10+p+nt),model.validation_score_,rtol=3e-10,atol=3e-10,equal_nan=True)
        max_error=max(max_error,finite_error(a(10+p+nt),model.validation_score_))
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
        np.testing.assert_array_equal(a(offset),[int(j in c['categorical']) for j in range(p)]);checks+=1;offset+=1
        for k in range(nt):
            for stage in range(niter):
                tree=model._predictors[stage][k];nodes=tree.nodes
                np.testing.assert_array_equal(a(offset),nodes['is_categorical']);offset+=1;checks+=1
                np.testing.assert_array_equal(a(offset),np.where(nodes['is_leaf'],0,nodes['bin_threshold']+1));offset+=1;checks+=1
                np.testing.assert_allclose(a(offset),nodes['num_threshold'],rtol=3e-10,atol=3e-10)
                max_error=max(max_error,finite_error(a(offset),nodes['num_threshold']));offset+=1;checks+=1
                for field in ['count','depth']:
                    np.testing.assert_array_equal(a(offset),nodes[field]);offset+=1;checks+=1
                for field in ['value','gain']:
                    np.testing.assert_allclose(a(offset),nodes[field],rtol=3e-10,atol=3e-10)
                    max_error=max(max_error,finite_error(a(offset),nodes[field]));offset+=1;checks+=1
                for node in nodes:
                    if not node['is_categorical']:continue
                    category_nodes+=1;one_category_nodes+=int(np.isinf(node['num_threshold']))
                    for bitsets in [tree.binned_left_cat_bitsets,tree.raw_left_cat_bitsets]:
                        bits=bitsets[node['bitset_idx']]
                        expected_bits=[(int(bits[j//32])>>(j%32))&1 for j in range(256)]
                        np.testing.assert_array_equal(a(offset),expected_bits,err_msg=str(c));offset+=1;checks+=1
        if c['weighted']:
            np.testing.assert_array_equal(a(offset),[])
        else:
            recursion_cases+=1
            feature=c['categorical'][0] if c['categorical'] else 0
            recursion=model._compute_partial_dependence_recursion(q[:,[feature]],np.array([feature],dtype=np.int32))
            np.testing.assert_allclose(a(offset),recursion.ravel(order='F'),rtol=3e-10,atol=3e-10,equal_nan=True)
            max_error=max(max_error,finite_error(a(offset),recursion.ravel(order='F')))
        offset+=1;checks+=1
        assert offset==len(lines),(offset,len(lines))
        cases+=1;seen_scores.add(c['scoring'])
        vocabulary_changes+=int(c['level_change']>0)
        if args.limit and cases>=args.limit:break
        if cases%112==0:print(f'{cases} categorical histogram fixtures passed',flush=True)
    source=Path(sklearn.__file__).parent
    files=['ensemble/_hist_gradient_boosting/gradient_boosting.py','ensemble/_hist_gradient_boosting/grower.py',
           'ensemble/_hist_gradient_boosting/binning.py','ensemble/_hist_gradient_boosting/_binning.pyx',
           'ensemble/_hist_gradient_boosting/splitting.pyx','ensemble/_hist_gradient_boosting/_predictor.pyx',
           'ensemble/_hist_gradient_boosting/_bitset.pyx','preprocessing/_encoders.py',
           '_loss/loss.py','_loss/link.py','metrics/_scorer.py','metrics/_regression.py',
           'metrics/_classification.py','metrics/_ranking.py','utils/_indexing.py']
    native=['src/sklearn_histogram_binning.f90','src/sklearn_histogram_tree.f90','src/sklearn_hist_gradient_boosting.f90',
            'app/reference_hist_categorical_driver.f90','validation/compare_hist_categorical.py','src/sklearn_resampling.f90','src/sklearn_pcg64_rng.f90']
    report=dict(verification_complete=True,fixtures=cases,comparison_groups=checks,validated_leaf_paths=paths,
                numpy_reduction_buffer=np.getbufsize(),scorers=sorted(seen_scores),
                categorical_split_nodes=category_nodes,one_category_missing_nodes=one_category_nodes,
                recursion_fixtures=recursion_cases,vocabulary_change_fixtures=vocabulary_changes,
                max_absolute_error=max_error,rtol=3e-10,atol=3e-10,sklearn=sklearn.__version__,numpy=np.__version__,
                executable=str(exe),native_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                source_sha256={f:hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
                inputs_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in native})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} comparison groups, {paths} validated leaf paths / {cases} fixtures passed')

if __name__=='__main__':main()
