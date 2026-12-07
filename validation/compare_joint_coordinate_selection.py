"""Cold clones, weighted folds and matrix coordinate parameter search against sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, itertools, json, subprocess, sys, warnings
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, _coordinate_descent
from sklearn.model_selection import cross_validate, cross_val_predict, GridSearchCV
from compare_joint_coordinate_composition import fixture, sha


def configurations():
    for seed, kind, selection, weighted, intercept, limit in itertools.product([17,61], range(2), range(2), range(2), range(2), [2,200]):
        yield dict(seed=seed, kind=kind, selection=selection, weighted=weighted, intercept=intercept, limit=limit, k=2, layout=0)


def source(c):
    x, _, y, w = fixture(c); x=x.toarray()
    options=dict(alpha=.03, max_iter=c['limit'], tol=1e-10, warm_start=True, random_state=17,
                 selection='random' if c['selection'] else 'cyclic', fit_intercept=bool(c['intercept']))
    if c['kind']==0: options['l1_ratio']=.4
    model=(ElasticNet if c['kind']==0 else Lasso)(**options)
    kwargs={'sample_weight':w} if c['weighted'] else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); model.fit(x,2*y+1,**kwargs)
        cv=cross_validate(model,x,y,cv=3,scoring='neg_mean_squared_error',return_train_score=True,params=kwargs)
        pred=cross_val_predict(model,x,y,cv=3,params=kwargs)
        auto=cross_validate(model,x,y,cv=3,params=kwargs)
        search=GridSearchCV(model,{'alpha':[.3,.03,.003]},cv=3,scoring='neg_mean_squared_error');search.fit(x,y,**kwargs)
    arrays=[cv['test_score'][:,None],cv['train_score'][:,None],pred,auto['test_score'][:,None],
            np.stack([search.cv_results_[f'split{i}_test_score'] for i in range(3)],axis=1),search.predict(x)]
    return dict(matrices=[dict(shape=list(a.shape),data=a.ravel().tolist()) for a in arrays], best=int(search.best_index_))


def encode(c):
    x,_,y,w=fixture(c);x=x.toarray()
    arrays=[x.T.ravel(),y.T.ravel(),w]
    return ' '.join(map(str,[len(x),4,2]+[c[k] for k in ['kind','selection','weighted','intercept','limit']]))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a) for a in arrays)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    files=[Path(__file__),root/'validation/compare_joint_coordinate_composition.py',root/'app/reference_joint_coordinate_selection_driver.f90',
           Path(sys.executable),Path(_coordinate_descent.__file__),a.executable,*root.glob('src/*.f90')]
    frozen={str(p.resolve()):sha(p) for p in files}
    records=[dict(config=c,source=source(c)) for c in configurations()]
    a.report.with_name(a.report.stem+'_oracles.json').write_text(json.dumps(dict(records=records,inputs_sha256=frozen),indent=2)+'\n')
    p=subprocess.run([str(a.executable.resolve())],input=''.join(encode(r['config']) for r in records),text=True,capture_output=True)
    a.report.with_suffix('.stdout.log').write_text(p.stdout);a.report.with_suffix('.stderr.log').write_text(p.stderr)
    failures=[];lines=p.stdout.splitlines();i=0
    if p.returncode: failures.append(dict(returncode=p.returncode,stdout=p.stdout[-2000:],stderr=p.stderr[-2000:]))
    else:
        for j,r in enumerate(records):
            values=[]
            for k in range(6):
                shape=list(map(int,lines[i].split()));data=list(map(float,lines[i+1].split()));i+=2
                assert len(shape)==2 and np.prod(shape)==len(data)
                values.append(dict(shape=shape,data=data))
            native=dict(matrices=values,best=int(lines[i]));i+=1;r['native']=native
            for k,(v,w) in enumerate(zip(values,r['source']['matrices'])):
                if v['shape']!=w['shape'] or not np.allclose(v['data'],w['data'],rtol=3e-8,atol=3e-8): failures.append(dict(index=j,matrix=k))
            if native['best']!=r['source']['best']:failures.append(dict(index=j,best=True))
        assert i==len(lines)
    assert frozen=={p:sha(p) for p in frozen}
    a.report.write_text(json.dumps(dict(configurations=len(records),records=records,failures=failures,inputs_sha256=frozen,rtol=3e-8,atol=3e-8),indent=2)+'\n')
    print('Joint coordinate selection:',len(records),'configurations;',len(failures),'failures',failures[:10],flush=True)
    raise SystemExit(bool(failures))


if __name__=='__main__':main()
