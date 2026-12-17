"""Compare dense covariance composition/default-score search with sklearn 1.6.1."""
from pathlib import Path
import argparse, hashlib, inspect, json, os, subprocess, sys, warnings
import numpy as np
import scipy
import sklearn
from sklearn.covariance import EmpiricalCovariance, ShrunkCovariance, LedoitWolf, OAS, GraphicalLasso, GraphicalLassoCV, MinCovDet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();assert sklearn.__version__=='1.6.1' and np.__version__=='2.2.6' and scipy.__version__=='1.15.3'
    args.report.parent.mkdir(parents=True,exist_ok=True)
    inp=args.report.with_suffix('.in');out=args.report.with_suffix('.out');records=[]
    rng=np.random.default_rng(214)
    for seed in [7,42]:
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(48,3))@np.array([[1,.2,0],[0,1,.3],[0,0,1]])+np.array([.7,-.3,1.1])
        q=rng.normal(size=(9,3))+.2
        for family in range(1,8):
            for setting in range(2):
                centered=bool(setting);store=not centered
                constructors=[lambda:EmpiricalCovariance(assume_centered=centered,store_precision=store),
                    lambda:ShrunkCovariance(assume_centered=centered,store_precision=store,shrinkage=.23),
                    lambda:LedoitWolf(assume_centered=centered,store_precision=store,block_size=2),
                    lambda:OAS(assume_centered=centered,store_precision=store),
                    lambda:GraphicalLasso(assume_centered=centered,alpha=.08),
                    lambda:GraphicalLassoCV(assume_centered=centered,alphas=[.03,.08,.2],cv=3),
                    lambda:MinCovDet(assume_centered=centered,store_precision=store,support_fraction=.8,random_state=42)]
                for workflow in range(3):
                    base=constructors[family-1]();prefix=''
                    if workflow:
                        base=Pipeline([('scale',StandardScaler(with_mean=False)),('cov',base)]);prefix='cov__'
                        if workflow==2:base=Pipeline([('inner',base)]);prefix='inner__cov__'
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        base.fit(x);score=base.score(q)
                        search=GridSearchCV(base,{prefix+'assume_centered':[False,True]},cv=3,scoring=None,error_score='raise').fit(x)
                        expected=[score,search.best_index_+1,search.best_score_,*search.cv_results_['mean_test_score'],
                            *search.cv_results_['std_test_score'],*search.cv_results_['rank_test_score'],search.score(q)]
                    with inp.open('w') as stream:
                        stream.write(f'{len(x)} 3 {len(q)} {family} {setting} {workflow}\n');np.savetxt(stream,x,fmt='%.17g');np.savetxt(stream,q,fmt='%.17g')
                    run=subprocess.run([str(args.executable.resolve()),str(inp.resolve()),str(out.resolve())],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    assert run.returncode==0,(family,setting,workflow,run.stdout)
                    actual=np.array([float(v) for v in out.read_text().split()]);expected=np.array(expected)
                    assert actual.shape==expected.shape
                    exact=[1,7,8];assert np.array_equal(actual[exact],expected[exact]),(family,setting,workflow,actual,expected)
                    np.testing.assert_allclose(actual,expected,rtol=3e-9,atol=3e-10,err_msg=str((seed,family,setting,workflow)))
                    records.append(dict(seed=seed,family=type(constructors[family-1]()).__name__,setting=setting,workflow=workflow,max_abs_error=float(np.max(abs(actual-expected))),actual=actual.tolist(),expected=expected.tolist()))
        print('seed',seed,'passed',flush=True)
    source_files={inspect.getsourcefile(cls) for cls in [EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV,MinCovDet,Pipeline,GridSearchCV]}
    report=dict(python=sys.version,source_sha256={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sorted(source_files)},status='passed',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,configurations=len(records),fields=len(records)*10,
        cross_validation_fits=len(records)*6,refits=len(records),exact_best_indices_and_ranks=True,scaled_workflows_with_mean=False,known_mean_centered_tie_rank_difference=True,rtol=3e-9,atol=3e-10,max_abs_error=max(r['max_abs_error'] for r in records),records=records,
        executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n');print(len(records),'covariance configurations passed',flush=True)

if __name__=='__main__':main()
