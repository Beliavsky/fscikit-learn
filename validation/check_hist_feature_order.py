"""Document high-index group ordering: native ascending order vs CPython sets.

The sorted-order reference below explicitly adapts sklearn's private group
iteration. It validates native sampling semantics, not exact literal sklearn
seed parity. Literal-reference differences are saved as known compatibility gaps.
"""
import os
os.environ['OMP_NUM_THREADS']='1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower
from compare_hist_boosting import ROOT,encode


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    original=TreeGrower._compute_interactions
    def sorted_interactions(self,node):
        allowed,indices=original(self,node)
        return np.sort(allowed),indices
    checks=0;gaps=[];fixtures=0;maximum=0.
    groups=[[1,33,65],[0,2],[5,6,37]]
    for seed in range(12):
        rng=np.random.RandomState(seed+871);n=180;p=67
        x=rng.normal(size=(n,p));q=rng.normal(size=(23,p))
        y=x[:,33]+.7*x[:,1]*x[:,65]+.3*x[:,2]
        for fraction in [.1,.45,.9]:
            c=dict(kind=0,loss='squared_error',seed=seed,case=seed,max_iter=6,max_leaves=9,max_depth=4,
                   min_leaf=3,max_bins=15,rate=.2,l2=.3,tol=1e-7,quantile=.3,early=False,patience=3,
                   weighted=False,balanced=False,warm=0)
            kw=dict(max_iter=6,max_leaf_nodes=9,max_depth=4,min_samples_leaf=3,max_bins=15,
                    learning_rate=.2,l2_regularization=.3,random_state=seed,early_stopping=False,
                    interaction_cst=groups,max_features=fraction)
            literal=HistGradientBoostingRegressor(**kw).fit(x,y)
            with patch.object(TreeGrower,'_compute_interactions',sorted_interactions):
                ordered=HistGradientBoostingRegressor(**kw).fit(x,y)
            payload=encode(c,x,q,y,np.ones(n),np.zeros(p,int))+f'{fraction} {fraction}\n3 {len(groups)} 0\n'
            for group in groups:payload+=str(len(group))+'\n'+' '.join(str(i+1) for i in group)+'\n'
            run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
            assert run.returncode==0,(seed,fraction,run.stdout,run.stderr)
            lines=run.stdout.splitlines()
            def a(i):return np.fromstring(lines[i],sep=' ')
            expected={1:ordered._baseline_prediction.ravel(),2:ordered._raw_predict(x).ravel(order='F'),
                      3:ordered._raw_predict(q).ravel(order='F'),5:ordered.predict(q),
                      4:np.stack(list(ordered._staged_raw_predict(q)),axis=2).ravel(order='F')}
            for index,want in expected.items():
                np.testing.assert_allclose(a(index),want,rtol=3e-10,atol=3e-10,err_msg=str((seed,fraction,index)))
                maximum=max(maximum,float(np.max(abs(a(index)-want),initial=0)));checks+=1
            offset=10+p+1
            for stage in range(6):
                features=a(offset).astype(int)-1;left=a(offset+1).astype(int)-1;right=a(offset+2).astype(int)-1;offset+=3
                source=ordered._predictors[stage][0].nodes
                np.testing.assert_array_equal(left,np.where(source['is_leaf'],-1,source['left'].astype(int)))
                np.testing.assert_array_equal(right,np.where(source['is_leaf'],-1,source['right'].astype(int)))
                np.testing.assert_array_equal(features[left>=0],source['feature_idx'][left>=0]);checks+=3
            literal_error=float(np.max(abs(a(5)-literal.predict(q)),initial=0))
            if literal_error>3e-10:
                gaps.append(dict(seed=seed,max_features=fraction,max_absolute_prediction_difference=literal_error))
            fixtures+=1
    assert gaps,'the ordering diagnostic must actually exercise the documented literal-reference gap'
    report=dict(verification_complete=True,sklearn=sklearn.__version__,fixtures=fixtures,
                adapted_reference_comparison_groups=checks,max_adapted_reference_absolute_error=maximum,
                reference_adaptation='TreeGrower._compute_interactions allowed feature arrays sorted ascending',
                literal_sklearn_parity=False,known_literal_sklearn_gaps=gaps,
                native_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{checks} adapted-reference groups / {fixtures} high-index fixtures; {len(gaps)} literal sklearn seed-order gaps')
if __name__=='__main__':main()
