"""Source Gaussian signed-moment traces and native input/range guards."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
from sklearn.naive_bayes import GaussianNB


def encoded(values):
    return [float(v) if np.isfinite(v) else 'NaN' if np.isnan(v) else '+Inf' if v>0 else '-Inf'
            for v in np.asarray(values).ravel()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(args.executable)
    traces={};guards=[];x=np.array([[0.],[2.]]);y=np.array([-4,-4])
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        model=GaussianNB().fit(x,y,sample_weight=[-1.,-1.])
        np.testing.assert_allclose(model.theta_,[[1.]],atol=1e-14,rtol=0)
        np.testing.assert_allclose(model.var_,[[1.+model.epsilon_]],atol=1e-14,rtol=0)
        assert model.class_count_[0]==-2 and model.class_prior_[0]==1
        traces['negative_fit']=encoded([*model.theta_.ravel(),*model.var_.ravel(),*model.class_prior_])
        model.partial_fit(x,y,sample_weight=[1.,1.])
        assert model.class_count_[0]==0 and np.isnan(model.theta_).all() and np.isnan(model.var_).all()
        traces['zero_merge']=encoded([*model.theta_.ravel(),*model.var_.ravel(),*model.class_prior_])
        model.partial_fit(x,y,sample_weight=[1.,1.]);assert np.isfinite(model.theta_).all() and np.isfinite(model.var_).all()
        traces['recovered']=encoded([*model.theta_.ravel(),*model.var_.ravel()])
        model=GaussianNB(var_smoothing=0).fit(x,y,sample_weight=[2.,-1.])
        np.testing.assert_array_equal(model.theta_,[[-2.]]);np.testing.assert_array_equal(model.var_,[[-8.]])
        assert np.isnan(model.predict_proba(x)).all();traces['negative_variance']=encoded(model.var_)
        model=GaussianNB(var_smoothing=0).fit([[3.]],[-4],sample_weight=[-1e-9])
        assert model.class_count_[0]==-1e-9 and model.theta_[0,0]==0;traces['tiny_skip']=encoded(model.class_count_)
        for mode in ['nan_weight','inf_weight','negative_range']:
            if mode=='negative_range':source='native finite weight range guard'
            else:
                try:GaussianNB().fit(x,y,sample_weight=[np.nan if mode=='nan_weight' else np.inf,1.])
                except ValueError as error:source='ValueError: '+str(error)
                else:raise AssertionError('Source unexpectedly accepted '+mode)
            run=subprocess.run([str(args.executable),mode],capture_output=True,text=True);output=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in output,(mode,output)
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output,(mode,output)
            guards.append(dict(mode=mode,source=source,passed=True))
    assert sha(args.executable)==digest
    result=dict(passed=True,source_traces=traces,guards=guards,executable_sha256=digest)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print('Source signed Gaussian traces and',len(guards),'guards PASS')


if __name__=='__main__':main()
