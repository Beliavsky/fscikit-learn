"""Signed discrete NB Source traces, input guards and bounded CSR memory."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB,BernoulliNB,ComplementNB
from check_minibatch_sparse_memory import peak_memory


def encoded(values):
    return [float(v) if np.isfinite(v) else 'NaN' if np.isnan(v) else '+Inf' if v>0 else '-Inf'
            for v in np.asarray(values).ravel()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    before=sha(args.executable);x=np.array([[2.,0.],[0.,2.],[1.,1.],[3.,1.]])
    y=np.array([-2,-2,7,7]);w=np.array([2.,-.25,2.,-.25]);traces={};guards=[]
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        model=MultinomialNB().fit(x,y,sample_weight=w)
        np.testing.assert_array_equal(model.class_count_,[1.75,1.75])
        np.testing.assert_array_equal(model.feature_count_,[[4.,-.5],[1.25,1.75]])
        np.testing.assert_allclose(model.feature_log_prob_[0],np.log(np.array([5.,.5])/5.5),atol=1e-14,rtol=0)
        traces['finite_counts']=encoded(model.feature_count_)
        traces['finite_score']=encoded([model.score(x,y,sample_weight=w)])
        model=MultinomialNB(alpha=0).fit(np.eye(2),[-2,-2],sample_weight=[1.,-1.])
        assert np.isposinf(model.feature_log_prob_[0,0]) and np.isnan(model.feature_log_prob_[0,1])
        assert np.isnan(model.class_log_prior_[0])
        traces['zero_total_logs']=encoded(model.feature_log_prob_)
        model=ComplementNB(norm=True).fit(x,y,sample_weight=[2.,-1.,1.,-1.])
        assert np.all(np.isnan(model.feature_log_prob_[0]))
        traces['complement_normalization']=encoded(model.feature_log_prob_)
        model=BernoulliNB().fit(csr_matrix(x),y,sample_weight=-np.abs(w))
        assert np.all(np.isnan(model.class_log_prior_))
        traces['negative_prior']=encoded(model.class_log_prior_)
        for mode in ['nan_weight','inf_weight','score_zero','negative_product']:
            if mode=='negative_product':
                source='native finite count safety guard'
            else:
                try:
                    model=MultinomialNB()
                    if mode=='score_zero':model.fit(x,y).score(x,y,sample_weight=[1.,-1.,1.,-1.])
                    else:model.fit(x,y,sample_weight=[np.nan if mode=='nan_weight' else np.inf,1.,1.,1.])
                except (ValueError,ZeroDivisionError) as error:
                    source=type(error).__name__+': '+str(error)
                else:raise AssertionError('Source guard unexpectedly accepted '+mode)
            run=subprocess.run([str(args.executable),mode],capture_output=True,text=True)
            output=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in output,(mode,output)
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output,(mode,output)
            guards.append(dict(mode=mode,source=source,passed=True))
    process=subprocess.Popen([str(args.executable),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate();peak=peak_memory(process)
    assert process.returncode==0 and 'Wide CSR signed discrete NB: PASS' in stdout,(stdout,stderr)
    assert 0<peak<128*1024**2,peak
    assert before==sha(args.executable)
    report=dict(passed=True,source_traces=traces,guards=guards,peak_working_set_bytes=peak,
                limit_bytes=128*1024**2,dense_design_bytes=256*500000*8,executable_sha256=before)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(len(guards),'guards and Source traces; wide signed NB peak',peak,'bytes PASS')


if __name__=='__main__':main()
