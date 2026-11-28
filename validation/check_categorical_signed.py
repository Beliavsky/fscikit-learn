"""Source signed category traces, finite weight/range guards and wide tables."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
from sklearn.naive_bayes import CategoricalNB
from check_minibatch_sparse_memory import peak_memory


def encoded(values):
    return [float(v) if np.isfinite(v) else 'NaN' if np.isnan(v) else '+Inf' if v>0 else '-Inf'
            for v in np.asarray(values).ravel()]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable)
    x=np.array([[0],[1],[0],[1]]);y=np.array([-2,-2,7,7]);traces={};guards=[]
    with warnings.catch_warnings(),np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        m=CategoricalNB().fit(x,y,sample_weight=[1.,-.5,1.,-.5])
        np.testing.assert_array_equal(m.class_count_,[.5,.5]);np.testing.assert_array_equal(m.category_count_[0],[[1.,-.5],[1.,-.5]])
        traces['counts']=encoded(m.category_count_[0])
        m.partial_fit([[0],[1]],[-2,-2],sample_weight=[-1.,.5])
        np.testing.assert_array_equal(m.category_count_[0][0],[0.,0.]);traces['retracted']=encoded(m.class_count_)
        m=CategoricalNB(alpha=0,fit_prior=False).fit([[0],[1]],[-2,-2],sample_weight=[1.,-1.])
        assert np.isposinf(m.feature_log_prob_[0][0,0]) and np.isnan(m.feature_log_prob_[0][0,1])
        assert np.all(np.isnan(m.predict_proba([[0],[1]])))
        traces['zero_logs']=encoded(m.feature_log_prob_[0])
        m=CategoricalNB().fit([[0]],[-2],sample_weight=[1e16]);m.partial_fit([[0],[0]],[-2,-2],sample_weight=[-1e16,1.])
        assert m.class_count_[0]==0 and m.category_count_[0][0,0]==0
        traces['batch_order']=encoded(m.category_count_[0])
        for mode in ['nan_weight','inf_weight','negative_range']:
            if mode=='negative_range':source='native finite mass range guard'
            else:
                try:CategoricalNB().fit(x,y,sample_weight=[np.nan if mode=='nan_weight' else np.inf,1.,1.,1.])
                except ValueError as error:source='ValueError: '+str(error)
                else:raise AssertionError('Source unexpectedly accepted '+mode)
            run=subprocess.run([str(args.executable),mode],capture_output=True,text=True);output=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in output,(mode,output)
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output,(mode,output)
            guards.append(dict(mode=mode,source=source,passed=True))
    process=subprocess.Popen([str(args.executable),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate();peak=peak_memory(process)
    assert process.returncode==0 and 'Wide signed CategoricalNB: PASS' in stdout,(stdout,stderr)
    assert 0<peak<128*1024**2,peak
    assert before==sha(args.executable)
    result=dict(passed=True,source_traces=traces,guards=guards,peak_working_set_bytes=peak,
                limit_bytes=128*1024**2,table_categories=500000,executable_sha256=before)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print('Source category traces and',len(guards),'guards; wide peak',peak,'bytes PASS')


if __name__=='__main__':main()
