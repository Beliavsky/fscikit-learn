"""Source lifecycle traces, missing-buffer guards and wide CSR memory checks."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDOneClassSVM
from check_minibatch_sparse_memory import peak_memory


def model():
    return SGDOneClassSVM(learning_rate='constant',eta0=.1,nu=.5,
                         max_iter=1,tol=None,shuffle=False,average=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest=sha(args.executable);one=np.ones((1,1));traces={};guards=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m=model();trace=[]
        for average in [1,0,0,7,0,1]:
            m.average=average;m.partial_fit(one)
            trace.append([*m.coef_,*m.offset_,m.t_])
        np.testing.assert_allclose(trace,[[.1,-.05,2],[.0975,0,3],[.0950625,.05,4],
            [.0975,0,5],[.0950625,.05,6],[.09466640625,-1/30,7]],atol=1e-14,rtol=0)
        traces['toggle']=trace
        for warm in [False,True]:
            m=model();m.fit(one);m.average=False;m.warm_start=warm;m.fit(one)
            m.average=1;m.partial_fit(one)
            value=[*m.coef_,*m.offset_,m.t_]
            np.testing.assert_allclose(value,[.0975 if warm else .09875,-.025,3],atol=1e-14,rtol=0)
            traces['warm_refit' if warm else 'cold_refit']=value
        m=model();m.average=False;m.fit(one);m.average=1;m.warm_start=True;m.fit(one)
        np.testing.assert_allclose([*m.coef_,*m.offset_,m.t_],[.0975,0,2],atol=1e-14,rtol=0)
        traces['warm_enable']=[*m.coef_,*m.offset_,m.t_]
        for mode,features in [('missing_dense',one),('missing_sparse',csr_matrix(one))]:
            m=model();m.average=False;m.partial_fit(features);m.average=1
            try:
                m.partial_fit(features)
            except AttributeError as error:
                message=str(error);assert '_standard_coef' in message
            else:
                raise AssertionError('Source unexpectedly initialized missing standard buffers')
            run=subprocess.run([str(args.executable),mode],capture_output=True,text=True)
            output=run.stdout+run.stderr
            assert run.returncode and 'cannot enable averaging without initialized standard buffers' in output
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output
            guards.append(dict(mode=mode,source=message,passed=True))
    run=subprocess.run([str(args.executable),'feature_history'],capture_output=True,text=True)
    assert run.returncode and 'average-buffer feature count mismatch' in run.stdout+run.stderr
    guards.append(dict(mode='feature_history',source='native geometry guard',passed=True))
    process=subprocess.Popen([str(args.executable),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate();peak=peak_memory(process)
    assert process.returncode==0 and 'Wide CSR one-class averaging controls: PASS' in stdout,(stdout,stderr)
    assert 0<peak<128*1024**2,peak
    assert sha(args.executable)==digest
    result=dict(passed=True,source_traces=traces,guards=guards,peak_working_set_bytes=peak,
                limit_bytes=128*1024**2,dense_design_bytes=256*500000*8,executable_sha256=digest)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('Source traces and',len(guards),'guards; lifecycle peak',peak,'bytes PASS')


if __name__=='__main__':
    main()
