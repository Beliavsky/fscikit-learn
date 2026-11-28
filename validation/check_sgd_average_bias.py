"""Source intercept-buffer traces and wide CSR averaged classifier memory."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import SGDClassifier
from check_minibatch_sparse_memory import peak_memory


def oracle():
    traces={};zero=np.zeros((1,1))
    def model():return SGDClassifier(loss='perceptron',penalty=None,learning_rate='constant',eta0=.25,
        average=True,shuffle=False,tol=None,max_iter=1)
    for classes in [[-5,7],[-5,7,21]]:
        c=model();items=[]
        for y in [-5,7,7]:
            c.partial_fit(zero,[y],classes=classes)
            items.append(dict(published=c.intercept_.tolist(),standard=c._standard_intercept.tolist(),average=c._average_intercept.tolist()))
        expected=[1/12] if len(classes)==2 else [0.,0.,-.25]
        np.testing.assert_allclose(c.intercept_,expected,atol=1e-14,rtol=0)
        traces['binary' if len(classes)==2 else 'multiclass']=items
    c=model();c.fit(np.zeros((2,1)),[-5,7],intercept_init=np.array([.5]));c.partial_fit(zero,[7])
    np.testing.assert_allclose(c.intercept_,[1/3],atol=1e-14,rtol=0);traces['initialized_full_partial']=c.intercept_.tolist()
    c=model();c.partial_fit(sp.csr_matrix(zero),[-5],classes=[-5,7]);c.partial_fit(zero,[7])
    np.testing.assert_allclose(c.intercept_,[.12375],atol=1e-14,rtol=0);traces['csr_dense']=c.intercept_.tolist()
    return traces


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable)
    with warnings.catch_warnings():warnings.simplefilter('ignore');traces=oracle()
    native=subprocess.run([str(args.executable.resolve())],capture_output=True,text=True)
    assert native.returncode==0 and 'PASS' in native.stdout,(native.stdout,native.stderr)
    process=subprocess.Popen([str(args.executable.resolve()),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate();peak=peak_memory(process)
    assert process.returncode==0 and 'Large averaged-intercept CSR memory case: PASS' in stdout,(stdout,stderr)
    assert 0<peak<128*1024**2,peak;assert before==sha(args.executable)
    root=Path(__file__).resolve().parents[1]
    paths=[Path(__file__),root/'test/test_sgd_average_bias.f90',root/'src/sklearn_sgd.f90',
        *[Path(sklearn.__file__).parent/p for p in ['linear_model/_stochastic_gradient.py','linear_model/_sgd_fast.pyx.tp']]]
    args.report.write_text(json.dumps(dict(passed=True,source_traces=traces,peak_working_set_bytes=peak,
        limit_bytes=128*1024**2,dense_design_bytes=256*500000*8,executable_sha256=before,
        hashes={str(p):sha(p) for p in paths}),indent=2)+'\n')
    print('Source averaged-bias traces and',peak,'byte CSR memory peak PASS')


if __name__=='__main__':main()
