"""Source averaging lifecycle traces, missing-buffer errors and wide CSR memory."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
import numpy as np
import sklearn
from sklearn.linear_model import SGDRegressor,SGDClassifier
from check_minibatch_sparse_memory import peak_memory


def oracle():
    one=np.ones((1,1));zero=np.zeros((1,1));traces={}
    def reg():return SGDRegressor(penalty=None,learning_rate='constant',eta0=.1,fit_intercept=False,max_iter=1,tol=None,average=True,shuffle=False)
    def clf():return SGDClassifier(loss='perceptron',penalty=None,learning_rate='constant',eta0=.25,max_iter=1,tol=None,average=True,shuffle=False)
    r=reg();items=[]
    for average in [1,0,1,5000,0,1]:
        r.average=average or False;r.partial_fit(one,[1.]);items.append(r.coef_.tolist())
    np.testing.assert_allclose(r.coef_,[.226585],atol=1e-14,rtol=0);traces['reg_toggle']=items
    r=reg();r.fit(one,[1.]);r.average=False;r.fit(one,[0.]);r.average=True;r.partial_fit(one,[1.])
    np.testing.assert_allclose(r.coef_,[.145],atol=1e-14,rtol=0);traces['reg_cold_retained']=r.coef_.tolist()
    r=reg();r.fit(one,[1.]);r.coef_=np.array([.5]);r.average=False;r.warm_start=True;r.fit(one,[0.]);r.average=True;r.partial_fit(one,[1.])
    np.testing.assert_allclose(r.coef_,[.145],atol=1e-14,rtol=0);traces['reg_public_detached']=r.coef_.tolist()
    c=clf();items=[]
    for average,y in zip([1,0,1,5000,0,1],[-5,7,7,7,-5,7]):
        c.average=average or False;c.partial_fit(zero,[y],classes=[-5,7]);items.append(c.intercept_.tolist())
    np.testing.assert_allclose(c.intercept_,[-1/36],atol=1e-14,rtol=0);traces['binary_toggle']=items
    c=clf();items=[]
    for average,y in zip([1,5000,0,1],[-5,7,7,7]):
        c.average=average or False;c.partial_fit(zero,[y],classes=[-5,7,21]);items.append(c.intercept_.tolist())
    c.average=False;c.fit(np.zeros((3,1)),[-5,7,21]);c.average=True;c.partial_fit(zero,[7])
    np.testing.assert_allclose(c.intercept_,[-.25,.25,-.25],atol=1e-14,rtol=0);traces['multiclass_toggle']=items
    traces['multiclass_cold_retained']=c.intercept_.tolist()
    c=clf();c.average=False;c.fit(np.zeros((2,1)),[-5,7]);c.average=True;c.warm_start=True;c.fit(np.zeros((2,1)),[-5,7])
    np.testing.assert_allclose(c.intercept_,[-.125],atol=1e-14,rtol=0);traces['class_warm_enable']=c.intercept_.tolist()
    return traces


def source_reject(mode):
    one=np.ones((1,1));zero=np.zeros((1,1))
    if mode=='class_missing_partial':
        c=SGDClassifier(average=False);c.partial_fit(zero,[-5],classes=[-5,7]);c.average=True;c.partial_fit(zero,[7])
    else:
        r=SGDRegressor(average=False,max_iter=1,tol=None)
        if mode=='reg_missing_partial':r.partial_fit(one,[1.]);r.average=True;r.partial_fit(one,[1.])
        elif mode=='reg_missing_warm':r.fit(one,[1.]);r.average=True;r.warm_start=True;r.fit(one,[1.])
        else:raise AssertionError(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable)
    with warnings.catch_warnings():warnings.simplefilter('ignore');traces=oracle()
    run=subprocess.run([str(args.executable.resolve())],capture_output=True,text=True)
    assert run.returncode==0 and 'PASS' in run.stdout,(run.stdout,run.stderr)
    guards=[]
    for mode in ['reg_missing_partial','reg_missing_warm','class_missing_partial']:
        try:
            with warnings.catch_warnings():warnings.simplefilter('ignore');source_reject(mode)
        except (ValueError,AttributeError) as error:source=str(error)
        else:raise AssertionError(('Source accepted',mode))
        run=subprocess.run([str(args.executable.resolve()),mode],capture_output=True,text=True);message=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in message and 'SIGFPE' not in message and 'Fortran runtime error' not in message,(mode,message)
        guards.append(dict(mode=mode,source=source,native=message,passed=True))
    memory={}
    for mode in ['memory_reg','memory_class']:
        process=subprocess.Popen([str(args.executable.resolve()),mode],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        stdout,stderr=process.communicate();peak=peak_memory(process)
        assert process.returncode==0 and 'Large averaging-control CSR memory case: PASS' in stdout,(mode,stdout,stderr)
        assert 0<peak<128*1024**2,(mode,peak)
        memory[mode]=dict(peak_working_set_bytes=peak,limit_bytes=128*1024**2,dense_design_bytes=256*500000*8)
    assert before==sha(args.executable);root=Path(__file__).resolve().parents[1]
    paths=[Path(__file__),root/'test/test_sgd_average_controls.f90',root/'src/sklearn_sgd.f90',
        *[Path(sklearn.__file__).parent/p for p in ['linear_model/_stochastic_gradient.py','linear_model/_sgd_fast.pyx.tp']]]
    args.report.write_text(json.dumps(dict(passed=True,source_traces=traces,guards=guards,memory=memory,executable_sha256=before,
        hashes={str(p):sha(p) for p in paths}),indent=2)+'\n')
    print(len(guards),'Source averaging-buffer guards, analytic traces and memory',memory,'PASS')


if __name__=='__main__':main()
