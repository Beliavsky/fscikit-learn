"""CSR one-class input guards and bounded-memory fitting/streaming/query checks."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDOneClassSVM
from check_minibatch_sparse_memory import peak_memory
GUARDS=['unallocated','pointer','column','nan','empty','zero_width','weight_count','weight_inf','weight_nan',
    'initial_shape','partial_width','query_width','query_unfitted','average_change']

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable);guards=[]
    for mode in GUARDS:
        run=subprocess.run([str(args.executable),mode],capture_output=True,text=True);message=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in message,(mode,message)
        assert 'Fortran runtime error' not in message and 'SIGFPE' not in message,(mode,message)
        guards.append(dict(mode=mode,passed=True))
    accepted=subprocess.run([str(args.executable),'weight_negative'],capture_output=True,text=True)
    assert accepted.returncode==0 and 'Signed one-class weights: PASS' in accepted.stdout,(accepted.stdout,accepted.stderr)
    source=SGDOneClassSVM(learning_rate='constant',eta0=.1,nu=.5,max_iter=1,tol=None,shuffle=False)
    source.fit(csr_matrix([[1.]]),sample_weight=[-1.])
    first=[*source.coef_,*source.offset_,source.t_]
    np.testing.assert_allclose(first,[-.1,.0015,2.],atol=1e-14,rtol=0)
    source.partial_fit(np.ones((1,1)),sample_weight=[-1.])
    second=[*source.coef_,*source.offset_,source.t_]
    np.testing.assert_allclose(second,[-.1975,.1515,3.],atol=1e-14,rtol=0)
    process=subprocess.Popen([str(args.executable),'memory'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate();peak=peak_memory(process)
    assert process.returncode==0 and 'Large CSR SGDOneClassSVM memory case: PASS' in stdout,(stdout,stderr)
    assert 0<peak<128*1024**2,peak
    assert before==sha(args.executable)
    result=dict(passed=True,guards=guards,acceptance_checks=1,source_trace=[first,second],peak_working_set_bytes=peak,limit_bytes=128*1024**2,
        dense_design_bytes=384*200000*8,executable_sha256=before)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print(len(guards),'guards; peak memory',peak,'bytes PASS')

if __name__=='__main__':main()
