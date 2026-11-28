"""Source scoring traces and rejection checks for Gaussian/Categorical NB."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
from sklearn.naive_bayes import GaussianNB,CategoricalNB


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();before=sha(args.executable)
    x=np.array([[0.],[0.],[1.],[2.],[3.],[3.]]);y=np.array([-4,-4,-4,7,7,7])
    q=np.array([[0.],[0.],[3.],[3.]]);truth=np.array([-4,7,7,-4]);guards=[];traces={}
    for prefix,cls in [('gaussian',GaussianNB),('categorical',CategoricalNB)]:
        model=cls().fit(x,y)
        values=[model.score(q,truth),model.score(q,truth,sample_weight=[1.,2.,3.,4.]),
                model.score(q,truth,sample_weight=[2.,-1.,2.,-1.])]
        np.testing.assert_allclose(values,[.5,.4,2.],atol=1e-14,rtol=0);traces[prefix]=values
        modes=['zero','size']
        for suffix in modes:
            w=[1.,-1.,1.,-1.] if suffix=='zero' else [1.,1.,1.] if suffix=='size' else [np.nan if suffix=='nan' else np.inf,1.,1.,1.]
            try:model.score(q,truth,sample_weight=w)
            except (ValueError,ZeroDivisionError) as error:source=type(error).__name__+': '+str(error)
            else:raise AssertionError('Source unexpectedly accepted '+suffix)
            mode=prefix+'_'+suffix;run=subprocess.run([str(args.executable),mode],capture_output=True,text=True)
            output=run.stdout+run.stderr
            assert run.returncode and 'fscikit-learn:' in output,(mode,output)
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output,(mode,output)
            guards.append(dict(mode=mode,source=source,passed=True))
    for mode in ['gaussian_nan','categorical_inf']:
        run=subprocess.run([str(args.executable),mode],capture_output=True,text=True)
        assert run.returncode==0 and 'Nonfinite NB score weights: PASS' in run.stdout,(mode,run.stdout,run.stderr)
    assert before==sha(args.executable)
    result=dict(passed=True,source_traces=traces,guards=guards,nonfinite_acceptance_checks=2,executable_sha256=before)
    args.report.write_text(json.dumps(result,indent=2)+'\n');print('Source score traces and',len(guards),'guards PASS')


if __name__=='__main__':main()
