"""LOF training/novelty method absence and unavailable scorer comparisons."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import compare_lof_composition as fixture


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--reference-executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p):sha(p) for p in [a.executable,a.reference_executable]};records=[]
    i=np.arange(1,37,dtype=float);x=np.column_stack([np.sin(i),np.cos(.3*i),np.sin(.7*i)]);y=2*(np.arange(36)%2)-1
    for mode in ['fit_weights','training_predict','training_samples','training_decision','novel_fit_predict','default','probability','training_scorer']:
        model=Pipeline([('scale',StandardScaler(with_mean=False)),('detector',LocalOutlierFactor(n_neighbors=5,contamination=.2))])
        payload=None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                if mode=='fit_weights':model.fit(x,detector__sample_weight=np.ones(36))
                elif mode=='training_scorer':
                    c=dict(kind=2,storage=0,method=0,setting=0,prefit=0,novel=0,job=1,scorer=0)
                    _,data=fixture.reference(c);lines=data.splitlines();header=lines[0].split();header[-1]='1';payload=' '.join(header)+'\n'+'\n'.join(lines[1:])+'\n'
                    rows=np.asarray([[float(v) for v in line.split()] for line in lines[1:49]])
                    grid={'detector__contamination':['auto',.2],'detector__leaf_size':[2,5],'detector__n_neighbors':[3,7]}
                    model.set_params(detector__contamination='auto');GridSearchCV(model,grid,cv=3,scoring='roc_auc',error_score='raise').fit(rows[:,:4],rows[:,4])
                else:
                    model.fit(x)
                    if mode=='training_predict':model.predict(x)
                    elif mode=='training_samples':model.score_samples(x)
                    elif mode=='training_decision':model.decision_function(x)
                    else:
                        model.set_params(detector__novelty=True)
                        if mode=='novel_fit_predict':model.fit_predict(x)
                        elif mode=='default':model.score(x,y)
                        else:model.predict_proba(x)
            except (TypeError,ValueError,AttributeError) as err:source=dict(type=type(err).__name__,message=str(err))
            else:raise AssertionError('Expected Source method/fit rejection: '+mode)
        if payload is None:
            run=subprocess.run([str(a.executable),mode],capture_output=True,text=True)
        else:
            inp=a.report.with_suffix('.scorer.in');out=a.report.with_suffix('.scorer.out');assert not inp.exists() and not out.exists();inp.write_text(payload)
            run=subprocess.run([str(a.reference_executable),str(inp),str(out)],capture_output=True,text=True)
            # The final workflow owns and removes these files after verification.
        output=run.stdout+run.stderr
        passed=run.returncode!=0 and 'fscikit-learn:' in output and not any(v in output for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        if mode=='training_scorer':passed=passed and 'none of the requested response methods' in output
        records.append(dict(mode=mode,source_error=source,native_returncode=run.returncode,native_message=output,passed=passed))
    assert all(sha(p)==h for p,h in frozen.items())
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,binaries=frozen,validator_sha256=sha(__file__)),indent=2)+'\n');print('LOF mode/method guards:',passed,flush=True);assert passed


if __name__=='__main__':main()
