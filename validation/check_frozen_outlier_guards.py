"""Frozen outlier fitted/method/storage and pairwise-CV failures vs sklearn."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import LocalOutlierFactor
from sklearn.frozen import FrozenEstimator
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import compare_frozen_outliers as ref


def model(family,pre=False):
    if family==1:return IsolationForest(n_estimators=3,random_state=42)
    if family==2:return SGDOneClassSVM(max_iter=8,tol=None,random_state=42)
    if family==3:return OneClassSVM(kernel='precomputed' if pre else 'rbf')
    if family==4:return EllipticEnvelope(random_state=42)
    return LocalOutlierFactor(n_neighbors=5,novelty=family==5)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--reference-executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(p):sha(p) for p in [a.executable,a.reference_executable]};records=[]
    z=np.arange(1,37,dtype=float);x=np.column_stack([np.sin(z),np.cos(.3*z),np.sin(.7*z)]);q=x[:7];y=2*(np.arange(7)%2)-1
    modes=[('unfitted',f) for f in range(1,7)]+[('fit_predict',f) for f in range(1,7)]+[('default',f) for f in [1,2,3,5,6]]+[('class_metadata',1),('training_predict',6),('training_samples',6),('training_decision',6)]+[('sparse_query',f) for f in [3,4,5]]+[('precomputed_cv',3),('training_scorer',6),('rebound_pipeline',1)]
    for index,(mode,family) in enumerate(modes):
        payload=None;e=model(family);view=FrozenEstimator(e)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                if mode=='unfitted':view.fit(None,None)
                elif mode in ['precomputed_cv','training_scorer']:
                    c=dict(family=2 if mode=='precomputed_cv' else 5,topology=1,storage=0,job=1,scorer=0,seed=42,pre=int(mode=='precomputed_cv'))
                    _,data=ref.reference(c);lines=data.splitlines();header=lines[0].split();header[6]='1';payload=' '.join(header)+'\n'+'\n'.join(lines[1:])+'\n'
                    p=int(header[1]);features=np.asarray([[float(v) for v in line.split()] for line in lines[1:49]])
                    e=model(family,mode=='precomputed_cv');e.fit(features);owner=Pipeline([('frozen',FrozenEstimator(e))])
                    GridSearchCV(owner,{},cv=3,scoring='roc_auc',error_score='raise').fit(features,2*(np.arange(48)%2)-1)
                else:
                    e.fit(x)
                    if mode=='rebound_pipeline':
                        owner=Pipeline([('frozen',view)]).fit(x)
                        owner.set_params(frozen__estimator=IsolationForest(n_estimators=3,random_state=42));owner.fit(x)
                    elif mode=='fit_predict':Pipeline([('frozen',view)]).fit_predict(x)
                    elif mode=='default':view.score(q,y)
                    elif mode=='class_metadata':view.classes_
                    elif mode=='training_predict':view.predict(q)
                    elif mode=='training_samples':view.score_samples(q)
                    elif mode=='training_decision':view.decision_function(q)
                    else:view.score_samples(csr_matrix(q))
            except (ValueError,TypeError,AttributeError) as err:source=dict(type=type(err).__name__,message=str(err))
            else:raise AssertionError('Expected Source rejection: '+str((mode,family)))
        if payload is None:run=subprocess.run([str(a.executable),mode,str(family)],capture_output=True,text=True)
        else:
            inp=a.report.with_suffix('.'+mode+'.in');out=a.report.with_suffix('.'+mode+'.out');assert not inp.exists() and not out.exists();inp.write_text(payload)
            run=subprocess.run([str(a.reference_executable),str(inp),str(out)],capture_output=True,text=True)
        message=run.stdout+run.stderr
        passed=run.returncode!=0 and 'fscikit-learn:' in message and not any(v in message for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        if mode=='training_scorer':passed=passed and 'none of the requested response methods' in message
        if mode=='precomputed_cv':passed=passed and ('feature' in message.lower() or 'column' in message.lower() or 'fscikit-learn: X and y sample counts differ' in message)
        records.append(dict(mode=mode,family=family,source_error=source,returncode=run.returncode,native_message=message,passed=passed))
    assert all(sha(p)==h for p,h in frozen.items())
    passed=all(r['passed'] for r in records)
    a.report.write_text(json.dumps(dict(passed=passed,records=records,binaries=frozen,validator_sha256=sha(__file__)),indent=2)+'\n');print(len(records),'frozen outlier guards:',passed,flush=True);assert passed


if __name__=='__main__':main()
