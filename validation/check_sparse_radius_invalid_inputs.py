"""Paired CSR radius-neighbor input rejections and intentional native diagnostics."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import RadiusNeighborsClassifier,RadiusNeighborsRegressor

GUARDS={
 'unfitted':'radius regressor is not fitted',
 'fit_regression_targets':'neighbor X and y sample counts differ',
 'fit_classification_targets':'neighbor X and y sample counts differ',
 'fit_nan':'neighbor sparse X contains NaN or infinity',
 'fit_structure':'CSR pointer endpoints are invalid',
 'fit_weights':'unknown neighbor weights',
 'fit_radius':'neighbor radius must be nonnegative',
 'fit_precomputed_shape':'precomputed neighbor fit must be square',
 'fit_metric':'unsupported sparse neighbor metric',
 'query_features':'neighbor query feature count mismatch',
 'query_nan':'neighbor sparse X contains NaN or infinity',
 'query_empty':'neighbor sparse X must be nonempty',
 'class_empty':'query has no neighbors within radius and no outlier label',
 'outlier_label_shape':'outlier label count differs from target count'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_rejection(case):
    x=csr_matrix(np.eye(2));q=csr_matrix([[30.,30.]])
    model=RadiusNeighborsRegressor(algorithm='brute')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            if case=='unfitted':model.predict(q)
            elif case=='fit_regression_targets':model.fit(x,[1.])
            elif case=='fit_classification_targets':RadiusNeighborsClassifier().fit(x,[0])
            elif case=='fit_nan':x.data[0]=np.nan;model.fit(x,[1.,2.])
            elif case=='fit_structure':
                csr_matrix((np.array([1.,1.]),np.array([0,1]),np.array([0,1,3])),shape=(2,2))
            elif case=='fit_weights':RadiusNeighborsRegressor(weights='invalid').fit(x,[1.,2.])
            elif case=='fit_radius':RadiusNeighborsRegressor(radius=-1).fit(x,[1.,2.])
            elif case=='fit_precomputed_shape':RadiusNeighborsRegressor(metric='precomputed').fit(csr_matrix(np.ones((2,3))),[1.,2.])
            elif case=='fit_metric':RadiusNeighborsRegressor(p=3).fit(x,[1.,2.])
            elif case=='class_empty':RadiusNeighborsClassifier(radius=.1).fit(x,[0,1]).predict(q)
            elif case=='outlier_label_shape':RadiusNeighborsClassifier(outlier_label=[-99,99]).fit(x,[0,1])
            else:
                model.fit(x,[1.,2.])
                if case=='query_features':model.predict(csr_matrix([[1.,2.,3.]]))
                elif case=='query_nan':q.data[0]=np.nan;model.predict(q)
                elif case=='query_empty':model.predict(csr_matrix((0,2)))
                else:raise AssertionError(case)
        except (ValueError,TypeError,AttributeError) as error:
            return dict(error=type(error).__name__,message=str(error),phase='CSR construction' if case=='fit_structure' else 'estimator API')
    raise AssertionError(('Source accepted',case))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args();executable=args.executable.resolve();digest=sha(executable)
    checks=[]
    for case,expected in GUARDS.items():
        source=source_rejection(case)
        run=subprocess.run([str(executable),case],text=True,capture_output=True)
        text=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in text and expected in text,(case,text)
        assert not any(marker in text for marker in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,text)
        checks.append(dict(case=case,expected=expected,source=source,passed=True))
    assert sha(executable)==digest
    result=dict(verification_complete=True,count=len(checks),checks=checks,sklearn=sklearn.__version__,
                executable_sha256=digest,validator_sha256=sha(__file__))
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',len(checks),'paired CSR radius input rejections')


if __name__=='__main__':main()
