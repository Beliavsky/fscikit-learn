"""CSR graph transformer rejections and explicit native training-storage validation."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsTransformer,RadiusNeighborsTransformer
GUARDS={
 'unfitted':'neighbor transformer is not fitted',
 'fit_nan':'neighbor sparse X contains NaN or infinity',
 'fit_empty':'neighbor sparse X must be nonempty',
 'fit_no_features':'neighbor sparse X must be nonempty',
 'fit_structure':'CSR pointer endpoints are invalid',
 'fit_mode':'invalid neighbor graph mode',
 'fit_metric':'unsupported neighbor graph metric',
 'fit_sparse_metric':'unsupported sparse neighbor metric',
 'fit_k':'invalid graph n_neighbors',
 'fit_p':'neighbor graph p must be at least one',
 'fit_radius':'radius must be nonnegative',
 'fit_precomp_shape':'precomputed CSR fit matrix must be nonempty and square',
 'query_features':'neighbor query feature count mismatch',
 'query_nan':'neighbor sparse X contains NaN or infinity',
 'query_empty':'neighbor sparse X must be nonempty',
 'query_k':'n_neighbors exceeds training size',
 'self_k':'self query requires fewer neighbors than training samples',
 'identity_storage':'self_query requires training shape'}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_error(case):
    if case=='identity_storage':return None
    x=csr_matrix(np.eye(3));q=csr_matrix([[2.,2.,2.]])
    model=KNeighborsTransformer(n_neighbors=1,algorithm='brute')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            if case=='unfitted':model.transform(q)
            elif case=='fit_nan':x.data[0]=np.nan;model.fit(x)
            elif case=='fit_empty':model.fit(csr_matrix((0,3)))
            elif case=='fit_no_features':model.fit(csr_matrix((3,0)))
            elif case=='fit_structure':csr_matrix((np.ones(3),np.arange(3),np.array([0,1,2,4])),shape=(3,3))
            elif case=='fit_mode':KNeighborsTransformer(mode='invalid').fit(x)
            elif case=='fit_metric':KNeighborsTransformer(metric='invalid').fit(x)
            elif case=='fit_sparse_metric':KNeighborsTransformer(p=3).fit(x)
            elif case=='fit_k':KNeighborsTransformer(n_neighbors=0).fit(x)
            elif case=='fit_p':KNeighborsTransformer(p=0).fit(x)
            elif case=='fit_radius':RadiusNeighborsTransformer(radius=-1).fit(x)
            elif case=='fit_precomp_shape':KNeighborsTransformer(metric='precomputed').fit(csr_matrix(np.ones((3,4))))
            else:
                model.fit(x)
                if case=='query_features':model.transform(csr_matrix([[1.,2.]]))
                elif case=='query_nan':q.data[0]=np.nan;model.transform(q)
                elif case=='query_empty':model.transform(csr_matrix((0,3)))
                elif case=='query_k':model.n_neighbors=3;model.transform(q)
                elif case=='self_k':model.mode='connectivity';model.n_neighbors=3;model.transform(None)
                else:raise AssertionError(case)
        except (ValueError,TypeError,AttributeError) as error:
            return dict(error=type(error).__name__,message=str(error),phase='CSR construction' if case=='fit_structure' else 'estimator API')
    raise AssertionError(('Source accepted',case))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();exe=args.executable.resolve();digest=sha(exe);checks=[]
    for case,expected in GUARDS.items():
        source=source_error(case);run=subprocess.run([str(exe),case],text=True,capture_output=True)
        text=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in text and expected in text,(case,text)
        assert not any(marker in text for marker in ['SIGFPE','SIGSEGV','Fortran runtime error']),(case,text)
        checks.append(dict(case=case,expected=expected,source=source,passed=True,
            native_contract='explicit owned-training-storage assertion' if source is None else None))
    assert sha(exe)==digest
    report=dict(verification_complete=True,count=len(checks),source_rejections=17,native_contracts=1,
                checks=checks,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__))
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS 17 paired transformer rejections and one native identity contract')


if __name__=='__main__':main()
