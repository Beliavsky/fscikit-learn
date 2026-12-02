"""Probe sklearn CSR radius predictions, target ranks and empty neighborhoods."""
import argparse,hashlib,itertools,json,os,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import RadiusNeighborsClassifier,RadiusNeighborsRegressor
from compare_sparse_neighbors import sparse


def storage(x):
    return [a.copy() for a in [x.data,x.indices,x.indptr]]


def unchanged(x,saved):
    return all(np.array_equal(a,b) for a,b in zip(storage(x),saved))


def plain(value):
    if isinstance(value,list):return [plain(x) for x in value]
    return np.asarray(value).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args()
    assert sklearn.__version__=='1.6.1'
    features=np.array([[0.,0.,1.],[1.,0.,0.],[0.,2.,0.],[1.,1.,0.],[0.,0.,1.],[3.,0.,2.]])
    queries=np.array([[0.,0.,1.],[0.,0.,0.],[30.,30.,30.]])
    records=[]
    for family,metric,weights,layout,joint in itertools.product(['regressor','classifier'],
            ['euclidean','manhattan','cosine','precomputed'],['uniform','distance'],[1,2],[False,True]):
        x=features;q=queries
        if metric=='precomputed':
            x=np.linalg.norm(features[:,None]-features[None,:],axis=2)
            q=np.linalg.norm(queries[:,None]-features[None,:],axis=2)
        if family=='regressor':
            y=np.column_stack([features@np.array([1.,-2.,.5]),np.arange(len(x))*.3])
            outliers=[None]
        else:
            y=np.column_stack([np.array([-7,4,11])[np.arange(len(x))%3],np.array([-9,2])[np.arange(len(x))%2]])
            outliers=[None,'most_frequent','unknown']
        if not joint:y=y[:,0]
        for outlier in outliers:
            train=sparse(x,layout);saved=storage(train)
            options=dict(radius=1.2,metric=metric,weights=weights,algorithm='brute')
            if family=='classifier':
                options['outlier_label']=([-99,99] if joint else -99) if outlier=='unknown' else outlier
            model=(RadiusNeighborsRegressor if family=='regressor' else RadiusNeighborsClassifier)(**options)
            row=dict(family=family,metric=metric,weights=weights,layout=layout,joint=joint,outlier=outlier,queries=[])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');model.fit(train,y)
                assert model._fit_method=='brute'
                row.update(fit_method=model._fit_method,n_features=int(model.n_features_in_),
                           outputs_2d=getattr(model,'outputs_2d_',None),fit_preserves_storage=unchanged(train,saved))
                if family=='classifier':
                    row['classes']=plain(model.classes_);row['outlier_label']=plain(model.outlier_label_)
                for radius,kind in itertools.product([0.,1.2,np.inf],['self','dense','csr','raw']):
                    model.radius=radius
                    query=None if kind=='self' else q.copy() if kind=='dense' else sparse(q,1 if kind=='csr' else 2)
                    result=dict(radius=str(radius),kind=kind)
                    try:
                        result['prediction']=plain(model.predict(query))
                        if family=='classifier':result['probabilities']=plain(model.predict_proba(query))
                    except (ValueError,TypeError) as error:
                        result.update(error=type(error).__name__,message=str(error))
                    result.update(training_canonical=bool(model._fit_X.has_canonical_format),
                                  caller_storage_unchanged=unchanged(train,saved))
                    row['queries'].append(result)
                row['warnings']=[str(item.message) for item in caught]
            records.append(row)
    queries=[q for row in records for q in row['queries']]
    report=dict(verification_complete=True,sklearn=sklearn.__version__,fits=len(records),
                queries=len(queries),source_rejections=sum('error' in q for q in queries),
                empty_nan_regression=sum(row['family']=='regressor' and 'NaN' in str(row['warnings']) for row in records),
                records=records,probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('CSR radius Source probe:',report['fits'],'fits;',report['queries'],'queries;',report['source_rejections'],'query rejections')


if __name__=='__main__':main()
