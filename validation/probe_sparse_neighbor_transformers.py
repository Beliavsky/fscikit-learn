"""Inspect sklearn graph transformer CSR features, identity and neighbor counts."""
import argparse,hashlib,itertools,json,os,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsTransformer,RadiusNeighborsTransformer
from compare_sparse_neighbors import sparse


def storage(x):return [a.copy() for a in [x.data,x.indices,x.indptr]]
def unchanged(x,saved):return all(np.array_equal(a,b) for a,b in zip(storage(x),saved))
def graph_record(g):
    return dict(shape=list(g.shape),nnz=g.nnz,indptr=g.indptr.tolist(),indices=g.indices.tolist(),data=g.data.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();assert sklearn.__version__=='1.6.1'
    features=np.array([[0.,0.,1.],[1.,0.,0.],[0.,2.,0.],[1.,1.,0.],[0.,0.,1.],[3.,0.,2.],[0.,0.,0.]])
    queries=np.array([[0.,0.,1.],[1.,1.,1.],[0.,0.,0.]])
    records=[]
    for family,metric,mode,layout,boundary in itertools.product(['knn','radius'],
            ['euclidean','l2','manhattan','cosine','precomputed'],['distance','connectivity'],[1,2],[False,True]):
        x=features;q=queries
        if metric=='precomputed':
            x=np.linalg.norm(features[:,None]-features[None,:],axis=2)
            q=np.linalg.norm(queries[:,None]-features[None,:],axis=2)
        train=sparse(x,layout);saved=storage(train)
        options=dict(metric=metric,mode=mode,algorithm='brute')
        model=(KNeighborsTransformer(n_neighbors=len(x) if boundary else 2,**options) if family=='knn'
               else RadiusNeighborsTransformer(radius=0. if boundary else 1.2,**options))
        row=dict(family=family,metric=metric,mode=mode,layout=layout,boundary=boundary,queries=[])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(train)
            assert model._fit_method=='brute'
            row.update(n_features=int(model.n_features_in_),n_samples=int(model.n_samples_fit_),
                       feature_names=model.get_feature_names_out().tolist(),fit_preserves_storage=unchanged(train,saved))
            for kind in ['self','dense','csr','raw','zero','fit_transform']:
                query=(None if kind=='self' else q.copy() if kind=='dense' else sparse(q,1 if kind=='csr' else 2)
                       if kind in ['csr','raw'] else csr_matrix((1,x.shape[1])))
                result=dict(kind=kind)
                try:
                    graph=model.fit_transform(train) if kind=='fit_transform' else model.transform(query)
                    result.update(graph_record(graph))
                except (ValueError,TypeError) as error:
                    result.update(error=type(error).__name__,message=str(error))
                result.update(caller_storage_unchanged=unchanged(train,saved),
                              fitted_nnz=model._fit_X.nnz,fitted_canonical=bool(model._fit_X.has_canonical_format))
                row['queries'].append(result)
            row['warnings']=[str(item.message) for item in caught]
        records.append(row)
    queries=[q for row in records for q in row['queries']]
    report=dict(verification_complete=True,sklearn=sklearn.__version__,fits=len(records),queries=len(queries),
                source_rejections=sum('error' in q for q in queries),records=records,
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('CSR graph transformer Source probe:',report['fits'],'fits;',report['queries'],'queries;',report['source_rejections'],'query rejections')


if __name__=='__main__':main()
