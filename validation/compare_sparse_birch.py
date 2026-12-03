"""CSR BIRCH row insertion, mixed streaming, duplicate storage and query reference checks."""
import argparse,hashlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import scipy,sklearn
from sklearn.cluster import Birch
from scipy.optimize import linear_sum_assignment
from compare_sparse_neighbors import sparse
from compare_birch import canonical
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixtures():
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        rng=np.random.default_rng(seed);x=rng.normal(scale=.24,size=(39,p))+np.repeat([-2.,0.,3.],13)[:,None]
        rng.shuffle(x);x[rng.random(x.shape)<.3]=0;x[1]=x[0]
        for case in range(17):
            data=x.copy();options=dict(threshold=.18,branching_factor=3,n_clusters=None,compute_labels=True)
            operation=1;batch=7;global_=-1;training=1;refit=0
            if case==1:options.update(threshold=.04,branching_factor=2)
            if case==2:options['branching_factor']=50
            if case==3:options['n_clusters']=3
            if case==4:options.update(threshold=100,n_clusters=8)
            if case==5:options['compute_labels']=False
            if case==6:operation=2
            if case==7:operation=3
            if case==8:operation=4
            if case==9:operation=4;training=2
            if case==10:operation=4;options['n_clusters']=4;global_=2
            if case==11:operation=5
            if case==12:data[:]=2;options['n_clusters']=3
            if case==13:data+=100
            if case==14:refit=1
            if case==15:operation=4;batch=1;options['branching_factor']=2
            if case==16:refit=2;options["compute_labels"]=False
            for layout,query in itertools.product([1,2,3],[0,1]):
                cfg=dict(seed=seed,p=p,case=case,layout=layout,query=query,training=training,operation=operation,batch=batch,global_=global_,refit=refit)
                yield sparse(data,layout),sparse(data[:9]+.137,layout),options,cfg


def request(x,q,options,cfg):
    rows=[' '.join(map(str,[*x.shape,q.shape[0],x.nnz,q.nnz,cfg['training'],cfg['query'],cfg['operation'],cfg['batch'],cfg['global_'],int(options['compute_labels']),cfg['refit']])),
          ' '.join(map(str,[options['threshold'],options['branching_factor'],options['n_clusters'] or 0]))]
    for a in [x,q]:rows.extend([' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),' '.join(format(float(v),'.17g') for v in a.data)])
    return '\n'.join(rows)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);inputs={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_birch.py','compare_birch.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    sources={}
    for module in ['sklearn.cluster._birch','sklearn.metrics.pairwise','sklearn.metrics._pairwise_distances_reduction._argkmin','scipy.sparse._csr','scipy.sparse._sparsetools']:
        import importlib
        m=importlib.import_module(module);sources[m.__file__]=sha(m.__file__)
    requests=[];expected=[];inventory=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for x,q,options,cfg in fixtures():
            model=Birch(**options);extra={}
            if cfg['refit']:
                if cfg['refit']==2:model.compute_labels=True
                model.fit(x.toarray()+20);model.compute_labels=options['compute_labels']
            if cfg['operation']>=4:
                for step,i in enumerate(range(0,x.shape[0],cfg['batch']),1):
                    part=x[i:i+cfg['batch']]
                    if cfg['operation']==5:model.compute_labels=step==1
                    if cfg['training']==2 and step%2==0:part=part.toarray()
                    model.partial_fit(part)
            elif cfg['operation']==2:extra['fit_predict']=model.fit_predict(x)
            elif cfg['operation']==3:extra['fit_transform']=model.fit_transform(x)
            else:model.fit(x)
            if cfg['global_']>=0:model.n_clusters=cfg['global_'] or None;model.partial_fit()
            query=q.toarray() if cfg['query']==0 else q
            want=dict(centers=model.subcluster_centers_,sub_labels=model.subcluster_labels_,predict=model.predict(query),transform=model.transform(query),train_predict=model.predict(x),meta=[x.shape[0],x.shape[1],int(model.n_clusters is not None and len(model.subcluster_centers_)<model.n_clusters)],**extra)
            if hasattr(model,'labels_'):want['labels']=model.labels_
            expected.append(want);inventory.append(cfg);requests.append(request(x,q,options,cfg))
    run=subprocess.run([str(args.executable.resolve())],input=''.join(requests),text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr)
    assert run.returncode==0,(run.returncode,run.stdout[-2000:],run.stderr[-2000:])
    records=[];record={}
    for line in run.stdout.splitlines():
        if line=='END':records.append(record);record={};continue
        name,*values=line.split();assert name not in record;record[name]=np.array(values,float)
    assert not record and len(records)==len(expected)
    checks=[];alignments=[]
    for cfg,actual,want in zip(inventory,records,expected):
        assert actual.keys()==want.keys(),(cfg,actual.keys()^want.keys())
        centers=actual['centers'].reshape((-1,cfg['p']),order='F');reference=want['centers']
        assert centers.shape==reference.shape,(cfg,centers.shape,reference.shape)
        rows,columns=linear_sum_assignment(np.sum((reference[:,None]-centers[None,:])**2,axis=2))
        assert np.array_equal(rows,np.arange(len(reference)))
        assert np.array_equal(columns,np.arange(len(reference))),(cfg,'centroid order differs from Source')
        actual['centers']=centers[columns].ravel(order='F');actual['sub_labels']=actual['sub_labels'][columns]
        for field in ['transform','fit_transform']:
            if field in actual:actual[field]=actual[field].reshape((-1,len(centers)),order='F')[:,columns].ravel(order='F')
        alignments.append(columns.tolist())
        for field,value in want.items():
            got=actual[field];value=np.asarray(value).ravel(order='F')
            if field in ['sub_labels','predict','train_predict','labels','fit_predict']:
                stale=field=='labels' and (cfg['global_']>=0 or cfg['operation']==5 or cfg['refit']==2)
                got=canonical(got,got if stale else actual['sub_labels'])
                value=canonical(value,value if stale else want['sub_labels'])
                np.testing.assert_array_equal(got,value,err_msg=str((cfg,field)))
            elif field=='meta':np.testing.assert_array_equal(got,value,err_msg=str(cfg))
            else:np.testing.assert_allclose(got,value,rtol=2e-12,atol=2e-7 if 'transform' in field else 2e-12,err_msg=str((cfg,field)))
            checks.append(dict(fixture=len(alignments)-1,field=field,passed=True))
    assert sha(args.executable)==digest and all(sha(p)==d for p,d in inputs.items()) and all(sha(p)==d for p,d in sources.items())
    args.report.write_text(json.dumps(dict(verification_complete=True,fixtures=len(inventory),passed_groups=len(checks),inventory=inventory,checks=checks,centroid_permutations=alignments,inputs_sha256=inputs,source_sha256=sources,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest),indent=2)+'\n')
    print(len(inventory),'CSR Birch fixtures;',len(checks),'groups PASS')

if __name__=='__main__':main()
