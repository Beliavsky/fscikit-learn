"""Direct CSR OPTICS graph, Xi/DBSCAN extraction and conditional Source failures."""
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,scipy,sklearn
from sklearn.cluster import OPTICS,compute_optics_graph
from sklearn.metrics import pairwise_distances
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,p in [(0,2),(7,3),(42,4),(2026,5),(314159,17)]:
        rng=np.random.default_rng(seed);a=rng.normal(scale=.24,size=(24,p))+np.repeat([-2.,0.,3.],8)[:,None]
        a[rng.random(a.shape)<.3]=0;a[1]=a[0];a[2:4]=0
        for metric,case,layout in itertools.product(['euclidean','manhattan','cosine','precomputed'],range(11),[1,2,3]):
            x=pairwise_distances(a) if metric=='precomputed' else a.copy()
            if metric=='precomputed':np.fill_diagonal(x,0)
            options=dict(ms=3,fraction=-1.,max_eps=np.inf,xi=.05,minc=0,mincf=-1.,eps=-1.,p=2.,pc=True,metric=metric,method='xi',operation=0)
            if case==1:options.update(operation=1,fraction=.2)
            if case==2:options['operation']=2
            if case==3:options.update(operation=3,method='dbscan',eps=.8)
            if case==4:options.update(operation=2,max_eps=.75,mincf=.2,pc=False,xi=.1)
            if case==5:options.update(operation=0,max_eps=0)
            if case==6:options.update(operation=2,minc=4,pc=False)
            if case==7:options.update(operation=1,fraction=0.)
            if case==8:options.update(operation=2,xi=0.)
            if case==9:options.update(operation=3,xi=1.,method="dbscan",eps=.8)
            if case==10:options.update(operation=2,xi=1.)
            yield sparse(x,layout),options,dict(seed=seed,p=p,metric=metric,case=case,layout=layout)
        for metric,power,radius,case in [('minkowski',2,np.inf,8),('minkowski',1,np.inf,9),('minkowski',2,0.,10),('sqeuclidean',2,np.inf,11),('chebyshev',2,np.inf,12)]:
            x=np.eye(24,30)
            for layout in [1,2,3]:
                options=dict(ms=3,fraction=-1.,max_eps=radius,xi=.05,minc=0,mincf=-1.,eps=-1.,p=power,pc=True,metric=metric,method='xi',operation=2)
                yield sparse(x,layout),options,dict(seed=seed,p=30,metric=metric,case=case,layout=layout)

def request(x,o):
    rows=[' '.join(map(str,[*x.shape,x.nnz,o['operation']])), ' '.join(map(str,[o['ms'],o['fraction'],o['max_eps'],o['xi'],o['minc'],o['mincf'],o['eps'],o['p'],int(o['pc'])])),o['metric']+' '+o['method']]
    rows+=[' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(float(v),'.17g') for v in x.data)]
    return '\n'.join(rows)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);sources={}
    for name in ['sklearn.cluster._optics','sklearn.neighbors._base','sklearn.utils.sparsefuncs_fast','sklearn.metrics._dist_metrics','sklearn.metrics.pairwise','sklearn.metrics._pairwise_distances_reduction._argkmin','sklearn.metrics._pairwise_distances_reduction._radius_neighbors','numpy._core._multiarray_umath','scipy.sparse._csr','scipy.sparse._sparsetools']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    inputs={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_sparse_optics.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    texts=[];expected=[];inventory=[];rejected=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for x,o,cfg in fixtures():
            text=request(x,o);k=o['fraction'] if o['operation']==1 or o['fraction']>=0 else o['ms'];extra={}
            try:
                if o['operation']<2:
                    order,core,reach,pred=compute_optics_graph(x.copy(),min_samples=k,max_eps=o['max_eps'],metric=o['metric'],p=o['p'],metric_params=None,algorithm='brute',leaf_size=30,n_jobs=1)
                    ms=max(2,int(k*x.shape[0])) if isinstance(k,float) else k
                    meta=[ms,int(np.isinf(reach).all())]
                else:
                    minc=o['mincf'] if o['mincf']>=0 else o['minc'] or None
                    model=OPTICS(min_samples=k,max_eps=o['max_eps'],metric=o['metric'],p=o['p'],cluster_method=o['method'],eps=None if o['eps']==-1 else o['eps'],xi=o['xi'],predecessor_correction=o['pc'],min_cluster_size=minc,algorithm='brute',n_jobs=1)
                    if o['operation']==3:extra['fit_predict']=model.fit_predict(x.copy())
                    else:model.fit(x.copy())
                    order,core,reach,pred=model.ordering_,model.core_distances_,model.reachability_,model.predecessor_
                    extra['labels']=model.labels_;extra['hierarchy']=model.cluster_hierarchy_+1 if o['method']=='xi' else np.empty((0,2),int)
                    ms=max(2,int(k*x.shape[0])) if isinstance(k,float) else k
                    mc=max(2,int(minc*x.shape[0])) if isinstance(minc,float) else minc or ms
                    meta=[model.n_features_in_,ms,mc]
            except (ValueError,TypeError,AttributeError,ArithmeticError) as error:
                rejected.append((text,cfg,type(error).__name__+': '+str(error)));continue
            expected.append(dict(ordering=order+1,predecessor=np.where(pred<0,-1,pred+1),core=core,reachability=reach,meta=meta,**extra));inventory.append(cfg);texts.append(text)
        print('Prepared CSR OPTICS reference fixtures',len(inventory),'rejections',len(rejected),flush=True)
    run=subprocess.run([str(args.executable.resolve())],input=''.join(texts),text=True,capture_output=True)
    args.report.with_suffix('.stderr.log').write_text(run.stderr);assert run.returncode==0,(run.returncode,run.stderr[-2000:])
    records=[];record={}
    for line in run.stdout.splitlines():
        if line=='END':records.append(record);record={};continue
        name,*values=line.split();assert name not in record;record[name]=np.array(values,float)
    assert not record and len(records)==len(expected)
    differences=[];groups=0
    for cfg,actual,want in zip(inventory,records,expected):
        assert actual.keys()==want.keys(),(cfg,actual.keys()^want.keys())
        for name,value in want.items():
            value=np.asarray(value).ravel(order='F');got=actual[name]
            same=got.shape==value.shape and (np.allclose(got,value,rtol=3e-14,atol=3e-14) if name in ['core','reachability'] else np.array_equal(got,value))
            groups+=1
            if not same:differences.append(dict(cfg,field=name,actual=got.tolist(),expected=value.tolist()))
    rejections=[]
    for text,cfg,error in rejected:
        run=subprocess.run([str(args.executable.resolve())],input=text,text=True,capture_output=True);out=run.stdout+run.stderr
        assert run.returncode and 'fscikit-learn:' in out,(cfg,error,out[-1000:])
        assert not any(s in out for s in ['SIGFPE','SIGSEGV','Fortran runtime error']),(cfg,out)
        rejections.append(dict(cfg,source_error=error,passed=True))
    assert sha(args.executable)==digest and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in inputs.items())
    args.report.write_text(json.dumps(dict(verification_complete=not differences,fixtures=len(inventory),groups=groups,inventory=inventory,differences=differences,rejections=rejections,source_sha256=sources,inputs_sha256=inputs,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,executable_sha256=digest),indent=2)+'\n')
    assert not differences,[(d['seed'],d['metric'],d['case'],d['layout'],d['field']) for d in differences[:30]]
    print(len(inventory),'CSR OPTICS fixtures;',groups,'groups;',len(rejections),'paired rejections PASS')
if __name__=='__main__':main()
