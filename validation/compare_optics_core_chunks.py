"""Direct CSR OPTICS graph, Xi/DBSCAN extraction and conditional Source failures."""
import argparse,hashlib,importlib,itertools,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
import numpy as np,scipy,sklearn
from sklearn.cluster import OPTICS,compute_optics_graph
from sklearn.metrics import pairwise_distances
from compare_sparse_neighbors import sparse
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

from compare_sparse_optics import fixtures as retained_fixtures,request as retained_request
from sklearn.cluster._optics import get_chunk_n_rows
from scipy.sparse import csr_matrix


def variants():
    for x,o,cfg in retained_fixtures():
        if cfg['metric'] not in ['euclidean','manhattan','cosine','precomputed'] or cfg['case'] not in [0,1,2,3,4]:continue
        layouts=[(x,cfg)]
        if cfg['layout']==2 and cfg['metric']!='precomputed':
            ptr=[0];cols=[];data=[]
            for row in range(x.shape[0]):
                if row not in [2,3]:
                    lo,hi=x.indptr[row:row+2];cols.extend(x.indices[lo:hi]);data.extend(x.data[lo:hi])
                ptr.append(len(cols))
            y=csr_matrix((data,cols,ptr),shape=x.shape)
            layouts.append((y,dict(cfg,layout=4)))
        for matrix,config in layouts:
            yield matrix,dict(o),dict(config)
            if cfg['case']==0:
                yield matrix,dict(o,ms=x.shape[0],max_eps=0.),dict(config,case=13)
                yield matrix,dict(o,fraction=1.,operation=3,method='dbscan',max_eps=0.,eps=0.),dict(config,case=14)


def fixtures():
    for x,o,cfg in variants():
        k=max(2,int(o['fraction']*x.shape[0])) if o['fraction']>=0 else o['ms']
        budgets=[('zero',0.),('two_rows',32.*k/1048576.),('full',1024.)]
        if cfg==dict(seed=0,p=2,metric='euclidean',case=0,layout=1):
            for rows in [1,2,3,5,23,24]:
                center=16.*k*rows/1048576.
                budgets.extend([(f'row_{rows}_below',float(np.nextafter(center,0.))),
                                (f'row_{rows}_exact',center),(f'row_{rows}_above',float(np.nextafter(center,np.inf)))])
            budgets.append(('negative',-.25))
        for tag,memory in budgets:
            yield x,dict(o,memory=memory),dict(cfg,budget=tag,working_memory=memory)


def request(x,o):
    rows=retained_request(x,o).splitlines();rows[1]+=' '+format(o['memory'],'.17g')
    return '\n'.join(rows)+'\n'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    digest=sha(args.executable);sources={}
    for name in ['sklearn.cluster._optics','sklearn.utils._chunking','sklearn.neighbors._base','sklearn.utils.sparsefuncs_fast','sklearn.metrics._dist_metrics','sklearn.metrics.pairwise','sklearn.metrics._pairwise_distances_reduction._argkmin','sklearn.metrics._pairwise_distances_reduction._radius_neighbors','numpy._core._multiarray_umath','scipy.sparse._csr','scipy.sparse._sparsetools']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    inputs={str(Path(__file__).parent/p):sha(Path(__file__).parent/p) for p in ['compare_optics_core_chunks.py','compare_sparse_optics.py','compare_sparse_neighbors.py','compare_sparse_multioutput.py']}
    texts=[];expected=[];inventory=[];rejected=[]
    original_memory=sklearn.get_config()['working_memory']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for x,o,cfg in fixtures():
            sklearn.set_config(working_memory=o['memory'])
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
            rows=get_chunk_n_rows(row_bytes=16*ms,max_n_rows=x.shape[0],working_memory=o['memory'])
            extra['chunks']=[rows,(x.shape[0]+rows-1)//rows,int(o['memory']*1048576<16*ms)]
            expected.append(dict(ordering=order+1,predecessor=np.where(pred<0,-1,pred+1),core=core,reachability=reach,meta=meta,**extra));inventory.append(cfg);texts.append(text)
        sklearn.set_config(working_memory=original_memory)
        print('Prepared batched OPTICS reference fixtures',len(inventory),'rejections',len(rejected),flush=True)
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
    print(len(inventory),'batched OPTICS fixtures;',groups,'groups;',len(rejections),'paired rejections PASS')
if __name__=='__main__':main()
