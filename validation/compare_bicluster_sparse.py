"""Source ARPACK spectral biclustering, including independent legacy RNG tails."""
from pathlib import Path
import argparse,itertools,json,os,subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.utils.extmath import randomized_svd
from sklearn.cluster import SpectralCoclustering,SpectralBiclustering
from sklearn.cluster._bicluster import _scale_normalize
import sklearn
from compare_bicluster import Trace,canonical,normalize_info

class ArpackTrace(Trace):
    def _svd(self,array,n_components,n_discard):
        before=np.random.get_state();left,right=super()._svd(array,n_components,n_discard);after=np.random.get_state()
        np.random.set_state(before)
        if self.svd_method=='arpack':
            _,self.spectrum,_=svds(array,k=n_components,ncv=self.n_svd_vecs)
        else:
            extra=10 if self.n_svd_vecs is None else self.n_svd_vecs
            _,self.spectrum,_=randomized_svd(array,n_components,n_oversamples=extra,random_state=self.random_state)
        np.random.set_state(after)
        return left,right

class SourceCo(ArpackTrace,SpectralCoclustering):
    def _fit(self,X):
        self.fit_input=X
        return super()._fit(X)
class SourceBi(ArpackTrace,SpectralBiclustering):pass

def constant_embedding_certificate(c,x,actual,expected,differences):
    if c['kind']!=0 or c['kr']!=2:return None
    allowed={'row_labels','column_labels','rows','columns','copied_rows','copied_columns'}
    if any(name not in allowed and not name.startswith('block') for name in differences):return None
    n,p=x.shape
    if not np.all(x>=0) or x.sum()<=0:return None
    constant=1/np.sqrt(x.sum());bound=64*np.finfo(float).eps*max(n,p)*constant
    a=np.asarray(actual['embedding']).ravel(order='F');b=np.asarray(expected['embedding']).ravel(order='F')
    if a.size!=n+p or b.size!=n+p:return None
    native_error=float(np.max(abs(a-constant)));source_error=float(np.max(abs(b-constant)))
    if max(native_error,source_error)>bound:return None
    if abs(np.asarray(actual['singular'])[-1]-1)>64*np.finfo(float).eps*max(n,p):return None
    native_cost=float(np.asarray(actual['cost']).ravel()[0]);source_cost=float(np.asarray(expected['cost']).ravel()[0])
    if min(native_cost,source_cost)<0 or max(native_cost,source_cost)>(n+p)*bound**2:return None
    rl=np.asarray(actual['row_labels'],dtype=int);cl=np.asarray(actual['column_labels'],dtype=int)
    if not np.isin(rl,[0,1]).all() or not np.isin(cl,[0,1]).all():return None
    for name,labels,width in [('rows',rl,n),('columns',cl,p)]:
        wanted=np.vstack([labels==i for i in range(2)])
        if not np.array_equal(np.asarray(actual[name]).reshape((2,width),order='F'),wanted):return None
        if not np.array_equal(actual[name],actual['copied_'+name]):return None
    for i in range(2):
        ri=np.flatnonzero(rl==i);ci=np.flatnonzero(cl==i)
        for suffix,wanted in [('rows',ri+1),('columns',ci+1),('shape',[len(ri),len(ci)]),('data',x[np.ix_(ri,ci)].ravel(order='F'))]:
            if not np.array_equal(np.asarray(actual[f'block{i}_{suffix}']).ravel(order='F'),wanted):return None
    return dict(kind='constant_scaled_perron_embedding',constant=constant,roundoff_bound=bound,native_max_deviation=native_error,source_max_deviation=source_error,native_cost=native_cost,source_cost=source_cost,getters_consistent=True)

def fixtures():
    for shape,solver,storage,ncv,variant,seed in itertools.product([(31,23),(23,31)],['randomized','arpack'],[0,1],[-1,8],range(6),[0,7]):
        for kind,clusters,method in [(0,2,'scale'),(0,3,'scale'),(1,3,'scale'),(1,3,'bistochastic')]:
            yield dict(n=shape[0],p=shape[1],seed=seed,svd_seed=19+seed,ncv=ncv,mini=seed==7,init='random' if seed==7 else 'k-means++',kind=kind,kr=clusters,kc=clusters if kind==0 else 2,method=method,components=3,best=2,solver=solver,storage=storage,variant=variant)

def sparse_fixture(c):
    n,p=c['n'],c['p'];rng=np.random.RandomState(917+n+p)
    rows=rng.permutation(np.arange(n)%3);cols=rng.permutation(np.arange(p)%3)
    levels=rng.uniform(2,8,(3,3))+15*np.eye(3);x=levels[rows[:,None],cols]+rng.uniform(.1,.8,(n,p))
    x[rng.uniform(size=x.shape)<.28]=0
    matrix=(csr_matrix if c['storage']==0 else csc_matrix)(x)
    if c['variant']==1:
        pointers=[0];indices=[];data=[]
        for a,b in zip(matrix.indptr[:-1],matrix.indptr[1:]):
            for k in range(b-1,a-1,-1):
                indices.extend([int(matrix.indices[k])]*3);data.extend([matrix.data[k]*.25,0.,matrix.data[k]*.75])
            pointers.append(len(data))
        matrix=type(matrix)((np.array(data),np.array(indices),np.array(pointers)),shape=x.shape)
    if c['variant'] in [2,3]:
        matrix.data=np.r_[matrix.data,999. if c['variant']==2 else np.nan];matrix.indices=np.r_[matrix.indices,0]
    if c['variant']==4:matrix.data[0]=np.nan
    if c['variant']==5:matrix.data[0]=-3.
    return matrix,matrix.toarray()

def run(executable,destination):
    assert sklearn.__version__=='1.6.1'
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='running',configurations=0,groups=0,maximum_absolute_error=0.,rejections=[],strict_failures=[],certificates=[],failures=[])
    def save():destination.write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures()):
        n,p,kr,kc=c['n'],c['p'],c['kr'],c['kc'];matrix,x=sparse_fixture(c)
        kwargs=dict(n_init=3,random_state=c['seed'],mini_batch=c['mini'],init=c['init'],svd_method=c['solver'],n_svd_vecs=None if c['ncv']==-1 else c['ncv'])
        model=SourceCo(n_clusters=kr,**kwargs) if c['kind']==0 else SourceBi(n_clusters=(kr,kc),method=c['method'],n_components=c['components'],n_best=c['best'],**kwargs)
        # Capture input before Source min()/normalization mutates duplicate storage.
        prefix=destination.parent/(destination.stem+'_case_'+str(number));inp=prefix.with_suffix('.in');out=prefix.with_suffix('.out')
        header=[c['kind'],n,p,kr,kc,c['components'],c['best'],3,c['seed'],c['mini'],c['ncv'],c['svd_seed'],c['storage'],len(matrix.data)]
        inp.write_text(' '.join(map(str,header))+'\n'+c['method']+' '+c['init']+' '+c['solver']+'\n'+' '.join(map(str,matrix.indptr+1))+'\n'+' '.join(map(str,matrix.indices+1))+'\n'+' '.join(format(v,'.17g') for v in matrix.data)+'\n')
        np.random.seed(c['svd_seed']);source_error=None
        try:model.fit(matrix);tail=np.random.random(4)
        except ValueError as error:source_error=str(error)
        if source_error is None:
            signs=np.ones(model.right.shape[1])
            if c['solver']=='arpack':signs=np.sign(model.right[np.argmax(abs(model.right),axis=0),np.arange(model.right.shape[1])])
            left=model.left*signs;right=model.right*signs
        proc=subprocess.run([str(executable),str(inp),str(out)],capture_output=True,text=True);prefix.with_suffix('.stderr').write_text(proc.stdout+proc.stderr)
        if source_error is not None:
            assert proc.returncode!=0 and 'Fortran runtime error' not in proc.stderr and 'SIGFPE' not in proc.stderr,(number,c,source_error,proc.stderr)
            wanted='cannot shift a negative sparse spectral bicluster input' if c['variant']==5 else 'spectral bicluster sparse input must be finite'
            assert wanted in proc.stdout+proc.stderr,(number,c,source_error,proc.stdout,proc.stderr)
            prefix.with_suffix('.expected.json').write_text(json.dumps(dict(rejection=source_error)))
            report['rejections'].append(dict(case=number,config=c,source=source_error));report['configurations']+=1;save();continue
        assert proc.returncode==0,(number,c,proc.stdout,proc.stderr)
        actual={}
        for line in out.read_text().splitlines():
            name,*values=line.split();actual[name]=np.array(values,dtype=float)
        blocks=kr if c['kind']==0 else kr*kc
        expected=dict(row_labels=model.row_labels_,column_labels=model.column_labels_,rows=model.rows_,columns=model.columns_,copied_rows=model.biclusters_[0],copied_columns=model.biclusters_[1],normalized=model.normalized.toarray(),left=left,right=right,singular=model.spectrum,normalization=[1,1],meta=[n,p,blocks],rng_tail=tail)
        if c['kind']==0:
            _,rs,cs=_scale_normalize(model.fit_input);expected.update(row_scale=rs,column_scale=cs,embedding=np.vstack([left*rs[:,None],right*cs[:,None]]),cost=[model.last_cost])
        else:
            li,ri=model.chosen;expected.update(left_errors=model.piece_errors[0],right_errors=model.piece_errors[1],best_left=li,best_right=ri,row_projection=x@right[:,ri],column_projection=x.T@left[:,li])
        for i in range(blocks):
            ri,ci=model.get_indices(i);expected.update({f'block{i}_rows':ri+1,f'block{i}_columns':ci+1,f'block{i}_shape':model.get_shape(i),f'block{i}_data':model.get_submatrix(i,matrix).toarray()})
        assert actual.keys()==expected.keys(),(number,actual.keys()^expected.keys())
        actual=canonical(actual,c['kind'],kr,kc,n,p);expected=canonical(expected,c['kind'],kr,kc,n,p)
        prefix.with_suffix('.expected.json').write_text(json.dumps({k:np.asarray(v).tolist() for k,v in expected.items()}))
        differences=[];maximum=0.
        for name,want in expected.items():
            got=actual[name].ravel(order='F');want=np.asarray(want).ravel(order='F')
            discrete=name in ['row_labels','column_labels','rows','columns','copied_rows','copied_columns','meta','normalization','best_left','best_right','rng_tail'] or name.endswith(('_rows','_columns','_shape'))
            tol=0 if discrete else 3.e-8
            if got.shape!=want.shape or not np.allclose(got,want,rtol=tol,atol=tol):differences.append(name)
            if got.shape==want.shape:maximum=max(maximum,float(np.max(abs(got-want),initial=0.)))
            report['groups']+=1
        detail=dict(case=number,config=c,fields=differences,maximum_absolute_error=maximum)
        certificate=constant_embedding_certificate(c,x,actual,expected,differences)
        if c['solver']!='arpack':certificate=None
        if certificate:report['certificates'].append(dict(case=number,config=c,strict_partition_match=not differences,**certificate))
        if differences:
            report['strict_failures'].append(detail)
            if certificate is None:report['failures'].append(detail)
        report['maximum_absolute_error']=max(report['maximum_absolute_error'],maximum);report['configurations']+=1;save()
    report['status']='validated_with_degenerate_partition_certificates' if not report['failures'] else 'failed';save();assert not report['failures'],report['failures'][:3]
    print(json.dumps({k:v for k,v in report.items() if k not in ['failures','strict_failures','certificates','rejections']}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();run(a.executable,a.report)
