"""Raw sklearn 1.6.1 CSC PCA/TruncatedSVD reference comparisons."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy
from scipy.sparse import csc_matrix
import sklearn
from sklearn.decomposition import PCA, TruncatedSVD

def cases():
    for shape,storage,seed in itertools.product([(40,7),(7,40),(80,12)],range(4),[0,7]):
        for solver,white in itertools.product(range(3),range(2)):
            yield (*shape,0,solver,3,seed,white,storage,0)
        for dim,white in itertools.product([1,2,3],range(2)):
            if dim==2 and shape[0]<shape[1]:continue
            yield (*shape,0,2,0,seed,white,storage,dim)
        for solver in range(2):yield (*shape,1,solver,3,seed,0,storage,0)

def sparse(data,storage):
    if storage==1:
        n,p=data.shape
        return csc_matrix((data.T.ravel().copy(),np.tile(np.arange(n),p),np.arange(p+1)*n),shape=data.shape)
    x=csc_matrix(data)
    if storage<2:return x
    values=[];indices=[];ptr=[0]
    for j in range(x.shape[1]):
        for i in range(x.indptr[j+1]-1,x.indptr[j]-1,-1):
            values.extend([x.data[i]*.5,0.,x.data[i]*.5]);indices.extend([x.indices[i]]*3)
        ptr.append(len(values))
    # Source validates data even outside indptr[-1].
    result=csc_matrix((np.array(values),np.array(indices),np.array(ptr)),shape=data.shape)
    result.data=np.r_[result.data,np.nan if storage==3 else 0.];result.indices=np.r_[result.indices,0].astype(result.indices.dtype)
    return result

def compare(executable,report):
    assert sklearn.__version__=='1.6.1'
    report=Path(report);report.parent.mkdir(parents=True,exist_ok=True)
    result=dict(status='running',sklearn=sklearn.__version__,scipy=scipy.__version__,configurations=0,accepted=0,rejected=0,maximum_absolute_error=0.,failures=[])
    def save():report.write_text(json.dumps(result,indent=2)+'\n')
    save()
    for number,c in enumerate(cases()):
        n,p,kind,solver,k,seed,white,storage,dim=c
        rng=np.random.RandomState(919+n+p)
        data=rng.normal(size=(n,p));data[rng.uniform(size=data.shape)<.7]=0
        q=rng.normal(size=(5,p));q[rng.uniform(size=q.shape)<.6]=0
        x=sparse(data,storage)
        if kind==0:
            components={1:.8,2:'mle',3:0}.get(dim,k)
            model=PCA(n_components=components,svd_solver=['auto','arpack','covariance_eigh'][solver],random_state=seed,whiten=bool(white))
        else:model=TruncatedSVD(n_components=k,algorithm=['arpack','randomized'][solver],random_state=seed,n_iter=7)
        source_error=None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                z=model.fit_transform(x);t=model.transform(csc_matrix(q))
                inv=model.inverse_transform(csc_matrix(t) if kind==0 else t)
                model.fit(x);separate=model.transform(csc_matrix(q))
            arrays=[model.components_,model.singular_values_,model.explained_variance_,model.explained_variance_ratio_,z,t,inv,separate]
            if kind==0:arrays=[np.array([model.n_components_,model.noise_variance_]),model.mean_,*arrays]
            expected=np.concatenate([np.asarray(a).ravel(order='F') for a in arrays])
        except ValueError as error:source_error=str(error)
        payload=' '.join(map(str,[n,p,5,kind,solver,k,seed,white,storage,dim]))+'\n'
        payload+=' '.join(format(v,'.17g') for v in data.ravel(order='F'))+'\n'
        payload+=' '.join(format(v,'.17g') for v in q.ravel(order='F'))+'\n'
        proc=subprocess.run([str(executable)],input=payload,text=True,capture_output=True)
        prefix=report.parent/(report.stem+'_case_'+str(number))
        prefix.with_suffix('.in').write_text(payload)
        prefix.with_suffix('.out').write_text(proc.stdout)
        prefix.with_suffix('.stderr').write_text(proc.stderr)
        detail=dict(case=list(c),source_error=source_error,returncode=proc.returncode)
        if source_error is not None:
            okay=proc.returncode!=0;result['rejected']+=1
        else:
            result['accepted']+=1;prefix.with_suffix('.expected').write_text(' '.join(format(v,'.17g') for v in expected))
            actual=np.fromstring(proc.stdout,sep=' ')
            okay=proc.returncode==0 and actual.shape==expected.shape
            if okay:
                finite=np.isfinite(actual)&np.isfinite(expected)
                error=float(np.max(np.abs(actual[finite]-expected[finite]),initial=0))
                result['maximum_absolute_error']=max(result['maximum_absolute_error'],error)
                okay=bool(np.allclose(actual,expected,rtol=3.e-8,atol=3.e-8,equal_nan=True));detail['maximum_absolute_error']=error
            else:detail.update(actual_size=actual.size,expected_size=expected.size)
        if not okay:result['failures'].append(detail)
        result['configurations']+=1;save()
    result['status']='passed' if not result['failures'] else 'failed';save()
    assert not result['failures'],result['failures'][:3]
    print(json.dumps({k:v for k,v in result.items() if k!='failures'}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();compare(args.executable,args.report)
