"""Raw CSC batching, thin wide updates and sparse inverse vs sklearn 1.6.1."""
from pathlib import Path
import argparse,itertools,json,os,subprocess,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.sparse import csc_matrix,csr_matrix
from sklearn.decomposition import IncrementalPCA
import sklearn

def fixtures():
    for shape,k,b,w,variant,forms in itertools.product([(37,5),(29,8),(17,48),(23,96)],
            [0,1,2],[3,7],range(2),range(5),[(0,0),(1,2),(2,1),(2,2)]):
        yield dict(n=shape[0],p=shape[1],k=k,b=b,w=w,variant=variant,qformat=forms[0],iformat=forms[1])

def storage(data,variant):
    n,p=data.shape
    if variant==1:
        values=[];indices=[];pointer=[0]
        for j in range(p):
            for i in range(n-1,-1,-1):
                indices.extend([i]*3);values.extend([.6*data[i,j],.4*data[i,j],0.])
            pointer.append(len(values))
        return csc_matrix((values,indices,pointer),shape=data.shape)
    x=csc_matrix(data)
    if variant in [2,3]:
        x.data=np.r_[x.data,np.nan if variant==2 else 99.]
        x.indices=np.r_[x.indices,0].astype(x.indices.dtype)
    if variant==4:x.data[0]=np.nan
    return x

def run(executable,destination):
    assert sklearn.__version__=='1.6.1'
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='running',configurations=0,accepted=0,rejected=0,maximum_absolute_error=0.,failures=[])
    def save():destination.write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures()):
        n,p=c['n'],c['p'];rng=np.random.RandomState(814+n+p)
        data=rng.normal(size=(n,p))*np.linspace(1,3,p)+np.linspace(0,2,p)
        q=rng.normal(size=(5,p))+np.linspace(0,2,p);data[abs(data)<.2]=0;q[abs(q)<.2]=0
        x=storage(data,c['variant']);model=IncrementalPCA(n_components=c['k'] or None,batch_size=c['b'],whiten=bool(c['w']))
        source_error=None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');model.fit(data);z=model.fit_transform(x)
                query=[q,csr_matrix(q),csc_matrix(q)][c['qformat']];t=model.transform(query)
                inv=[t,csr_matrix(t),csc_matrix(t)][c['iformat']];back=model.inverse_transform(inv)
            arrays=[model.components_,model.mean_,model.var_,model.singular_values_,model.explained_variance_,
                model.explained_variance_ratio_,[model.noise_variance_],
                [model.n_samples_seen_,model.n_features_in_,model.n_components_,model.batch_size_],z,t,back]
            expected=np.concatenate([np.asarray(a).ravel(order='F') for a in arrays])
        except (ValueError,TypeError) as error:source_error=str(error)
        header=[n,p,5,c['k'],c['b'],c['w'],c['variant'],c['qformat'],c['iformat']]
        payload=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [data,q])
        proc=subprocess.run([str(executable)],input=payload,capture_output=True,text=True)
        prefix=destination.parent/(destination.stem+'_case_'+str(number))
        prefix.with_suffix('.in').write_text(payload);prefix.with_suffix('.out').write_text(proc.stdout);prefix.with_suffix('.stderr').write_text(proc.stderr)
        detail=dict(case=number,config=c,source_error=source_error,returncode=proc.returncode)
        if source_error:
            report['rejected']+=1
            prefix.with_suffix('.expected').write_text('Source rejection: '+source_error+'\n')
            output=proc.stdout+proc.stderr
            okay=proc.returncode!=0 and 'IncrementalPCA sparse input must be finite' in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        else:
            report['accepted']+=1;actual=np.fromstring(proc.stdout,sep=' ') if proc.returncode==0 else np.empty(0)
            prefix.with_suffix('.expected').write_text(' '.join(format(v,'.17g') for v in expected))
            okay=proc.returncode==0 and actual.shape==expected.shape
            if okay:
                finite=np.isfinite(actual)&np.isfinite(expected)
                error=float(np.max(abs(actual[finite]-expected[finite]),initial=0.))
                report['maximum_absolute_error']=max(report['maximum_absolute_error'],error);detail['maximum_absolute_error']=error
                okay=bool(np.allclose(actual,expected,rtol=3.e-8,atol=3.e-8,equal_nan=True))
            else:detail.update(actual_size=actual.size,expected_size=expected.size)
        if not okay:report['failures'].append(detail)
        report['configurations']+=1;save()
    report['status']='passed' if not report['failures'] else 'failed';save()
    assert not report['failures'],report['failures'][:3]
    print(json.dumps({k:v for k,v in report.items() if k!='failures'}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();run(a.executable,a.report)
