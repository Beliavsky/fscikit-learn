"""Direct CSC NMF methods/functions, compressed storage, streams and rejection stages."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csc_matrix,csr_matrix
from sklearn.decomposition import NMF,non_negative_factorization
import sklearn.decomposition._nmf as source
import sklearn.utils.validation as validation_source
from compare_nmf_random_state import cases as state_cases
from compare_truncated_sparse import raw_duplicates
from compare_gp_kernels import block
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clone(x):
    if not hasattr(x,'indptr'):return x.copy()
    result=x.copy()
    # Preserve capacity and invalidate caches, as required after manual buffer edits.
    result.data=x.data.copy();result.indices=x.indices.copy();result.indptr=x.indptr.copy()
    result.has_sorted_indices=False;result.has_canonical_format=False
    return result

def make_sparse(a,format,layout):
    x=csr_matrix(a) if format==1 else csc_matrix(a)
    if layout in ['duplicates','padding','cancelled_negative','explicit_zero']:
        x=raw_duplicates(x) if format==1 else raw_duplicates(x.T.tocsr()).T
        # raw_duplicates adds zeros. Keep them only in the explicit-zero cases.
        if layout!='explicit_zero':
            ptr=[0];indices=[];data=[]
            for j in range(len(x.indptr)-1):
                for e in range(x.indptr[j],x.indptr[j+1]):
                    if x.data[e]!=0:indices.append(int(x.indices[e]));data.append(float(x.data[e]))
                ptr.append(len(data))
            ctor=csr_matrix if format==1 else csc_matrix
            x=ctor((data,indices,ptr),shape=x.shape)
        if layout=='cancelled_negative':
            x.data[1]+=x.data[0]+1;x.data[0]=-1.
    if layout=='padding':
        assert format==2
        x.data=np.r_[x.data,[.125,.25]]
        x.indices=np.concatenate([x.indices,np.zeros(2,dtype=x.indices.dtype)])
    x.has_sorted_indices=False;x.has_canonical_format=False
    return x

def cases():
    for index,c in enumerate(state_cases()):
        yield dict(c,layout=['canonical','duplicates','padding'][index%3],query_storage=index%3,
                   query_layout='duplicates' if index%3 else 'canonical',special='none')
    base=dict(method='custom',solver='cd',beta=2.,shuffle=1,route=0,borrowed=1,cache=1,seed=42)
    for route in range(4):
        for layout in ['cancelled_negative','explicit_zero','padding']:
            yield dict(base,route=route,layout=layout,query_storage=2,query_layout='canonical',special='none')
    for special in ['fit_nan','fit_inf','fit_tail_nan','fit_negative','fit_negative_random','dense_negative','query_nan','query_inf',
                    'query_tail_nan','query_tail_negative','query_cancelled_negative','csr_cancelled_negative',
                    'nonpositive_beta_zeros','mu_explicit_zero']:
        c=dict(base,layout='canonical',query_storage=2,query_layout='canonical',special=special)
        if special=='fit_negative_random':c['method']='random'
        if special=='dense_negative':c['query_storage']=0
        if special.startswith('fit_tail'):c['layout']='padding'
        if special.startswith('query_tail'):c['query_layout']='padding'
        if special in ['query_cancelled_negative','csr_cancelled_negative']:c['query_layout']='cancelled_negative'
        if special=='csr_cancelled_negative':c['query_storage']=1
        if special=='nonpositive_beta_zeros':c.update(solver='mu',beta=0.)
        if special=='mu_explicit_zero':c.update(solver='mu',beta=1.,layout='explicit_zero')
        yield c

    for beta in [-1.,0.,.5,1.,1.5,2.,2.5,3.,4.]:
        for method in ['random','nndsvdar','custom']:
            for route in [0,3]:
                yield dict(base,method=method,solver='mu',beta=beta,route=route,layout='duplicates',
                           query_storage=2,query_layout='duplicates',special='none',steps=80,tolerance=1.e-4)


def payload_sparse(x):
    return str(len(x.data))+'\n'+'\n'.join(' '.join(map(str,a)) for a in [x.indptr+1,x.indices+1,x.data])+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    failures=[];errors={};groups=fits=accepted=rejected=0;ih=hashlib.sha256();oh=hashlib.sha256();rejections=[]
    for number,c in enumerate(cases()):
        n,p,k,m=13,7,3,4;generator=np.random.RandomState(51)
        data=generator.uniform(.2,1.5,size=(n,p));query=generator.uniform(.2,1.5,size=(m,p))
        w0=generator.uniform(.2,.7,size=(n,k));h0=generator.uniform(.2,.7,size=(k,p))
        if c['special'] in ['nonpositive_beta_zeros','mu_explicit_zero']:data[0,0]=0
        if c.get('negative_data',False):data[0,0]=-10.
        x=make_sparse(data,2,c['layout'])
        q=query if c['query_storage']==0 else make_sparse(query,c['query_storage'],c['query_layout'])
        if c['special'] in ['fit_nan','fit_inf']:x.data[0]=np.nan if c['special']=='fit_nan' else np.inf
        if c['special'] in ['fit_negative','fit_negative_random']:x.data[0]=-10
        if c['special']=='fit_tail_nan':x.data[-1]=np.nan
        if c['special'] in ['query_nan','query_inf']:q.data[0]=np.nan if c['special']=='query_nan' else np.inf
        if c['special']=='query_tail_nan':q.data[-1]=np.nan
        if c['special']=='query_tail_negative':q.data[-1]=-.125
        if c['special']=='dense_negative':q[0,0]=-1
        rng=np.random.RandomState(c['seed'])
        if c['cache']:rng.normal()
        params=dict(n_components=k,solver=c['solver'],beta_loss=c['beta'],init=None if c['method']=='auto' else c['method'],
                    max_iter=c.get('steps',4),tol=c.get('tolerance',0.),alpha_W=.01,alpha_H=.02,l1_ratio=.3,shuffle=bool(c['shuffle']),
                    random_state=rng if c['borrowed'] else 7)
        model=NMF(**params);expected=[];stage='fit';error=None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for iteration in range(1,4):
                    stage='fit';design=clone(x)
                    if c['route']==0:w=model.fit_transform(design,W=w0.copy(),H=h0.copy());h=model.components_;nt=model.n_iter_
                    elif c['route']==1:model.fit(design,W=w0.copy(),H=h0.copy());w=np.empty((n,0));h=model.components_;nt=model.n_iter_
                    else:
                        w,h,nt=non_negative_factorization(design,W=w0.copy(),H=h0.copy(),update_H=c['route']!=3,**params)
                        model.components_=h;model.n_components_=len(h);model.n_features_in_=p;model.n_iter_=nt
                    reconstruction=[model.reconstruction_err_] if c['route']<2 else []
                    stage='query';z=model.transform(clone(q))
                    expected.extend([('W',w),('H',h),('query',z),('inverse',model.inverse_transform(z)),
                                     ('reconstruction',reconstruction),('metadata',[nt,len(h),p,1])])
                    for i in range(3):expected.append(('tail',[rng.normal(),rng.uniform(),int(rng.randint(0,2**32,dtype=np.uint32))]))
        except Exception as exc:error=type(exc).__name__+': '+str(exc)
        header=[n,p,k,m,1,c['route'],['cd','mu'].index(c['solver']),c['beta'],c['shuffle'],c['borrowed'],c['cache'],c['seed'],c['query_storage'],c.get('steps',4),c.get('tolerance',0.)]
        payload=' '.join(map(str,header))+'\n'+c['method']+'\n'+payload_sparse(x)
        payload+=(' '.join(format(v,'.17g') for v in q.ravel(order='F'))+'\n') if c['query_storage']==0 else payload_sparse(q)
        payload+='\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [w0,h0])+'\n';ih.update(payload.encode())
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True);oh.update(run.stdout.encode())
        lines=run.stdout.splitlines();stages=[line.split()[-1] for line in lines if line.startswith('nmf_stage ')]
        if error is not None:
            good=run.returncode==1 and 'fscikit-learn:' in run.stdout and stages[-1]==stage and 'SIGFPE' not in run.stderr and 'Fortran runtime error' not in run.stderr
            rejections.append(dict(case=number,config=c,source_error=error,source_stage=stage,native_stage=stages[-1],matched=good))
            if not good:failures.append(dict(case=c,field='rejection',source_error=error,stdout=run.stdout,stderr=run.stderr))
            rejected+=1;continue
        assert run.returncode==0,(c,run.stdout,run.stderr)
        rows=iter(line for line in lines if not line.startswith('nmf_stage '))
        for name,want in expected:
            got=block(rows);want=np.asarray(want);assert got.shape==want.shape,(c,name,got.shape,want.shape)
            delta=float(np.max(abs(got-want),initial=0));errors[name]=max(errors.get(name,0),delta)
            if name=='metadata':good=np.array_equal(got,want)
            elif name=='tail':good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
            else:good=np.allclose(got,want,rtol=3e-6,atol=3e-8)
            if not good:failures.append(dict(case=c,field=name,max_error=delta))
            groups+=1
        assert next(rows,None) is None;accepted+=1;fits+=3
        if number%80==0:print(number+1,'CSC NMF configurations checked',flush=True)
    report=dict(status='passed' if not failures else 'failed',configurations=number+1,accepted=accepted,matching_rejections=sum(c['matched'] for c in rejections),
                fits=fits,groups=groups,rejections=rejections,failures=failures,max_absolute_errors=errors,
                input_sha256=ih.hexdigest(),native_output_sha256=oh.hexdigest(),executable_sha256=sha(args.executable),
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                sources={str(p):sha(p) for p in [source.__file__,validation_source.__file__]})
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],report['configurations'],'configurations;',accepted,'accepted;',rejected,'rejected;',len(failures),'differences',flush=True)
    assert not failures,failures[:5]

if __name__=='__main__':main()
