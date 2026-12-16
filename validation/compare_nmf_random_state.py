"""NMF borrowed streams through initialization, solving, transforms and functions."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF,non_negative_factorization
import sklearn.decomposition._nmf as source
from compare_gp_kernels import block
from compare_truncated_sparse import raw_duplicates
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METHODS=['auto','random','nndsvd','nndsvda','nndsvdar','custom']

def cases():
    options=[('cd',2.,0),('cd',2.,1),('mu',2.,0)]
    for mi,si,storage,route,borrowed in itertools.product(range(6),range(3),range(2),range(4),range(2)):
        yield dict(method=METHODS[mi],solver=options[si][0],beta=options[si][1],shuffle=options[si][2],
                   storage=storage,route=route,borrowed=borrowed,cache=(mi+si+storage+route)%2,
                   seed=[0,42,4294967295][(mi+si+storage+route+borrowed)%3])
    for method,(solver,beta,shuffle),route in itertools.product(METHODS,options,range(4)):
        yield dict(method=method,solver=solver,beta=beta,shuffle=shuffle,storage=2,route=route,
                   borrowed=1,cache=0,seed=4294967295)
    for method,beta,storage,route in itertools.product(METHODS,[-1.,0.,.5,1.,1.5,2.5,3.,4.],range(2),[0,2,3]):
        yield dict(method=method,solver='mu',beta=beta,shuffle=1,storage=storage,route=route,
                   borrowed=1,cache=1,seed=42)

    for storage,route in itertools.product(range(2),range(4)):
        yield dict(method='custom',solver='cd',beta=2.,shuffle=1,storage=storage,route=route,
                   borrowed=1,cache=1,seed=4294967295,negative_data=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    failures=[];errors={};groups=fits=0;ih=hashlib.sha256();oh=hashlib.sha256()
    for number,c in enumerate(cases()):
        n,p,k,m=13,7,3,4;generator=np.random.RandomState(51)
        data=generator.uniform(.2,1.5,size=(n,p));q=generator.uniform(.2,1.5,size=(m,p))
        w0=generator.uniform(.2,.7,size=(n,k));h0=generator.uniform(.2,.7,size=(k,p))
        if c.get('negative_data',False):data[0,0]=-10.
        x=data if c['storage']==0 else csr_matrix(data)
        if c['storage']==2:x=raw_duplicates(x)
        rng=np.random.RandomState(c['seed'])
        if c['cache']:rng.normal()
        state=rng if c['borrowed'] else 7
        params=dict(n_components=k,solver=c['solver'],beta_loss=c['beta'],init=None if c['method']=='auto' else c['method'],
                    max_iter=4,tol=0.,alpha_W=.01,alpha_H=.02,l1_ratio=.3,shuffle=bool(c['shuffle']),random_state=state)
        model=NMF(**params)
        header=[n,p,k,m,int(c['storage']>0),c['route'],['cd','mu'].index(c['solver']),c['beta'],c['shuffle'],c['borrowed'],c['cache'],c['seed']]
        payload=' '.join(map(str,header))+'\n'+c['method']+'\n'
        if c['storage']==0:payload+=' '.join(format(v,'.17g') for v in data.ravel(order='F'))+'\n'
        else:payload+=str(len(x.data))+'\n'+'\n'.join(' '.join(map(str,a)) for a in [x.indptr+1,x.indices+1,x.data])+'\n'
        payload+='\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [q,w0,h0])+'\n'
        ih.update(payload.encode());run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        assert run.returncode==0,(c,run.stderr,run.stdout[-2000:])
        oh.update(run.stdout.encode());lines=iter(run.stdout.splitlines())
        for iteration in range(1,4):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if c['route']==0:
                    w=model.fit_transform(x,W=w0.copy(),H=h0.copy());h=model.components_;nt=model.n_iter_
                elif c['route']==1:
                    model.fit(x,W=w0.copy(),H=h0.copy());w=np.empty((n,0));h=model.components_;nt=model.n_iter_
                else:
                    w,h,nt=non_negative_factorization(x,W=w0.copy(),H=h0.copy(),update_H=c['route']!=3,**params)
                    model.components_=h;model.n_components_=len(h);model.n_features_in_=p;model.n_iter_=nt
                query=model.transform(q)
            expected=[('W',w),('H',h),('transform',query),('inverse',model.inverse_transform(query)),('metadata',[nt,len(h),p])]
            for i in range(3):expected.append(('tail',[rng.normal(),rng.uniform(),int(rng.randint(0,2**32,dtype=np.uint32))]))
            for name,want in expected:
                got=block(lines);want=np.asarray(want);assert got.shape==want.shape,(c,name,got.shape,want.shape)
                delta=float(np.max(abs(got-want),initial=0));errors[name]=max(errors.get(name,0),delta)
                if name=='metadata':good=np.array_equal(got,want)
                elif name=='tail':good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
                else:good=np.allclose(got,want,rtol=3e-6,atol=3e-8)
                if not good:failures.append(dict(case=c,iteration=iteration,field=name,max_error=delta))
                groups+=1
            fits+=1
        assert next(lines,None) is None
        if number%80==0:print(number+1,'NMF configurations checked',flush=True)
    report=dict(status='passed' if not failures else 'failed',configurations=number+1,fits=fits,groups=groups,failures=failures,
                max_absolute_errors=errors,input_sha256=ih.hexdigest(),native_output_sha256=oh.hexdigest(),executable_sha256=sha(args.executable),
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),sources={str(source.__file__):sha(source.__file__)})
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],report['configurations'],'configurations;',fits,'fits;',len(failures),'differences',flush=True)
    assert not failures,failures[:5]

if __name__=='__main__':main()
