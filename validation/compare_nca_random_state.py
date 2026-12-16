"""NCA shared streams, all initialization routes and automatic PCA dispatch."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import sklearn,scipy
from sklearn.neighbors import NeighborhoodComponentsAnalysis as NCA
from sklearn.decomposition import PCA
import sklearn.neighbors._nca as nca_source
import sklearn.decomposition._pca as pca_source
from compare_gp_kernels import block
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

class CaptureNCA(NCA):
    def _initialize(self,X,y,init):
        a=super()._initialize(X,y,init)
        self.captured_initial_=a.copy()
        return a

def cases():
    methods=[('identity',3,2),('random',3,2),('pca',3,2),('lda',2,3),
             ('auto',2,3),('auto',3,2),('auto',7,2),('matrix',3,2)]
    for (method,k,classes),seed,borrowed,warm,cache in itertools.product(methods,[0,42,4294967295],[0,1],[0,1],[0,1]):
        yield dict(n=19,p=7,k=k,classes=classes,method=method,seed=seed,borrowed=borrowed,
                   warm=warm,cache=cache,operation=(warm+cache)%2,callbacks=(warm+cache)%2)
    for (n,p),method,borrowed,warm in itertools.product([(60,5),(30,510)],['pca','auto'],[0,1],[0,1]):
        yield dict(n=n,p=p,k=3,classes=2,method=method,seed=42,borrowed=borrowed,warm=warm,
                   cache=1,operation=warm,callbacks=1)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    failures=[];errors={};flips=[];groups=fits=0;solvers={};ih=hashlib.sha256();oh=hashlib.sha256()
    for number,c in enumerate(cases()):
        data_rng=np.random.RandomState(61+c['n']+c['p']);x=data_rng.normal(size=(c['n'],c['p']))*.3
        y=np.arange(c['n'])%c['classes'];x[:,0]+=.4*y
        q=data_rng.normal(size=(4,c['p']))*.3;initial=data_rng.normal(size=(c['k'],c['p']))*.2
        rng=np.random.RandomState(c['seed'])
        if c['cache']:rng.normal()
        callback_count=0
        def callback(a,iteration):
            nonlocal callback_count
            callback_count+=1;rng.normal()
        model=CaptureNCA(n_components=c['k'],init=initial if c['method']=='matrix' else c['method'],
                         max_iter=1,tol=1e-7,random_state=rng if c['borrowed'] else 7,
                         warm_start=bool(c['warm']),callback=callback if c['callbacks'] else None)
        header=[c['n'],c['p'],c['k'],len(q),c['borrowed'],c['warm'],c['cache'],c['seed'],c['operation'],c['callbacks']]
        payload=' '.join(map(str,header))+'\n'+c['method']+'\n'
        payload+='\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,y,q,initial])+'\n'
        ih.update(payload.encode())
        run=subprocess.run([str(args.executable.resolve())],input=payload,text=True,capture_output=True)
        assert run.returncode==0,(c,run.stdout,run.stderr)
        oh.update(run.stdout.encode());lines=iter(run.stdout.splitlines())
        for iteration in range(1,4):
            callback_count=0
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                if (iteration+c['operation'])%2==0:z=model.fit_transform(x,y)
                else:model.fit(x,y);z=model.transform(x)
            native_initial=block(lines);source_initial=model.captured_initial_
            # Existing LDA implementation may choose opposite SVD row signs.
            signs=np.ones(len(source_initial))
            method=c['method']
            if method=='auto':method='lda' if c['k']<=min(c['p'],c['classes']-1) else 'pca' if c['k']<min(c['n'],c['p']) else 'identity'
            if method=='lda':
                signs=np.where(np.sum(native_initial*source_initial,axis=1)<0,-1.,1.)
                if np.any(signs<0):flips.append(dict(case=number,iteration=iteration,signs=signs.tolist()))
            elif method=='pca':
                selected=PCA(n_components=c['k'],svd_solver='auto',random_state=0).fit(x)._fit_svd_solver
                solvers[selected]=solvers.get(selected,0)+1
            objective,gradient=model._loss_grad_lbfgs(model.components_.ravel(),x,y[:,None]==y[None,:])
            expected=[('initial',source_initial*signs[:,None]),('components',model.components_*signs[:,None]),
                      ('fit_response',z*signs),('query',model.transform(q)*signs),('objective',[objective]),
                      ('gradient',gradient.reshape(model.components_.shape)*signs[:,None]),
                      ('metadata',[c['p'],len(model.components_),callback_count])]
            for i in range(3):expected.append(('tail',[rng.normal(),rng.uniform(),int(rng.randint(0,2**32,dtype=np.uint32))]))
            for name,want in expected:
                got=native_initial if name=='initial' else block(lines);want=np.asarray(want)
                assert got.shape==want.shape,(c,name,got.shape,want.shape)
                delta=float(np.max(abs(got-want),initial=0));errors[name]=max(errors.get(name,0),delta)
                if name=='metadata':good=np.array_equal(got,want)
                elif name=='tail':good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
                else:good=np.allclose(got,want,rtol=3e-7,atol=3e-8)
                if not good:failures.append(dict(case=c,iteration=iteration,field=name,max_error=delta))
                groups+=1
            fits+=1
        assert next(lines,None) is None
        if number%40==0:print(number+1,'NCA configurations checked',flush=True)
    report=dict(status='passed' if not failures else 'failed',configurations=number+1,fits=fits,groups=groups,
                failures=failures,max_absolute_errors=errors,lda_row_sign_adaptations=flips,pca_solvers=solvers,
                input_sha256=ih.hexdigest(),native_output_sha256=oh.hexdigest(),executable_sha256=sha(args.executable),
                versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                sources={str(p):sha(p) for p in [nca_source.__file__,pca_source.__file__]})
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],report['configurations'],'configurations;',fits,'fits;',len(failures),'differences',flush=True)
    assert not failures,failures[:5]

if __name__=='__main__':main()
