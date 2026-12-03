"""Sparse DummyClassifier distributions, seeded CSC sampling and CSR storage adapters."""
from pathlib import Path
import argparse,copy,hashlib,io,json,subprocess,warnings
import numpy as np
import scipy,scipy.sparse as sp
import sklearn
import sklearn.utils._random as source_sampling
import numpy.random.mtrand as source_random
from sklearn.dummy import DummyClassifier
from sklearn.utils.multiclass import class_distribution
ROOT=Path(__file__).resolve().parents[1]
STRATEGIES=['prior','most_frequent','stratified','uniform','constant']

def fixtures():
    for seed in [0,42,2147483647]:
        rng=np.random.RandomState(seed)
        for n in [1,7,31]:
            for q in [1,3]:
                for kind in range(4):
                    if kind==0:y=sp.csr_matrix(rng.randint(0,2,(n,q)))
                    elif kind==1:y=sp.csr_matrix(rng.choice([-3,0,4],(n,q)))
                    elif kind==2:y=sp.csr_matrix(np.full((n,q),7))
                    else:
                        ptr=[0];idx=[];data=[]
                        for i in range(n):
                            for j in rng.permutation(q):
                                if rng.rand()<.6:
                                    for _ in range(1+int(rng.rand()<.5)):
                                        idx.append(j);data.append(rng.choice([-2,0,3]))
                            ptr.append(len(idx))
                        y=sp.csr_matrix((data,idx,ptr),shape=(n,q),dtype=int)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore');classes,_,_=class_distribution(y)
                    constant=np.array([c[-1] for c in classes],int)
                    for strategy in range(5):
                        for wk in range(6):
                            w=rng.uniform(.1,3,n)
                            if wk==2:w[:]=1.75
                            if wk==3:w[::2]=0
                            if wk==4:w[::2]*=-1
                            if wk==5:w[:]=0
                            storage=(kind+strategy+wk+n+seed)%2;p=3 if kind%2 else 0
                            score_mode=0 if wk%3==0 else 1+wk%2
                            yield dict(seed=seed,y=y.copy(),strategy=strategy,w=w,mode=0 if wk==0 else 2 if wk==2 else 1,
                                storage=storage,p=p,m=13,constant=constant,score_mode=score_mode)
    # Sampler branch boundaries, all-zero outputs, empty queries and reset-per-column streams.
    for seed in [0,7,2026]:
        n=100;y=np.zeros((n,3),int);y[:1,0]=3;y[:2,1]=-2;y[:99,2]=7
        for strategy in range(5):
            for m in [0,1,100,10000]:
                yield dict(seed=seed,y=sp.csr_matrix(y),strategy=strategy,w=np.ones(n),mode=0,storage=seed%2,
                    p=0,m=m,constant=np.array([3,-2,7]),score_mode=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'src/sklearn_dummy.f90',ROOT/'src/sklearn_random.f90',ROOT/'src/sklearn_legacy_rng.f90',
           Path(source_sampling.__file__),Path(source_random.__file__),
           ROOT/'app/reference_dummy_sparse_driver.f90',a.executable,*[Path(sklearn.__file__).parent/p for p in
           ['dummy.py','utils/multiclass.py','utils/random.py']]]
    frozen={str(p):sha(p) for p in paths};accepted=[];rejected=[];mutation_probes=[]
    for ident,c in enumerate(fixtures()):
        if a.quick and ident%30!=0 and ident<2160:continue
        y=c['y'];n,q=y.shape;m=c['m'];p=c['p'];storage=c['storage'];mode=c['mode'];w=c['w']
        x=np.full((n,p),np.nan);query=np.full((m,(p+1)%3),np.nan)
        xx=sp.csr_matrix(x) if storage else x;qq=sp.csr_matrix(query) if storage else query
        truth=sp.csr_matrix(np.resize([0,1,1,0,0],(m,q)));qw=np.resize([.5,2,0,1,3],m)
        expected=[];error=None
        def emit(name,z):expected.append((name,np.asarray(z).ravel(order='F').copy()))
        def emit_csr(name,z):
            z=sp.csr_matrix(z);emit(name+'_shape',z.shape);emit(name+'_ptr',z.indptr+1)
            emit(name+'_idx',z.indices+1);emit(name+'_data',z.data)
        model=DummyClassifier(strategy=STRATEGIES[c['strategy']],random_state=c['seed'],constant=c['constant'])
        with warnings.catch_warnings(),np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                model.fit(xx,y.copy(),sample_weight=None if mode==0 else w if mode==1 else w[0])
                fitted=copy.deepcopy(model);proba=model.predict_proba(qq);pred=model.predict(qq)
                classes=[fitted.classes_] if q==1 else fitted.classes_
                priors=[fitted.class_prior_] if q==1 else fitted.class_prior_
                if q>1 and any(not np.array_equal(x,z) for x,z in zip(fitted.classes_,model.classes_)):
                    error2=None
                    try:model.predict(qq)
                    except (ValueError,TypeError,IndexError) as e:error2=dict(type=type(e).__name__,message=str(e))
                    mutation_probes.append(dict(id=ident,before=[v.tolist() for v in fitted.classes_],
                        after=[v.tolist() for v in model.classes_],second_prediction_error=error2,
                        native_ownership_adaptation=True))
                proba=[proba] if q==1 else proba
                emit('case',[ident]);emit('meta',[q,p,int(model.sparse_output_),*[len(c) for c in classes]])
                for cl,pr,prob in zip(classes,priors,proba):emit('classes',cl);emit('prior',pr);emit('proba',prob)
                dense=pred.toarray() if sp.issparse(pred) else np.asarray(pred).reshape(m,q)
                emit('pred',dense)
                if q==1:emit('vector',dense[:,0])
                emit_csr('csr',dense)
                if c['score_mode']:
                    emit('score',[copy.deepcopy(fitted).score(qq,truth if c['score_mode']==1 else truth.toarray(),sample_weight=qw)])
                model=DummyClassifier();model.fit(xx,np.ones(n,int));emit('refit',[int(model.sparse_output_),int(fitted.sparse_output_)])
                emit_csr('copy',dense);emit_csr('input',y)
            except (ValueError,TypeError,IndexError,ZeroDivisionError) as e:error=e
        wire=io.StringIO();wire.write(f'{ident} {p} {m} {storage} {c["strategy"]+1} {c["seed"]} {mode} {c["score_mode"]}\n')
        for matrix in [y,truth]:
            wire.write(f'{matrix.shape[0]} {matrix.shape[1]} {matrix.nnz}\n')
            for row in [matrix.indptr+1,matrix.indices+1,matrix.data]:wire.write(' '.join(format(v,'.17g') for v in row)+'\n')
        for row in [w,qw,c['constant']]:wire.write(' '.join(format(v,'.17g') for v in row)+'\n')
        item=(ident,wire.getvalue(),expected)
        if error is None:accepted.append(item)
        else:rejected.append((item,type(error).__name__,str(error)))
    run=subprocess.run([str(a.executable)],input=''.join(t[1] for t in accepted),text=True,capture_output=True)
    assert run.returncode==0,(run.stdout[-2500:],run.stderr)
    rows=iter(run.stdout.splitlines());groups=values=0
    for ident,_,expected in accepted:
        for name,want in expected:
            row=next(rows).split();assert row[0]==name,(ident,name,row[:10])
            got=np.array(row[1:],dtype=float)
            if name in ['prior','proba','score']:
                np.testing.assert_allclose(got,want,rtol=2e-12,atol=2e-12,equal_nan=True,err_msg=f'{ident}: {name}')
            else:np.testing.assert_array_equal(got,want,err_msg=f'{ident}: {name}')
            groups+=1;values+=want.size
    assert next(rows,None) is None
    errors=[]
    for (ident,wire,_),kind,message in rejected:
        p=subprocess.run([str(a.executable)],input=wire,text=True,capture_output=True)
        assert p.returncode and 'ERROR STOP' in p.stderr and not any(s in p.stderr for s in ['SIGFPE','Fortran runtime error','Segmentation fault']),(ident,kind,message,p.stdout[-1000:],p.stderr)
        errors.append(dict(id=ident,source_type=kind,message=message,passed=True))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,quick=a.quick,sklearn=sklearn.__version__,numpy=np.__version__,
        scipy=scipy.__version__,successful_fixtures=len(accepted),groups=groups,values=values,
        source_paired_rejections=errors,source_mutation_probes=mutation_probes,inputs_sha256=frozen),indent=2)+'\n')
    print(f'Sparse DummyClassifier: {len(accepted)} fixtures, {len(errors)} paired rejections, {groups} groups, {values} values PASS',flush=True)
if __name__=='__main__':main()
