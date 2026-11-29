"""Public real64 randomized SVD vs sklearn, with explicit nonunique-factor certificates."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
import sklearn
from sklearn.utils.extmath import randomized_svd
from scipy.sparse import csr_matrix

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
    for seed,(n,p),(power,extra,norm),trans,large,storage in itertools.product(
            [0,42,4294967295],[(21,7),(7,21),(9,9),(1,5),(5,1)],
            [(0,0,'none'),(1,3,'auto'),(3,2,'LU'),(-1,10,'QR')],[-1,0,1],[0,1],[0,1]):
        a=np.random.RandomState(341+n+p).normal(size=(n,p));a[abs(a)<.5]=0
        k=min(n,p)+2 if large else 1
        mode=2 if (power+trans+large)%2==0 else 1 if seed>2**31-1 else 0
        yield dict(seed=seed,n=n,p=p,k=k,power=power,extra=extra,norm=norm,trans=trans,
            flip=(power+trans+storage)%2,storage=storage,mode=mode,warm=int(mode==2),kind='random'),a
    for (n,p),trans,storage,power in itertools.product([(0,5),(5,0),(0,0)],[-1,0,1],[0,1],[0,3]):
        yield dict(seed=42,n=n,p=p,k=3,power=power,extra=2,norm='auto',trans=trans,
            flip=int(n>0),storage=storage,mode=2,warm=1,kind='empty'),np.zeros((n,p))
    for kind,k,(power,norm),trans,storage in itertools.product(
            ['zero','rank2','repeated'],[1,3,12],[(0,'none'),(3,'QR')],[-1,0,1],[0,1]):
        rng=np.random.RandomState(73);a=rng.normal(size=(11,2))@rng.normal(size=(2,8))
        if kind=='zero':a[:]=0
        if kind=='repeated':a=np.eye(11,8)
        yield dict(seed=7,n=11,p=8,k=k,power=power,extra=2,norm=norm,trans=trans,
            flip=1,storage=storage,mode=2,warm=1,kind=kind),a
    for trans,power,k in itertools.product([-1,0,1],[0,3],[1,11]):
        ptr=np.arange(0,7*5+1,5);cols=np.tile([4,1,4,0,3],7)
        data=np.random.RandomState(91).normal(size=len(cols));data[::5]=0
        a=csr_matrix((data,cols,ptr),shape=(7,6))
        yield dict(seed=4294967295,n=7,p=6,k=k,power=power,extra=2,norm='LU',trans=trans,
            flip=1,storage=2,mode=2,warm=1,kind='raw_csr'),a
    for storage in [0,1]:
        yield dict(seed=0,n=7,p=3,k=2,power=-1,extra=10,norm='auto',trans=-1,
            flip=1,storage=storage,mode=3,warm=0,kind='default_seed'),np.arange(21.).reshape(7,3)
    for (n,p),trans,storage,seed in itertools.product([(41,17),(17,41)],[-1,0,1],[0,1],[42,4294967295]):
        # One component is below 10% of the smaller dimension: Source auto=7.
        yield dict(seed=seed,n=n,p=p,k=1,power=-1,extra=3,norm='auto',trans=trans,
            flip=1,storage=storage,mode=2 if seed==42 else 1,warm=int(seed==42),kind='auto7'),np.random.RandomState(341+n+p).normal(size=(n,p))

def payload(c,a):
    lines=[' '.join(str(c[k]) for k in ['n','p','k','power','storage','mode','warm','seed','extra','trans','flip']),c['norm']]
    if c['storage']==2:
        lines += [str(a.nnz),' '.join(map(str,a.indptr+1)),' '.join(map(str,a.indices+1)),
                  ' '.join(format(v,'.17g') for v in a.data)]
    else:lines += [' '.join(format(v,'.17g') for v in row) for row in a]
    return '\n'.join(lines)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--profile',required=True);args=ap.parse_args()
    exe=args.executable.resolve();digest=sha(exe);checks=[];configs=[];certificates=[];signs=[];values=0;errors={}
    def passed(index,field):checks.append(dict(fixture=index,field=field,passed=True))
    for index,(c,a) in enumerate(fixtures()):
        source_a=a if c['storage'] in [0,2] else csr_matrix(a)
        rng=np.random.RandomState(c['seed'])
        if c['mode']==2:rng.normal(size=c['warm'])
        su,ss,sv=randomized_svd(source_a,c['k'],n_oversamples=c['extra'],
            n_iter='auto' if c['power']==-1 else c['power'],power_iteration_normalizer=c['norm'],
            transpose='auto' if c['trans']==-1 else bool(c['trans']),flip_sign=bool(c['flip']),
            random_state=rng if c['mode']==2 else c['seed'])
        run=subprocess.run([str(exe)],input=payload(c,a),text=True,capture_output=True)
        assert run.returncode==0,(index,c,run.stdout,run.stderr)
        lines=iter(run.stdout.splitlines());actual={}
        for key in ['u','s','vt']:
            name,n,k=next(lines).split();n,k=int(n),int(k);assert name==key
            actual[key]=np.array([list(map(float,next(lines).split())) for _ in range(n)]).reshape(n,k)
        u,s,v=actual['u'],actual['s'].ravel(),actual['vt'];k=len(s)
        assert u.shape==su.shape and s.shape==ss.shape and v.shape==sv.shape,(index,c,'shapes')
        passed(index,'shapes');values+=u.size+s.size+v.size
        np.testing.assert_allclose(s,ss,atol=2.e-9,rtol=2.e-9,err_msg=str((index,c,'spectrum')))
        errors['spectrum']=max(errors.get('spectrum',0.),float(np.max(abs(s-ss),initial=0.)));passed(index,'spectrum')
        for key,gram in [('left_orthogonality',u.T@u),('right_orthogonality',v@v.T)]:
            error=float(np.max(abs(gram-np.eye(k)),initial=0.));assert error<3.e-10,(index,c,key,error)
            errors[key]=max(errors.get(key,0.),error);passed(index,key)
        dense=a.toarray() if c['storage']==2 else a
        rank=np.linalg.matrix_rank(dense) if dense.size else 0
        if c['kind']=='repeated' or k>rank:
            reconstruction=(u*s)@v;reference=(su*ss)@sv
            if c['kind']=='repeated':
                bound=2.e-9;native_error=abs(np.linalg.norm(dense-reconstruction)-np.sqrt(max(0,rank-k)))
                source_error=abs(np.linalg.norm(dense-reference)-np.sqrt(max(0,rank-k)))
                residual=np.linalg.norm(dense.T@u-v.T*s)
                assert residual<bound,(index,c,'repeated triplet residual',residual)
            else:
                bound=2.e-9;scale=max(1.,np.linalg.norm(dense))
                native_error=np.linalg.norm(dense-reconstruction)/scale
                source_error=np.linalg.norm(dense-reference)/scale
            assert max(native_error,source_error)<bound,(index,c,'nonunique certificate',native_error,source_error)
            certificates.append(dict(fixture=index,kind=c['kind'],rank=int(rank),width=k,
                native_error=float(native_error),source_error=float(source_error),bound=bound,passed=True))
            passed(index,'nonunique_factor_certificate')
        else:
            align=np.where(np.sum(u*su,axis=0)<0,-1.,1.) if not c['flip'] else np.ones(k)
            if not c['flip']:signs.append(dict(fixture=index,signs=align.tolist(),reason='backend SVD sign convention'))
            for name,got,want in [('left',u*align,su),('right',v*align[:,None],sv)]:
                np.testing.assert_allclose(got,want,atol=2.e-8,rtol=2.e-8,err_msg=str((index,c,name)))
                errors[name]=max(errors.get(name,0.),float(np.max(abs(got-want),initial=0.)));passed(index,name)
        if c['mode']==2:
            for field,want in [('normal',rng.normal(size=4)),('uniform',rng.uniform(size=4)),
                                ('raw',rng.randint(0,2**32,size=4,dtype=np.uint32))]:
                got=np.array(list(map(int if field=='raw' else float,next(lines).split())))
                np.testing.assert_array_equal(got,want,err_msg=str((index,c,field)));passed(index,field)
        assert next(lines,None) is None;configs.append(c)
        if (index+1)%100==0:print(index+1,'public randomized SVD fixtures passed',flush=True)
    assert sha(exe)==digest;source=Path(sklearn.__file__).parent
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,
        fixtures=len(configs),comparison_groups=len(checks),factor_values=values,configurations=configs,checks=checks,
        nonunique_factor_certificates=certificates,unflipped_sign_alignments=signs,max_errors=errors,
        rng_continuations_exact=True,sklearn=sklearn.__version__,numpy=np.__version__,
        executable_sha256=digest,validator_sha256=sha(__file__),source_sha256={'utils/extmath.py':sha(source/'utils/extmath.py')}),indent=2)+'\n')
    print(len(configs),'fixtures /',len(checks),'public randomized SVD groups passed',flush=True)

if __name__=='__main__':main()
