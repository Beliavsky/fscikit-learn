"""Constrained CART/ExtraTree split geometry, clipping, paths and pruning vs sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,sys
import numpy as np
import compare_tree_missing as adapter


def fixtures(quick=False):
    criteria=adapter.CRITERIA+[(1,'absolute_error')]
    grid=itertools.product([7] if quick else [0,7,42],[(23,3)] if quick else [(23,3),(14,1)],
        range(2 if quick else 4),criteria[:1]+criteria[3:4] if quick else criteria,range(3),range(3),range(3))
    for seed,(n,p),pattern,(kind,criterion),offset,setting,scheme in grid:
        rng=np.random.RandomState(seed+13*pattern);x=rng.normal(size=(n,p))
        if pattern==1:x=np.round(x,1)
        if pattern==2:x=rng.randint(0,3,(n,p)).astype(float)
        if pattern==3:x[:,0]=1
        y=2*x[:,0]+rng.normal(size=n)
        if p>1:y-=x[:,1]
        if pattern==1:y=rng.normal(size=n)
        if pattern==2:y=rng.randint(0,5,n).astype(float)
        if kind==0:y=np.where(y>np.median(y),9,-3)
        elif criterion=='poisson':y=np.exp(np.clip(y/3,-3,3))
        constraints=np.resize([1,-1,0],p)*([0,1,-1][scheme])
        query=np.vstack([x[:5],rng.normal(size=(7,p))])
        w=rng.uniform(.3,2,n)
        if setting==2:w[::5]=-.1;w[::7]=0
        c=dict(seed=seed,n=n,p=p,q=1,pattern=pattern,kind=kind+2*offset,criterion=criterion,
            budget=[0,6,2][setting],leaf=2 if setting==2 else 1,nf=1 if setting==2 else 0,
            weighted=setting!=1,alpha=.01 if setting==2 else 0.,fraction=.05 if setting==2 else 0.,
            monotonic=constraints.tolist(),scheme=scheme)
        yield c,x,y[:,None],query,w
    if quick:return
    for seed,(kind,criterion),offset,pattern,budget in itertools.product([7,42],criteria,range(3),range(3),[0,5]):
        n,p=41,4;rng=np.random.RandomState(seed);x=rng.normal(size=(n,p))
        y=rng.normal(size=n)+x[:,0]-x[:,1]
        w=rng.uniform(.1,2,n)
        if pattern==0:w[:]=0
        if pattern==1:y[:]=2
        if kind==0:y=np.where(y>np.median(y),9,-3)
        elif criterion=='poisson':y=np.exp(y/3)
        c=dict(seed=seed,n=n,p=p,q=1,pattern=4+pattern,kind=kind+2*offset,criterion=criterion,
            budget=budget,leaf=1,nf=0,weighted=True,alpha=0.,fraction=0.,depth=12,
            monotonic=[1,-1,1,-1],scheme=1)
        if kind==0 and pattern==1:c['single_class_reference_unsafe']=True
        if criterion=='absolute_error' and pattern==0:c['empty_mae_reference_unsafe']=True
        yield c,x,y[:,None],x[:9],w


def main():
    if '--source-one' in sys.argv:
        payload=json.loads(sys.stdin.read())
        c=payload['config'];args=[np.asarray(a) for a in payload['arrays']]
        for _ in range(payload.get('repeat',1)):
            result=adapter.source(c,*args)
            print(json.dumps({k:np.asarray(v).tolist() for k,v in result.items()}),flush=True)
        return
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args()
    cases=list(fixtures(a.quick));single=[case for case in cases if case[0].get('single_class_reference_unsafe',False)]
    empty=[case for case in cases if case[0].get('empty_mae_reference_unsafe',False)]
    adapter.fixtures=lambda:(case for case in cases if not
        (case[0].get('single_class_reference_unsafe',False) or case[0].get('empty_mae_reference_unsafe',False)))
    sys.argv=[str(Path(__file__)),'--executable',str(a.executable),'--report',str(a.report)]
    try:adapter.main()
    except SystemExit as error:
        if error.code not in (None,0):raise
    d=json.loads(a.report.read_text());d['monotonic']=True;d['quick']=a.quick
    d['monotonic_validator_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identities=[]
    if single or empty:
        special=single+empty
        payload=str(len(special))+'\n'+''.join(adapter.wire(*case) for case in special)
        p=subprocess.run([str(a.executable.resolve()),'monotonic'],input=payload,text=True,capture_output=True)
        assert p.returncode==0,p.stderr
        chunks=p.stdout.split('END');assert len(chunks)==len(special)+1
        for (c,x,y,q,w),chunk in zip(special,chunks):
            rows=iter(chunk.strip().splitlines());read=lambda:np.fromstring(next(rows),sep=' ')
            np.testing.assert_array_equal(read(),[1,0,1]);node=read()
            is_single=c.get('single_class_reference_unsafe',False)
            np.testing.assert_array_equal(node[[0,1,2,4]],[0,0,0,c['n'] if is_single else 0])
            np.testing.assert_allclose(node[5],np.sum(w),rtol=5e-11,atol=5e-12)
            np.testing.assert_allclose(node[6],0 if is_single else np.nan,atol=5e-12)
            np.testing.assert_allclose(read(),[1. if is_single else np.nan],atol=5e-12)
            np.testing.assert_allclose(read(),np.full(len(q),y[0,0] if is_single else np.nan))
            np.testing.assert_array_equal(read(),np.ones(len(q)))
            np.testing.assert_allclose(read(),np.zeros(c['p']) if is_single else np.full(c['p'],np.nan))
            if is_single:
                np.testing.assert_array_equal(read(),[y[0,0]])
                np.testing.assert_allclose(read(),np.ones(len(q)),atol=5e-12)
            np.testing.assert_array_equal(read(),np.arange(len(q)+1)+1)
            np.testing.assert_array_equal(read(),np.ones(len(q)))
            np.testing.assert_array_equal(read(),[0.]);np.testing.assert_allclose(read(),[0. if is_single else np.nan],atol=5e-12)
            assert next(rows,None) is None
            identities.append(dict(config=c,oracle='single_class_root_identity' if is_single else 'empty_mae_quiet_nan',passed=True,
                                   source_parity_claimed=False))
    d['native_root_identities']=identities
    if not a.quick:
        probes=[]
        for c,*args in [single[0],empty[0]]:
            payload=json.dumps(dict(config=c,arrays=[np.asarray(x).tolist() for x in args],repeat=20))
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--source-one'],
                             input=payload,text=True,capture_output=True)
            probes.append(dict(config=c,returncode=p.returncode,attempted_repeats=20,
                completed_records=len(p.stdout.splitlines()),
                stdout_sha256=hashlib.sha256(p.stdout.encode()).hexdigest(),
                stderr_sha256=hashlib.sha256(p.stderr.encode()).hexdigest(),used_for_numeric_parity=False))
        d['unsafe_reference_probes']=probes
    import sklearn
    source=Path(sklearn.__file__).parent/'tree/_tree.pyx'
    d['missing_source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
    a.report.write_text(json.dumps(d,indent=2)+'\n')
    print(len(identities),'independent root identities; unsafe source probe codes:',
          [p['returncode'] for p in d.get('unsafe_reference_probes',[])],flush=True)


if __name__=='__main__':main()
