"""Strict raw-input statistics and projections for randomized TruncatedSVD."""
from pathlib import Path
import argparse,itertools,json,os,subprocess,warnings
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.decomposition import TruncatedSVD
from compare_truncated_sparse import raw_duplicates,csr_payload
from compare_gp_kernels import block

def fixtures():
    # Two explicit regression witnesses are also the previous-module gate.
    yield dict(n=30,p=8,seed=7,power=3,extra=10,norm=0,storage=2,zero=False)
    yield dict(n=17,p=5,seed=7,power=3,extra=10,norm=0,storage=0,zero=True)
    for shape,seed,power,extra,norm,storage in itertools.product(
            [(30,8),(8,30),(1,8),(96,12),(12,96),(64,16)],[0,7],[0,3],[2,10],range(3),range(4)):
        yield dict(n=shape[0],p=shape[1],seed=seed,power=power,extra=extra,norm=norm,storage=storage,zero=False)
    for seed,power,norm,storage in itertools.product([0,7],[0,3],range(3),range(4)):
        yield dict(n=17,p=5,seed=seed,power=power,extra=10,norm=norm,storage=storage,zero=True)

def run(executable,destination,baseline=False):
    assert sklearn.__version__=='1.6.1'
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    cases=list(fixtures());cases=cases[:2] if baseline else cases
    report=dict(status='running',configurations=0,checks=[],failures=[],maximum_absolute_error=0.,baseline=baseline)
    def save():destination.write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(cases):
        n,p=c['n'],c['p'];k=min(2,n);rng=np.random.RandomState(19+n+p)
        values=rng.normal(size=(n,p));values[values<0]=0
        query=rng.normal(size=(4,p));query[query<0]=0
        if c['zero']:values[:]=0;query[:]=0
        storage=c['storage']
        if storage==0:x=values;q=query
        else:
            x=sp.csr_matrix(values);q=sp.csr_matrix(query)
            if storage>=2:x=raw_duplicates(x);q=raw_duplicates(q)
        source_x=x.tocsc() if storage==3 else x
        source_q=q.tocsc() if storage==3 else q
        model=TruncatedSVD(n_components=k,random_state=c['seed'],n_iter=c['power'],
            n_oversamples=c['extra'],power_iteration_normalizer=['auto','none','LU'][c['norm']])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');z=model.fit_transform(source_x)
            t=model.transform(source_q);train=model.transform(source_x);inverse=model.inverse_transform(t)
        header=[0 if storage==0 else (2 if storage==3 else 1),n,p,4,k,1,c['power'],c['extra'],c['norm'],c['seed']]
        payload=' '.join(map(str,header))+'\n'
        if storage==0:
            payload+=''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,q])
        else:payload+=csr_payload(x)+csr_payload(q)
        proc=subprocess.run([str(executable)],input=payload,capture_output=True,text=True)
        prefix=destination.parent/(destination.stem+'_case_'+str(number))
        prefix.with_suffix('.in').write_text(payload);prefix.with_suffix('.out').write_text(proc.stdout)
        prefix.with_suffix('.stderr').write_text(proc.stderr)
        assert proc.returncode==0,(number,c,proc.stdout,proc.stderr)
        rows=iter(proc.stdout.splitlines())
        names=['components','singular','variance','ratio','metadata','fit','train','query','inverse','unchanged']
        actual={name:block(rows) for name in names};assert next(rows,None) is None
        expected=dict(singular=model.singular_values_,variance=model.explained_variance_,ratio=model.explained_variance_ratio_,
            metadata=np.array([model.n_components,p]),fit=z,train=train,query=t,inverse=inverse,unchanged=np.array([1.]))
        # The zero matrix has no unique component basis. Its statistics and all
        # zero-query responses are still compared directly, including NaNs.
        if not c['zero']:expected['components']=model.components_
        else:
            np.testing.assert_allclose(actual['components']@actual['components'].T,np.eye(k),rtol=3e-8,atol=3e-8)
        differences=[];maximum=0.
        for name,want in expected.items():
            got=actual[name];want=np.asarray(want)
            if got.shape!=want.shape or not np.allclose(got,want,rtol=3e-8,atol=3e-8,equal_nan=True):differences.append(name)
            if got.shape==want.shape:
                finite=np.isfinite(got)&np.isfinite(want)
                maximum=max(maximum,float(np.max(abs(got[finite]-want[finite]),initial=0.)))
        evidence={name:np.asarray(v).tolist() for name,v in expected.items()}
        prefix.with_suffix('.expected.json').write_text(json.dumps(evidence))
        check=dict(case=number,config=c,differences=differences,maximum_absolute_error=maximum)
        report['checks'].append(check)
        if differences:report['failures'].append(check)
        report['configurations']+=1;report['maximum_absolute_error']=max(report['maximum_absolute_error'],maximum);save()
    if baseline:
        assert len(report['failures'])==2 and all(x['differences']==['ratio'] for x in report['failures']),report['failures']
        report['status']='expected_previous_failure'
    else:
        report['status']='passed' if not report['failures'] else 'failed';save()
        assert not report['failures'],report['failures'][:3]
    save();print(json.dumps({k:v for k,v in report.items() if k not in ['checks','failures']}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--baseline',action='store_true');args=parser.parse_args();run(args.executable,args.report,args.baseline)
