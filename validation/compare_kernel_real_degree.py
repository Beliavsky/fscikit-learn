"""KernelPCA real degree, filtered controls and preimages against installed sklearn."""
from pathlib import Path
import argparse, hashlib, itertools, json, os, subprocess, warnings
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.decomposition import KernelPCA
from compare_kernel_sparse import raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--suite', choices=['real-degree','callbacks'], default='real-degree')
    args = ap.parse_args()
    records = []
    configs = [dict(degree=d, solver=e, train=s, query=t, inverse=False, kernel=2,
                    gamma=.4, coef0=1., alpha=.3)
               for d,e,s,t in itertools.product([0., .5, 1., 1.5, 2., 2.5, 3.75], range(2), range(3), range(3))]
    configs += [dict(degree=d, solver=e, train=0, query=t, inverse=True, kernel=2,
                     gamma=g, coef0=1., alpha=a)
                for d,e,t,g,a in itertools.product([1.5, 2.5, 3.75], range(2), range(3), [-1., .4], [.1, .7])]
    # Degree is validated even when pairwise_kernels filters it from another metric.
    configs += [dict(degree=d, solver=0, train=s, query=0, inverse=False, kernel=k,
                     gamma=.4, coef0=1., alpha=.3)
                for d,s,k in itertools.product([-1., float('nan'), float('inf'), -float('inf')], range(3), [0,1,2,3,5])]
    configs += [dict(degree=2.5, solver=0, train=s, query=t, inverse=False, kernel=k,
                     gamma=.4, coef0=1., alpha=.3)
                for s,t,k in itertools.product(range(3), range(3), [0,1,3,5])]
    if args.suite=='callbacks':
        base=dict(degree=2.5,coef0=1.,alpha=.3,inverse=False)
        configs=[dict(base,kernel=k,solver=e,train=s,query=t,gamma=g)
                 for k,e,s,t,g in itertools.product(range(9,16),range(2),range(3),range(3),[-1.,0.,.4])]
        configs += [dict(base,kernel=k,solver=e,train=0,query=t,gamma=-1.,inverse=True,callback_scale=scale)
                    for k,e,t,scale in itertools.product(range(9,15),range(2),range(3),[.1,.7])]
        configs += [dict(base,kernel=k,solver=e,train=s,query=0,gamma=.4,components=c)
                    for k,e,s,c in itertools.product(range(9,15),range(2),[0,1],[0,11])]
        configs += [dict(base,kernel=k,solver=0,train=s,query=t,gamma=.4,**{sign:True})
                    for k,s,t,sign in itertools.product([10,11,12],range(3),range(3),['negative_train','negative_query'])]
        configs += [dict(base,kernel=k,solver=e,train=s,query=0,gamma=.4,components=0)
                    for k,e,s in itertools.product([16,17,18],range(2),range(3))]
        configs += [dict(base,kernel=k,solver=0,train=s,query=t,gamma=.4)
                    for k,s,t in itertools.product([6,7,8],range(3),range(3))]
        configs += [dict(base,kernel=k,solver=e,train=s,query=0,gamma=.4,inverse=True)
                    for k,e,s in itertools.product([9,10,13],range(2),[1,2])]
        configs += [dict(base,kernel=9,solver=0,train=s,query=0,gamma=.4,degree=d)
                    for s,d in itertools.product(range(3),[-1.,float('nan'),float('inf'),-float('inf')])]
        configs += [dict(base,kernel=k,solver=e,train=s,query=t,gamma=.4,query_high=True)
                    for k,e,s,t in itertools.product([19,20],range(2),range(3),range(3))]
    names = ['linear', 'rbf', 'poly', 'cosine', 'precomputed', 'sigmoid',
             'laplacian', 'additive_chi2', 'chi2']
    rng = np.random.RandomState(3081)
    x = rng.uniform(0., .6, size=(11,3)); q = rng.uniform(0., .6, size=(4,3))
    x[x < .2] = 0; q[q < .2] = 0; x[0] = 0
    for index,c in enumerate(configs):
        design=x.copy(); target=q.copy()
        if c.get('negative_train'): design[1,0]=-1
        if c.get('negative_query'): target[0,0]=-1
        if c.get('query_high'): target[0,0]=1
        components=c.get('components',2)
        encode = lambda a,s: a if s==0 else csr_matrix(a) if s==1 else raw(a)
        train, query = encode(design,c['train']), encode(target,c['query'])
        # Two latent components versus three original features also checks that
        # gamma=None inverse fitting reuses fitted gamma_, rather than 1/2.
        text = f"11 3 4 {components} {c['kernel']} {c['solver']} {c['train']} {c['query']}\n"
        text += '\n'.join(' '.join(format(v,'.17g') for v in row) for row in np.vstack([design,target]))+'\n'
        text += ' '.join(format(c[k],'.17g') for k in ['degree','gamma','coef0','alpha'])+f" {int(c['inverse'])}\n"
        if c['kernel']>=9: text+=format(c.get('callback_scale',.4),'.17g')+'\n'
        inp, out = args.report.with_suffix('.in'), args.report.with_suffix('.out')
        inp.write_text(text)
        proc = subprocess.run([str(args.executable),str(inp),str(out)], capture_output=True,text=True)
        source, native, differences, error = {}, {}, [], None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                def callback(a,b,scale,power,offset):
                    # Explicitly mirror the native binding's dense row vectors.
                    u=np.asarray(a.toarray() if hasattr(a,'toarray') else a).ravel()
                    v=np.asarray(b.toarray() if hasattr(b,'toarray') else b).ravel()
                    k=c['kernel']
                    if k==9: return np.dot(u,v)
                    if k==10: return np.exp(-scale*np.abs(u-v).sum())
                    if k in [11,12]:
                        if np.any(u<0) or np.any(v<0):raise ValueError('callback requires nonnegative rows')
                        den=u+v; val=-np.divide((u-v)**2,den,out=np.zeros_like(den),where=den!=0).sum()
                        return np.exp(scale*val) if k==11 else val
                    if k==13:return np.power(scale*np.dot(u,v)+offset,power)
                    if k==14:return np.dot(u,v)+offset
                    if k==15:return np.dot(u,v)+offset+scale*(u.sum()-v.sum())
                    if k==16:return np.nan
                    if k==17:return np.inf
                    if k==18:return -np.dot(u,v)
                    if k in [19,20]:
                        return (np.nan if k==19 else np.inf) if u[0]>.9 else np.dot(u,v)+1
                    raise AssertionError(k)
                kernel=callback if c['kernel']>=9 else names[c['kernel']]
                params=dict(scale=c.get('callback_scale',.4),power=c['degree'],offset=c['coef0']) if c['kernel']>=9 else None
                m = KernelPCA(n_components=None if components==0 else components,kernel=kernel,kernel_params=params,degree=c['degree'],
                              gamma=None if c['gamma']==-1 else c['gamma'],coef0=c['coef0'],
                              alpha=c['alpha'],fit_inverse_transform=c['inverse'],
                              eigen_solver='randomized' if c['solver'] else 'dense',iterated_power=1,random_state=42)
                z = m.fit_transform(train); t = m.transform(query)
                source = dict(values=m.eigenvalues_, fit=z.ravel(order='F'),query=t.ravel(order='F'),
                              controls=np.array([c['degree'],m.gamma_]))
                if c['inverse']:
                    source.update(inverse=m.inverse_transform(t).ravel(order='F'),dual=m.dual_coef_.ravel(order='F'))
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        if proc.returncode==0 and error is None:
            lines = out.read_text().splitlines()
            if len(lines)!=(8 if c['inverse'] else 6):
                differences.append('output_length')
            else:
                if int(lines[0])!=len(source['values']): differences.append('component_count')
                for key,line in [('values',lines[1]),('fit',lines[2]),('query',lines[3]),('controls',lines[5])]+(
                        [('inverse',lines[6]),('dual',lines[7])] if c['inverse'] else []):
                    native[key] = np.fromstring(line,sep=' ')
                    if native[key].shape!=source[key].shape or not np.allclose(native[key],source[key],rtol=3e-7,atol=3e-7):
                        differences.append(key)
                native['metadata'] = np.fromstring(lines[4],sep=' ',dtype=int)
                if not np.array_equal(native['metadata'],[3,11,int(c['train']>0),int(c['train']==0),int(c['train']>0)]):
                    differences.append('metadata')
        elif (proc.returncode==0)!=(error is None):
            differences.append('acceptance')
        if proc.returncode not in [0,1] or proc.returncode==1 and 'fscikit-learn:' not in proc.stdout:
            differences.append('abnormal_native_exit')
        records.append(dict(index=index,config=c,input=text,source={k:v.tolist() for k,v in source.items()},
                            source_error=error,native={k:v.tolist() for k,v in native.items()},
                            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,differences=differences))
    root = Path(sklearn.__file__).parent
    report = dict(sklearn=sklearn.__version__,suite=args.suite,configurations=len(records),accepted=sum(r['source_error'] is None for r in records),
                  paired_rejections=sum(r['source_error'] is not None and r['returncode']==1 and not r['differences'] for r in records),
                  failures=[r['index'] for r in records if r['differences']],records=records,
                  source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest()
                                 for p in ['decomposition/_kernel_pca.py','metrics/pairwise.py']})
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('KernelPCA',args.suite,report['configurations'],'configurations, failures:',report['failures'],flush=True)
    raise SystemExit(bool(report['failures']))


if __name__=='__main__':
    main()
