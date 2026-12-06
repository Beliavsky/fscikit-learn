"""Audit callable diffusion builds, stable oracles, IEEE/storage identities and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def canonical(obj):return json.dumps(obj,sort_keys=True,allow_nan=True)


def independent(records):
    from compare_callable_diffusion import affinity
    rng=np.random.RandomState(47);x=rng.normal(scale=.5,size=(8,2));q=rng.normal(scale=.5,size=(3,2))
    x[abs(x)<.2]=0;q[abs(q)<.2]=0;y=np.array([-7,-1,11,-1,4,-1,-1,11]);classes=np.unique(y[y!=-1])
    initial=np.zeros((8,3))
    for row,label in enumerate(y):
        if label!=-1:initial[row,np.flatnonzero(classes==label)[0]]=1
    errors={};counts=dict(configurations=0,sparse_graphs=0,duplicate_diagonal_graphs=0,nonfinite_distributions=0)
    def check(name,a,b,exact=False):
        a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape,(name,a.shape,b.shape)
        assert np.array_equal(a,b) if exact else np.allclose(a,b,rtol=3e-8,atol=3e-8,equal_nan=True),(name,a,b)
        finite=np.isfinite(a)&np.isfinite(b)
        errors[name]=max(errors.get(name,0.),float(np.max(abs(a[finite]-b[finite]),initial=0)))
    with np.errstate(all='ignore'):
        for record in records:
            c=record['config'];native=record['native'];graph=affinity(x,x,c['kind'],c['output'])
            if sp.issparse(graph):
                counts['sparse_graphs']+=1;degree=np.asarray(graph.sum(axis=0)).ravel()
                if c['family']:
                    # Independent construction, without sklearn or csgraph.laplacian.
                    degree-=graph.diagonal();scale=np.where(degree==0,1,np.sqrt(degree))
                    graph=graph.tocoo(copy=True);graph.data=graph.data/scale[graph.row]/scale[graph.col]
                    graph.setdiag(0);graph=graph.tocsr()
                    if c['output']==4:counts['duplicate_diagonal_graphs']+=1
                else:
                    graph=graph.copy();graph.data/=degree[0]
            else:
                graph=graph.copy()
                if c['family']:
                    np.fill_diagonal(graph,0);degree=graph.sum(axis=0);scale=np.where(degree==0,1,np.sqrt(degree))
                    graph=graph/scale[None,:]/scale[:,None];np.fill_diagonal(graph,0)
                else:graph/=graph.sum(axis=0)[:,None]
            current=initial.copy();previous=np.zeros_like(current);iterations=c['limit']
            fixed=initial*(1-c['alpha']) if c['family'] else initial
            for index in range(c['limit']):
                if np.sum(abs(current-previous))<1e-6:iterations=index;break
                previous=current.copy();current=graph@previous
                if c['family']:current=current*c['alpha']+fixed
                else:
                    divisor=current.sum(axis=1,keepdims=True);divisor[divisor==0]=1;current/=divisor
                    current[y!=-1]=fixed[y!=-1]
            divisor=current.sum(axis=1,keepdims=True);divisor[divisor==0]=1;current/=divisor
            check('distributions',current.ravel(),native['distributions'])
            check('metadata',[2,3,iterations,int(iterations<c['limit'])],native['metadata'],True)
            check('transduction',classes[np.argmax(current,axis=1)],native['transduction'],True)
            weights=affinity(x,q,c['kind'],c['output']);prob=weights.T@current;prob/=prob.sum(axis=1,keepdims=True)
            check('probabilities',prob.ravel(),native['probabilities'])
            prediction=classes[np.argmax(prob,axis=1)]
            check('predictions',prediction,native['predictions'],True)
            check('weighted_score',[np.sum(np.arange(1,4)*(prediction==[-7,11,-7]))/6],native['score'])
            check('callback_trace',[4,8,8,8,3,8,3,8,3],native['trace'],True)
            counts['configurations']+=1
            counts['nonfinite_distributions']+=int(np.count_nonzero(~np.isfinite(current)))
    assert counts['configurations']==960 and counts['duplicate_diagonal_graphs']==128,counts
    return dict(counts=counts,max_absolute_errors=errors,
                method='Independent NumPy/SciPy CSR diffusion iteration, normalization and induction; shared affinity fixture function; no sklearn estimator or scipy csgraph Laplacian calls')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/callable_diffusion'
    cleanup=read(out/'cleanup.json') if a.after_cleanup else None
    deleted={r['path']:r for r in cleanup['executables']} if cleanup else {};binaries={}
    def artifact(path,digest):
        if path in deleted:
            assert not Path(path).exists() and deleted[path]['sha256']==digest,path
        else:assert sha(path)==digest,path
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    assert sha(out/'package.log')==package['log_sha256']
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    snapshot=read(out/'snapshot.json');assert len(snapshot)==290
    for path,r in snapshot.items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    for path,r in read(out/'consumer_artifacts.json').items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    symbols=read(out/'package_symbols.json');assert symbols['verified'] and sha(symbols['archive'])==symbols['archive_sha256']
    before=out/'pre_diagonal_fix';old_package=read(before/'package.json');assert old_package['passed']
    assert sha(before/'package.log')==old_package['log_sha256']
    assert sha(before/'sklearn_semi_supervised.f90')==old_package['inputs_sha256'][str(root/'src/sklearn_semi_supervised.f90')]
    for r in read(before/'snapshot.json').values():assert sha(before/'deps_fresh'/Path(r['copy']).name)==r['sha256']
    failed=read(before/'diagnostic_expanded.json');assert len(failed['failures'])==80
    reference=read(out/'diagnostic_corrected.json');assert reference['configurations']==960 and not reference['failures']
    oracle=lambda report:canonical([dict(config=r['config'],source=r['source']) for r in report['records']])
    assert oracle(failed)==oracle(reference)
    initial=read(out/'attempt1/diagnostic.json');assert initial['configurations']==576 and not initial['failures']
    indexed={canonical(r['config']):canonical(r['source']) for r in reference['records']}
    assert all(indexed[canonical(r['config'])]==canonical(r['source']) for r in initial['records'])
    terminal=read(out/'profiles_terminal.json');assert terminal==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==7 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==9 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        reports={}
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];reports[key]=read(r['path'])
        callbacks=reports['callbacks'];assert callbacks['configurations']==960 and not callbacks['failures'] and oracle(callbacks)==oracle(reference)
        assert callbacks['atol']==callbacks['rtol']==3e-8
        for path,digest in callbacks['inputs_sha256'].items():artifact(path,digest)
        sparse=reports['sparse'];assert sparse['verification_complete'] and not sparse['differences']
        assert all(r['passed'] for r in sparse['source_rejections'])
        guards=reports['old_guards'];assert all(r['passed'] for r in guards['checks']) and len(guards['checks'])==11
        graph=reports['graph'];assert all(r['passed'] for r in graph['checks']) and len(graph['checks'])==120
        memory=read(data['memory']['path']);assert sha(data['memory']['path'])==data['memory']['sha256'] and memory['passed']
        assert memory['executable_sha256']==data['binaries']['test_callable_diffusion']['sha256']
        assert memory['dense_design_bytes']==80000000000000 and memory['full_sized_temporary_bytes']==800000000
        summary[profile]=dict(native_programs=7,new_rejection_guards=9,configurations=960,independent=independent(callbacks['records']),
                              sparse_fixtures=sparse['fixtures'],sparse_groups=sparse['passed_groups'],paired_query_rejections=len(sparse['source_rejections']),
                              graph_groups=120,older_guards=11,peak_working_set_bytes=memory['peak_working_set_bytes'])
    work=Path((out/'workspace.txt').read_text().strip()).resolve()
    expected={'reference_callable_diffusion_driver.exe','reference_callable_diffusion_driver_v2.exe','reference_callable_diffusion_driver_v3.exe',
              'test_callable_diffusion.exe','test_callable_diffusion_v3.exe'}
    paths=[Path(p) for p in deleted if Path(p).parent==work] if cleanup else list(work.glob('*.exe'))
    assert {p.name for p in paths}==expected
    for p in paths:
        digest=deleted[str(p)]['sha256'] if cleanup else sha(p);binaries[str(p)]=digest;artifact(str(p),digest)
    for report in [initial,failed,reference]:
        for path,digest in report['inputs_sha256'].items():
            if path.endswith('.exe'):artifact(path,digest);assert binaries[path]==digest
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        if path=='src/sklearn_semi_supervised.f90':continue
        old=subprocess.run(['git','show','d33bf88:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==286
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_callable_diffusion.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,baseline='d33bf88',unchanged_native_sources=unchanged,baseline_comparison='Git blobs with CRLF normalized to LF',
        executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Callable diffusion verification PASS: stable 576/960 Source oracles, two profiles, independent iteration/induction identities, 286 unchanged sources',flush=True)


if __name__=='__main__':main()
