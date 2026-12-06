"""Audit callable GP optimizer package, fixed-input profiles and independent identities."""
from pathlib import Path
import argparse,hashlib,json,subprocess,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def independent(records):
    from compare_gp_callable import arrays
    errors={};counts=dict(fits=0,objectives=0,gradients=0)
    def check(name,a,b):
        a,b=np.asarray(a),np.asarray(b)
        assert a.shape==b.shape,(name,a.shape,b.shape)
        assert np.allclose(a,b,rtol=3e-6,atol=3e-6,equal_nan=True),(name,a,b)
        finite=np.isfinite(a)&np.isfinite(b)
        errors[name]=max(errors.get(name,0.),float(np.max(abs(a[finite]-b[finite]),initial=0)))
    for record in records:
        c=record['config'];v=record['native']
        # Independently reconstruct selection, including first-NaN argmin.
        if v['runs']:
            heads=len(v['theta']);runs=len(v['runs'])//heads
            for head in range(heads):
                group=v['runs'][head*runs:(head+1)*runs]
                selected=int(np.argmin([r['minimum'] for r in group]))
                check('selected_theta',v['theta'][head],group[selected]['point'])
            check('cached_lml',v['lml'],np.mean([-np.min([r['minimum'] for r in v['runs'][h*runs:(h+1)*runs]]) for h in range(heads)]))
        if c['family']!=0:
            continue
        x,y,q,_=arrays(c)
        mean=np.mean(y,axis=0) if c['warm'] else np.zeros(y.shape[1])
        scale=np.std(y,axis=0) if c['warm'] else np.ones(y.shape[1]);y=(y-mean)/scale
        def covariance(a,b,t):
            amplitude=np.exp(t[0]) if len(t) else 1.1
            length=np.exp(t[1:]) if len(t) else np.array([.8])
            delta=(a[:,None,:]-b[None,:,:])/length
            return amplitude*np.exp(-.5*np.sum(delta**2,axis=2))
        def factor(t):
            k=covariance(x,x,t);l=np.linalg.cholesky(k+.1*np.eye(len(x)))
            coef=np.linalg.solve(l.T,np.linalg.solve(l,y))
            return k,l,coef
        theta=np.asarray(v['theta'][0]);k,l,coef=factor(theta);cross=covariance(q,x,theta)
        check('prediction',((cross@coef)*scale+mean).ravel(order='F'),v['prediction'])
        prior=np.exp(theta[0]) if len(theta) else 1.1
        std=np.sqrt(np.maximum(prior-np.sum(np.linalg.solve(l,cross.T)**2,axis=0),0))[:,None]*scale
        check('std',std,v['second']);counts['fits']+=1
        for e in v['evaluations']:
            t=np.asarray(e['theta']);k,l,coef=factor(t)
            value=.5*np.sum(y*coef)+y.shape[1]*np.sum(np.log(np.diag(l)))+.5*len(x)*y.shape[1]*np.log(2*np.pi)
            check('negative_lml',value,e['value']);counts['objectives']+=1
            if e['gradient_requested']:
                lengths=np.exp(t[1:]);delta=(x[:,None,:]-x[None,:,:])/lengths
                derivatives=[k]
                if len(lengths)==1:derivatives.append(k*np.sum(delta**2,axis=2))
                else:derivatives.extend(k*delta[:,:,j]**2 for j in range(x.shape[1]))
                residual=y.shape[1]*np.linalg.solve(l.T,np.linalg.solve(l,np.eye(len(x))))-coef@coef.T
                check('negative_lml_gradient',[.5*np.sum(residual*d) for d in derivatives],e['gradient'])
                counts['gradients']+=1
    assert counts==dict(fits=384,objectives=512,gradients=128),counts
    return dict(counts=counts,max_absolute_errors=errors,
                method='Independent NumPy Cholesky posterior and analytic negative-LML gradients; shared deterministic fixture generation, no sklearn kernel/estimator calls; independent restart selection and cached minima for both estimator families')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/gp_callable'
    cleanup=read(out/'cleanup.json') if a.after_cleanup else None
    deleted={r['path']:r for r in cleanup['executables']} if cleanup else {}
    binaries={}
    def artifact(path,digest):
        if path in deleted:
            assert a.after_cleanup and not Path(path).exists()
            assert deleted[path]['sha256']==digest
        else:assert sha(path)==digest,path
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    assert sha(out/'package.log')==package['log_sha256']
    snapshot=read(out/'snapshot.json');assert len(snapshot)==290
    for original,r in snapshot.items():
        assert sha(original)==r['sha256'] and sha(r['copy'])==r['sha256'],original
    for original,r in read(out/'consumer_artifacts.json').items():
        assert sha(original)==r['sha256'] and sha(r['copy'])==r['sha256'],original
    symbols=read(out/'package_symbols.json');assert symbols['verified']
    assert sha(symbols['archive'])==symbols['archive_sha256']
    terminal=read(out/'profiles_terminal.json');assert terminal==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    initial=read(root/'validation/results/gp_callable_optimizer/diagnostic.json')
    canonical=lambda obj:json.dumps(obj,sort_keys=True,allow_nan=True)
    initial_oracles=canonical([dict(config=r['config'],source=r['source']) for r in initial['records']])
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==8 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==6 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        suites={}
        for key,items in data['audits'].items():
            for r in items if isinstance(items,list) else [items]:
                assert r['returncode']==0 and sha(r['path'])==r['sha256']
                report=read(r['path'])
                if 'checks' in report:assert all(c['passed'] for c in report['checks'])
                suites[Path(r['path']).name]=dict(fixtures=report.get('fixtures'),groups=len(report.get('checks',[])))
        callbacks=read(data['audits']['callbacks']['path']);assert callbacks['configurations']==1536 and not callbacks['failures']
        assert callbacks['rtol']==callbacks['atol']==3e-6
        assert canonical([dict(config=r['config'],source=r['source']) for r in callbacks['records']])==initial_oracles
        for path,digest in callbacks['inputs_sha256'].items():artifact(path,digest)
        summary[profile]=dict(native_programs=8,rejection_guards=6,configurations=1536,
                              independent=independent(callbacks['records']),legacy_suites=suites)
    preliminary=read(root/'validation/results/gp_callable_optimizer/preliminary_native.json')
    binaries[preliminary['executable']]=preliminary['sha256'];artifact(preliminary['executable'],preliminary['sha256'])
    diagnostic_exes=[p for p in initial['inputs_sha256'] if p.endswith('.exe')];assert len(diagnostic_exes)==1
    for p in diagnostic_exes:binaries[p]=initial['inputs_sha256'][p];artifact(p,binaries[p])
    unchanged=[]
    paths=subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines()
    excluded={'src/sklearn_gp_optimizer_interfaces.f90','src/sklearn_gp_classification.f90','src/sklearn_gaussian_process.f90'}
    for path in paths:
        if path in excluded:continue
        old=subprocess.run(['git','show','30eaba7:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==284,len(unchanged)
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_gp_callable.py']}
    result=dict(passed=True,after_cleanup=a.after_cleanup,baseline='30eaba7',unchanged_native_sources=unchanged,
                baseline_comparison='Git blobs versus worktree with CRLF normalized to LF',snapshot_files=290,profiles=summary,
                executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__))
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('GP callable verification PASS; two profiles, 1536 stable Source cases each, independent GPR identities and 284 unchanged sources',flush=True)


if __name__=='__main__':main()
