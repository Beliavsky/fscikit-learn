"""Audit exposed linear controls through composition and retained package evidence."""
from pathlib import Path
import argparse, gc, hashlib, json, subprocess
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def oracles(report):
    return [hashlib.sha256(json.dumps({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r}, sort_keys=True).encode()).hexdigest() for r in report['records']]


def independent(records):
    count = normals = large = 0; maximum = scaled_maximum = gradient = 0.
    for r in records:
        if 'native' not in r: continue
        c = r['config']; rng = np.random.RandomState(c['seed']); n = 19 if c['seed'] == 17 else 31; k = c['k']
        x = rng.normal(1,.5,(n,4)); q = rng.normal(1,.5,(4,4)); x[::3,::2]=0; q[::2,::2]=0
        y = x@np.array([[2.,-1.],[-1.3,3.],[.7,-.3],[.1,.4]])[:,:k]+rng.normal(0,.03,(n,k))
        w = rng.uniform(.1,2,n); w[::7]=0
        matrices = [np.array(a['data']).reshape(a['shape']) for a in r['native']['matrices']]
        coef,bias,raw,pred,train = matrices; bias=bias[:,0]
        center=np.mean(y,axis=0) if c['trans'] and c['graph']!=1 else np.zeros(k)
        scale=np.std(y,axis=0) if c['trans'] and c['graph']!=1 else np.ones(k)
        expected_raw=q@coef.T+bias; expected_pred=expected_raw*scale+center; expected_train=(x@coef.T+bias)*scale+center
        for a,b in [(raw,expected_raw),(pred,expected_pred),(train,expected_train)]:
            assert np.allclose(a,b,rtol=3e-13,atol=1e-13),c
            maximum=max(maximum,float(np.max(abs(a-b),initial=0)))
            scaled_maximum=max(scaled_maximum,float(np.max(abs(a-b)/(1+abs(b)),initial=0)))
        large+=int(np.max(abs(pred),initial=0)>1.e12)
        scores=[]
        for weights in [np.ones(n),w]:
            mean=np.sum(y*weights[:,None],axis=0)/sum(weights)
            scores.append(float(np.mean(1-np.sum((y-train)**2*weights[:,None],axis=0)/np.sum((y-mean)**2*weights[:,None],axis=0))))
        assert np.allclose(scores,r['native']['scores'],rtol=3e-12,atol=1e-12),c
        solver=r['native']['solver']
        if not c['positive'] and (c['kind']==0 or solver in ['svd','cholesky'] or solver in ['lsqr','sparse_cg'] and c['limit']==200 and c['tol']==1e-10):
            weights=w if c['weighted'] else np.ones(n); z=(y-center)/scale
            xm=np.sum(x*weights[:,None],axis=0)/sum(weights) if c['intercept'] else np.zeros(4)
            ym=np.sum(z*weights[:,None],axis=0)/sum(weights) if c['intercept'] else np.zeros(k)
            a=x-xm; b=z-ym; penalties=np.array([.01,20.]) if c['alpha_mode'] else np.full(k,.3 if c['kind'] else 0)
            for j in range(k):
                gram=a.T@(a*weights[:,None])+penalties[j]*np.eye(4); rhs=a.T@(b[:,j]*weights)
                residual=gram@coef[j]-rhs; scaled=float(np.max(abs(residual),initial=0)/(1+np.max(abs(rhs),initial=0)))
                assert scaled<3e-8,(c,scaled);gradient=max(gradient,scaled)
            normals+=1
        count+=1
    assert count==4080 and normals>500,(count,normals)
    return dict(configurations=count,normal_equation_cases=normals,max_prediction_identity_error=maximum,
                max_scaled_prediction_identity_error=scaled_maximum,large_finite_prediction_cases=large,
                max_scaled_normal_equation_residual=gradient,
                method='Independent fixtures, coefficient predictions, target inversion, weighted R2 and converged deterministic normal equations; truncated/stochastic leaf fits remain direct Source comparisons')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/composition_linear_controls'
    if a.after_cleanup:
        from verify_column_mixed import after_cleanup
        after_cleanup(out,__file__);return
    audited={};binaries={}
    def artifact(path,digest):
        path=str(Path(path).resolve())
        if path in audited:assert audited[path]==digest,path
        else:assert sha(path)==digest,path
        audited[path]=digest
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    artifact(out/'package.log',package['log_sha256'])
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    snapshot=read(out/'snapshot.json');assert len(snapshot)==292
    for path,r in snapshot.items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    for path,r in read(out/'consumer_artifacts.json').items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    symbols=read(out/'package_symbols.json');assert symbols['verified'];artifact(symbols['archive'],symbols['archive_sha256'])
    original=read(out/'preliminary.json');assert len(original['failures'])==192 and all(r['differences']==['metadata'] for r in original['failures'])
    expected=oracles(original);assert len(expected)==4660
    for path,digest in original['inputs_sha256'].items():
        retained=out/'attempt1/reference_composition_linear_controls_driver.f90' if Path(path)==root/'app/reference_composition_linear_controls_driver.f90' else Path(path)
        artifact(retained,digest)
    del original;gc.collect()
    corrected=read(out/'diagnostic_corrected.json');assert not corrected['failures'] and oracles(corrected)==expected
    independent(corrected['records']);del corrected;gc.collect()
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        assert len(data['native'])==11 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==11 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        memory=read(data['memory']['path']);artifact(data['memory']['path'],data['memory']['sha256']);assert memory['passed']
        suites={};certificate=None
        for name,r in data['audits'].items():
            artifact(r['path'],r['sha256']);report=read(r['path'])
            if 'records' in report:
                assert not report['failures'],name
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                if name=='linear_controls':
                    assert oracles(report)==expected and report['accepted']==4080 and report['rejected']==580
                    assert report['rtol']==3e-8 and report['atol']==3e-8
                    assert all(v['returncode'] and v['native_error_observed'] and v['native_error'] in v['stdout'] for v in report['records'] if 'source_error'in v)
                    certificate=independent(report['records'])
                else:
                    baseline=read(root/('validation/results/target_csr/checked_target_csr.json' if name=='target_csr' else 'validation/results/pipeline_mixed/checked_pipeline_mixed.json'))
                    assert oracles(report)==oracles(baseline);del baseline
                suites[name]=dict(configurations=report['configurations'])
            else:
                assert all(v['passed'] for v in report['checks'])
                suites[name]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
            del report;gc.collect()
        assert certificate
        summary[profile]=dict(suites=suites,independent=certificate,peak_working_set_bytes=memory['peak_working_set_bytes'])
    diagnostics=read(out/'diagnostic_binaries.json');work=Path((out/'workspace.txt').read_text().strip()).resolve()
    assert {str(p.resolve()) for p in work.glob('*.exe')}==set(diagnostics)
    for path,r in diagnostics.items():binaries[path]=r['sha256'];artifact(path,r['sha256'])
    unchanged=[];source_hashes={}
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        source_hashes[str((root/path).resolve())]=sha(root/path)
        if path in ['src/sklearn_compose.f90','src/sklearn_pipeline.f90']:continue
        old=subprocess.run(['git','show','1a5c7e6:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==287
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='verification.json'}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summary,
        snapshot_files=292,baseline='1a5c7e6',unchanged_native_sources=unchanged,source_sha256=source_hashes,
        executables=binaries,executable_sizes={p:Path(p).stat().st_size for p in binaries},audited_artifacts_sha256=audited,
        evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Composition linear controls verification PASS',flush=True)


if __name__=='__main__':main()
