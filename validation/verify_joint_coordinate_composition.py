"""Audit joint coordinate composition and retained package evidence."""
from pathlib import Path
import argparse, gc, hashlib, json, subprocess
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def oracles(report):
    return [hashlib.sha256(json.dumps({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r}, sort_keys=True).encode()).hexdigest() for r in report['records']]


def independent(records):
    count=certificates=large=0;maximum=scaled_maximum=gradient=0.
    for r in records:
        if 'native' not in r: continue
        c=r['config'];rng=np.random.RandomState(c['seed']);n=19 if c['seed']==17 else 31;k=c['k']
        x=rng.normal(1,.5,(n,4));q=rng.normal(1,.5,(4,4));x[::3,::2]=0;q[::2,::2]=0
        y=x@np.array([[2.,-1.,.5],[-1.3,3.,1.2],[.7,-.3,2.],[.1,.4,-1.]])[:,:k]+rng.normal(0,.03,(n,k))
        w=rng.uniform(.1,2,n);w[::7]=0
        coef,bias,raw,pred,train=[np.asarray(v['data']).reshape(v['shape']) for v in r['native']['matrices']]
        bias=bias[:,0];center=y.mean(axis=0) if c['trans'] else np.zeros(k);scale=y.std(axis=0) if c['trans'] else np.ones(k)
        for a,b in [(raw,q@coef.T+bias),(pred,raw*scale+center),(train,(x@coef.T+bias)*scale+center)]:
            assert np.allclose(a,b,rtol=3e-13,atol=1e-13),c
            maximum=max(maximum,float(np.max(abs(a-b),initial=0)))
            scaled_maximum=max(scaled_maximum,float(np.max(abs(a-b)/(1+abs(b)),initial=0)))
        large+=int(np.max(abs(train),initial=0)>1e12)
        scores=[]
        for weights in [np.ones(n),w]:
            mean=np.sum(y*weights[:,None],axis=0)/sum(weights)
            with np.errstate(over="ignore",invalid="ignore"):
                scores.append(float(np.mean(1-np.sum((y-train)**2*weights[:,None],axis=0)/np.sum((y-mean)**2*weights[:,None],axis=0))))
        assert np.allclose(scores,r['native']['scores'],rtol=3e-12,atol=1e-12,equal_nan=True),c
        if c['limit']==200 and max(r['native']['iterations'])<200 and not(c['input'] and c['layout']==2):
            weights=w if c['weighted'] else np.ones(n);z=(y-center)/scale
            alpha,ratio=r['native']['selected'];g=(x.T@((x@coef.T+bias-z)*weights[:,None])/sum(weights)).T+alpha*(1-ratio)*coef
            active=coef!=0
            residual=np.where(active,abs(g+alpha*ratio*np.sign(coef)),np.maximum(abs(g)-alpha*ratio,0))
            if c['positive']:residual=np.where(active,abs(g+alpha*ratio),np.maximum(-g-alpha*ratio,0))
            error=float(np.max(residual,initial=0));assert error<3e-7,(c,error)
            gradient=max(gradient,error);certificates+=1
        count+=1
    assert count==1960 and certificates>300,(count,certificates)
    return dict(configurations=count,kkt_cases=certificates,max_prediction_identity_error=maximum,max_scaled_prediction_identity_error=scaled_maximum,large_prediction_cases=large,max_kkt_residual=gradient,
        method='Independent seeded fixtures, coefficient predictions, target inversion, weighted R2; KKT for converged fits excluding duplicate-CSR Source storage quirks')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/joint_coordinate_composition'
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
    # The first consumer predates matrix-model registration; retain its original input.
    historical=read(out/'attempt1/package.json');assert historical['passed']
    for path,digest in historical['inputs_sha256'].items():
        retained=out/'attempt1/sklearn_matrix_models.f90' if Path(path)==root/'src/sklearn_matrix_models.f90' else Path(path)
        artifact(retained,digest)
    artifact(out/'attempt1/package.log',historical['log_sha256'])
    for path,digest in historical['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    for path,r in read(out/'attempt1/snapshot.json').items():
        artifact(path,r['sha256']);artifact(out/'attempt1/deps_fresh'/Path(r['copy']).name,r['sha256'])
    for path,r in read(out/'attempt1/consumer_artifacts.json').items():
        artifact(path,r['sha256']);artifact(out/'attempt1'/Path(r['copy']).name,r['sha256'])
    original=read(out/'preliminary.json');assert len(original['failures'])==28
    expected=oracles(original);assert len(expected)==2000
    for path,digest in original['inputs_sha256'].items():
        retained=out/'initial_reference_joint_coordinate_composition_driver.f90' if Path(path)==root/'app/reference_joint_coordinate_composition_driver.f90' else Path(path)
        artifact(retained,digest)
    del original;gc.collect()
    corrected=read(out/'corrected.json');assert not corrected['failures'] and oracles(corrected)==expected
    independent(corrected['records']);del corrected;gc.collect()
    selection_expected=oracles(read(out/'preliminary_selection.json'))
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        assert len(data['native'])==7 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==11 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        memory=read(data['memory']['path']);artifact(data['memory']['path'],data['memory']['sha256']);assert memory['passed']
        suites={};certificate=None
        for name,r in data['audits'].items():
            artifact(r['path'],r['sha256']);report=read(r['path'])
            if 'records' in report:
                assert not report['failures'],name
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                if name=='joint':
                    assert oracles(report)==expected and report['accepted']==1960 and report['rejected']==40
                    assert report['rtol']==3e-8 and report['atol']==3e-8
                    assert all(v['returncode'] and v['native_error_observed'] for v in report['records'] if 'source_error' in v)
                    certificate=independent(report['records'])
                elif name=='selection':
                    assert oracles(report)==selection_expected and report['configurations']==64
                else:
                    paths=dict(linear_controls='composition_linear_controls/checked_linear_controls.json',target_csr='target_csr/checked_target_csr.json',pipeline_mixed='pipeline_mixed/checked_pipeline_mixed.json')
                    baseline=read(root/('validation/results/'+paths[name]));assert oracles(report)==oracles(baseline);del baseline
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
        if path in ['src/sklearn_compose.f90','src/sklearn_matrix_regression.f90','src/sklearn_matrix_models.f90']:continue
        old=subprocess.run(['git','show','916f758:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==286
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='verification.json'}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=False,profiles=summary,
        snapshot_files=292,baseline='916f758',unchanged_native_sources=unchanged,source_sha256=source_hashes,
        executables=binaries,executable_sizes={p:Path(p).stat().st_size for p in binaries},audited_artifacts_sha256=audited,
        evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Joint coordinate composition verification PASS',flush=True)


if __name__=='__main__':main()
