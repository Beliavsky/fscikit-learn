"""Audit SVR composition, Source preservation, model selection and controlled cleanup."""
from pathlib import Path
import argparse,ctypes,gc,hashlib,json,os,subprocess
from ctypes import wintypes
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def oracles(report):
    return [hashlib.sha256(json.dumps({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r},sort_keys=True).encode()).hexdigest() for r in report['records']]

def stored(path):
    query=ctypes.WinDLL('kernel32',use_last_error=True).GetCompressedFileSizeW
    query.argtypes=[wintypes.LPCWSTR,ctypes.POINTER(wintypes.DWORD)];query.restype=wintypes.DWORD
    high=wintypes.DWORD();ctypes.set_last_error(0);low=query(str(path),ctypes.byref(high));error=ctypes.get_last_error()
    if low==0xffffffff and error:raise ctypes.WinError(error)
    return (high.value<<32)|low


def independent(records):
    from compare_svr_composition import fixture
    count=expansions=duals=skipped=0;maximum=0.;dual_error=0.
    for r in records:
        if 'native' not in r:continue
        c=r['config'];x,q,y,w=fixture(c);x=x.toarray();q=q.toarray();n=len(y)
        coef,bias,raw,pred,train=[np.asarray(v['data']).reshape(v['shape']) for v in r['native']['matrices']]
        center=y.mean(axis=0) if c['trans'] else np.zeros(1);scale=y.std(axis=0) if c['trans'] else np.ones(1)
        expected=raw*scale+center;assert np.allclose(pred,expected,rtol=3e-12,atol=3e-12),(c,'inverse')
        scores=[]
        for weights in [np.ones(n),w]:
            mean=np.sum(y[:,0]*weights)/sum(weights)
            scores.append(float(1-np.sum((y[:,0]-train[:,0])**2*weights)/np.sum((y[:,0]-mean)**2*weights)))
        assert np.allclose(scores,r['native']['scores'],rtol=3e-11,atol=3e-11,equal_nan=True),(c,'R2')
        if c['kind']<2:
            support=np.asarray(r['native']['support'],dtype=int)
            if c['input'] and c['weighted']:support=np.flatnonzero(w>0)[support]
            weights=w if c['weighted'] else np.ones(n);a=coef[0]
            violation=float(np.max(np.maximum(abs(a)-1.3*weights[support],0),initial=0))
            equality=abs(float(np.sum(a)));assert violation<3e-11 and equality<3e-11*(1+sum(abs(a))),(c,'dual feasibility',violation,equality)
            dual_error=max(dual_error,violation,equality);duals+=1
        if c['kind']==2:
            expected=q@coef.T+bias[:,0];expansions+=1
        elif not(c['input'] and c['layout']==2):
            if c['kernel']==3:gram=q[:,support]
            elif c['kernel']==0:gram=q@x[support].T
            elif c['kernel']==1:gram=np.exp(-r['native']['parameters'][0]*np.sum((q[:,None,:]-x[support][None,:,:])**2,axis=2))
            else:gram=(r['native']['parameters'][0]*(q@x[support].T)+.2)**2
            expected=gram@coef.T+bias[:,0];expansions+=1
        else:
            skipped+=1;expected=None
        if expected is not None:
            assert np.allclose(raw,expected,rtol=3e-10,atol=3e-10),(c,'kernel/coefficient expansion',np.max(abs(raw-expected)))
            maximum=max(maximum,float(np.max(abs(raw-expected),initial=0)))
        count+=1
    assert count==1750 and expansions>1000 and duals>500,(count,expansions,duals)
    return dict(configurations=count,kernel_or_coefficient_expansions=expansions,dual_feasibility_cases=duals,
        raw_duplicate_csr_expansion_exclusions=skipped,max_expansion_error=maximum,max_dual_constraint_error=dual_error,
        method='Independent coefficient/kernel expansion for canonical storage, dual boxes/equality, target inversions and weighted R2; raw duplicate-CSR Source quirks retain strict reference comparisons and inverse/R2 identities')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',action='store_true');ap.add_argument('--after-cleanup',action='store_true');args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/svr_composition'
    if args.after_cleanup:
        from verify_column_mixed import after_cleanup
        before=read(out/'verification_before_cleanup.json');cleanup=read(out/'cleanup.json')
        assert cleanup['stored_bytes_recovered']==sum(r['stored_bytes'] for r in cleanup['executables'])
        assert all(r['stored_bytes']==before['executable_stored_sizes'][r['path']] for r in cleanup['executables'])
        after_cleanup(out,__file__);return
    audited={};binaries={};retained={};unavailable=[]
    def artifact(path,digest):
        path=str(Path(path).resolve());assert sha(path)==digest,path
        if path in audited:assert audited[path]==digest,path
        audited[path]=digest
    def historical(path,digest):
        p=Path(path)
        if p.is_file() and sha(p)==digest:artifact(p,digest);return
        candidates=[q for q in out.rglob(p.name) if q.is_file()]
        matches=[q for q in candidates if sha(q)==digest]
        assert matches,('missing retained historical input',path,digest)
        artifact(matches[0],digest);retained[path+':'+digest]=str(matches[0].resolve())
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    artifact(out/'package.log',package['log_sha256'])
    for path,digest in package['binaries_sha256'].items():artifact(path,digest);binaries[path]=digest
    snapshot=read(out/'snapshot.json');assert len(snapshot)==293
    for path,r in snapshot.items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    for path,r in read(out/'consumer_artifacts.json').items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    symbols=read(out/'package_symbols.json');assert symbols['verified'];artifact(symbols['archive'],symbols['archive_sha256'])
    for attempt,count in [('attempt1',292),('attempt3',293)]:
        folder=out/attempt;prior=read(folder/'package.json');assert prior['passed']
        for path,digest in prior['inputs_sha256'].items():historical(path,digest)
        artifact(folder/'package.log',prior['log_sha256']);snap=read(folder/'snapshot.json');assert len(snap)==count
        for r in snap.values():artifact(folder/'deps_fresh'/Path(r['copy']).name,r['sha256'])
        for r in read(folder/'consumer_artifacts.json').values():artifact(folder/Path(r['copy']).name,r['sha256'])
        for path,digest in prior['binaries_sha256'].items():
            if attempt=='attempt3':
                copy=read(folder/'retained_binaries.json')[path];artifact(copy['copy'],digest);binaries[copy['copy']]=digest
            else:unavailable.append(dict(path=path,sha256=digest,reason='Original executable replaced by authorized incremental fpm rebuild; original log, inputs, archive/modules and consumer sources retained; no claim that original binary bytes remain'))
    failed=read(out/'attempt2/package.json');assert not failed['passed'] and failed['returncode']
    for path,digest in failed['inputs_sha256'].items():historical(path,digest)
    artifact(out/'attempt2/package.log',failed['log_sha256'])
    assert 'NO IMPLICIT TYPE' in (out/'attempt2/package.log').read_text().upper()
    gap=read(out/'diagnostic_matrix_gap.json');assert gap['returncode'] and 'no native CSR matrix fit bridge' in gap['stdout']
    for path,digest in gap['inputs_sha256'].items():historical(path,digest)
    original=read(out/'preliminary.json');assert len(original['failures'])==1 and original['failures'][0]['returncode']
    expected=oracles(original);assert len(expected)==2490
    for path,digest in original['inputs_sha256'].items():historical(path,digest)
    corrected=read(out/'zero_corrected.json');assert not corrected['failures'] and oracles(corrected)[:2490]==expected
    assert corrected['accepted']==1750 and corrected['rejected']==800
    assert any(r['config']==gap['config'] and r.get('source')==gap['source'] for r in corrected['records'])
    certificate=independent(corrected['records']);composition_expected=oracles(corrected)
    original_selection=read(out/'preliminary_selection.json');assert len(original_selection['failures'])==60
    assert all(v.get('rejection') for v in original_selection['failures'])
    for path,digest in original_selection['inputs_sha256'].items():historical(path,digest)
    selection=read(out/'corrected_selection.json');assert not selection['failures'] and oracles(selection)[:352]==oracles(original_selection)
    selection_expected=oracles(selection);ensemble=read(out/'preliminary_ensembles.json');assert not ensemble['failures'];ensemble_expected=oracles(ensemble)
    for data in [corrected,selection,ensemble]:
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
    diagnostics=read(out/'diagnostic_binaries.json');work=Path((out/'workspace.txt').read_text().strip()).resolve()
    assert set(diagnostics)=={str(p.resolve()) for p in work.glob('*.exe')}
    for path,r in diagnostics.items():artifact(path,r['sha256']);binaries[path]=r['sha256']
    result=dict(passed=True,diagnostic_only=args.diagnostic,independent=certificate,retained_historical_inputs=retained,
        historical_unavailable_original_executables=unavailable,snapshot_files=293)
    if not args.diagnostic:
        assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
        profiles={}
        for profile in ['checked','optimized']:
            data=read(out/(profile+'.json'));assert data['status']=='complete'
            for path,digest in data['inputs_sha256'].items():artifact(path,digest)
            for path,digest in data['objects_sha256'].items():artifact(path,digest)
            for r in data['binaries'].values():artifact(r['path'],r['sha256']);binaries[r['path']]=r['sha256']
            assert len(data['native'])==11 and all(v['returncode']==0 for v in data['native'])
            assert len(data['guards'])==3 and all(v['returncode'] and v['expected'] in v['stdout'] for v in data['guards'])
            memory=read(data['memory']['path']);assert memory['passed'];artifact(data['memory']['path'],data['memory']['sha256'])
            summaries={}
            for name,r in data['audits'].items():
                artifact(r['path'],r['sha256']);report=read(r['path'])
                if 'records' in report:
                    assert not report['failures']
                    target=dict(composition=composition_expected,selection=selection_expected,ensembles=ensemble_expected)[name]
                    assert oracles(report)==target
                    if name=='composition':independent(report['records'])
                    for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                    summaries[name]=dict(configurations=report['configurations'],accepted=report['accepted'],rejected=report['rejected'])
                else:
                    assert all(v['passed'] for v in report['checks']);summaries[name]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
                del report;gc.collect()
            profiles[profile]=dict(suites=summaries,peak_working_set_bytes=memory['peak_working_set_bytes'])
        result['profiles']=profiles
        baseline='5df52a8';changed=['src/'+v+'.f90' for v in ['sklearn_base_dispatch','sklearn_compose','sklearn_linear_svm','sklearn_matrix_models','sklearn_matrix_regression','sklearn_search','sklearn_search_adapters','sklearn_sparse_base_dispatch','sklearn_validation','sklearn_svm_clone']]
        unchanged=[];source_hashes={}
        for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
            source_hashes[str((root/path).resolve())]=sha(root/path)
            if path in changed:continue
            old=subprocess.run(['git','show',baseline+':'+path],cwd=root,capture_output=True,check=True).stdout
            assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
            unchanged.append(path)
        assert len(unchanged)==280,len(unchanged)
        result.update(after_cleanup=False,baseline=baseline,unchanged_native_sources=unchanged,source_sha256=source_hashes,
            executables=binaries,executable_sizes={p:Path(p).stat().st_size for p in binaries},executable_stored_sizes={p:stored(p) for p in binaries},
            audited_artifacts_sha256=audited,evidence_sha256={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='verification.json'},verifier_sha256=sha(__file__))
    (out/('verification_diagnostic.json' if args.diagnostic else 'verification.json')).write_text(json.dumps(result,indent=2)+'\n')
    print('SVR composition verification PASS', 'diagnostic' if args.diagnostic else 'final',flush=True)


if __name__=='__main__':main()
