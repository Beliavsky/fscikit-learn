"""Audit mixed-storage function callbacks, strict errors, stable oracles and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,gc
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def canonical(obj):return json.dumps(obj,sort_keys=True,allow_nan=True)
def oracle_hashes(report):
    return [hashlib.sha256(canonical(dict(config=r['config'],source=r.get('source'),source_error=r.get('source_error'))).encode()).hexdigest() for r in report['records']]


def independent(records):
    from compare_function_mixed import fixture
    from compare_function_csr import sparse as pack
    counts=dict(configurations=0,accepted=0,storage_errors=0,broadcast_errors=0,inverse_checks=0,inconsistent=0)
    maximum=0.
    def convert(x,storage,store):
        if storage:
            if sp.issparse(x):return x.copy()
            return pack(x,1) if store else sp.csr_matrix(x)
        return x.toarray() if sp.issparse(x) else x.copy()
    def inverse(x,c):
        z=x/(2 if c['mode']==2 else 2+c['mode'])
        if c['mode']==2:
            if sp.issparse(z):z=sp.csr_matrix((z.data,z.indices,z.indptr),shape=(z.shape[0],z.shape[1]+1))
            else:z=np.column_stack([z,np.zeros(len(z))])
        return convert(z,c['inverse_storage'],c['store'])
    for r in records:
        c=r['config'];sx,sq=fixture(c);x=sx if c['input_storage'] else sx.toarray()
        calls=[0,0];rows=[0,0];checked=c['bits']==3 and bool(c['check']);consistent=True;error=None
        if checked:
            sample=x[::max(1,c['n']//100)].copy();mapped=convert(sample*2,c['forward_storage'],c['store']);back=inverse(mapped,c)
            calls=[1,1];rows=[sample.shape[0]]*2
            if sp.issparse(sample)!=sp.issparse(back):error='storage'
            elif sp.issparse(sample):
                sample.sum_duplicates();back.sum_duplicates()
                consistent=np.array_equal(sample.indices,back.indices) and np.array_equal(sample.indptr,back.indptr)
                if consistent:consistent=np.allclose(sample.data,back.data,rtol=1e-7,atol=1e-9)
            else:
                try:consistent=np.allclose(sample,back,rtol=1e-7,atol=1e-9)
                except ValueError:error='broadcast'
        counts['configurations']+=1
        if error:
            assert 'source_error' in r and r['returncode'] and r['native_error_observed']
            expected='FunctionTransformer inverse roundtrip storage differs' if error=='storage' else 'inverse check arrays cannot be broadcast'
            assert r['native_error']==expected;counts[error+'_errors']+=1;continue
        assert 'source_error' not in r;v=r['native']
        assert v['metadata']==[c['p'],int(checked),int(consistent)]
        if c['operation']==2:
            q=sq if c['forward_storage'] else sq.toarray()
            if c['bits']&2:z=inverse(q,c);calls[1]+=1;rows[1]+=3
            else:z=q
        else:
            q=x if c['operation']==0 else (sq if c['input_storage'] else sq.toarray())
            if c['bits']&1:z=convert(q*2,c['forward_storage'],c['store']);calls[0]+=1;rows[0]+=q.shape[0]
            else:z=q
        if sp.issparse(z):shape=[1,*z.shape,z.nnz];ptr=(z.indptr+1).tolist();col=(z.indices+1).tolist();data=z.data
        else:shape=[0,*z.shape,-1];ptr=[];col=[];data=z.ravel()
        assert v['shape']==shape and v['indptr']==ptr and v['indices']==col and v['trace']==calls+rows
        native=np.asarray(v['data']);assert native.shape==data.shape and np.allclose(native,data,rtol=3e-14,atol=1e-15)
        maximum=max(maximum,float(np.max(abs(native-data),initial=0)))
        counts['accepted']+=1;counts['inverse_checks']+=int(checked);counts['inconsistent']+=int(not consistent)
    assert counts['configurations']==6480 and counts['accepted']==5112 and counts['storage_errors']==1296 and counts['broadcast_errors']==72,counts
    return dict(counts=counts,max_absolute_data_error=maximum,
        method='Independent storage-route, inverse sampling, CSR/dense comparison and callback-fixture reconstruction; shared fixtures/SciPy primitives, no sklearn FunctionTransformer calls')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/function_mixed'
    cleanup=read(out/'cleanup.json') if a.after_cleanup else None
    deleted={r['path']:r for r in cleanup['executables']} if cleanup else {};binaries={}
    def artifact(path,digest):
        if path in deleted:assert not Path(path).exists() and deleted[path]['sha256']==digest,path
        else:assert sha(path)==digest,path
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    assert sha(out/'package.log')==package['log_sha256']
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    snapshot=read(out/'snapshot.json');assert len(snapshot)==290
    for path,r in snapshot.items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    for path,r in read(out/'consumer_artifacts.json').items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    symbols=read(out/'package_symbols.json');assert symbols['verified'] and sha(symbols['archive'])==symbols['archive_sha256']
    first=read(out/'attempt1/diagnostic.json');assert len(first['failures'])==546
    original=oracle_hashes(first);first_exes=[(p,h) for p,h in first['inputs_sha256'].items() if p.endswith('.exe')];del first;gc.collect()
    corrected=read(out/'diagnostic_corrected.json');assert not corrected['failures'] and oracle_hashes(corrected)==original
    corrected_exes=[(p,h) for p,h in corrected['inputs_sha256'].items() if p.endswith('.exe')];del corrected;gc.collect()
    assert sha(out/'attempt1/sklearn_function_transformer.f90')==sha(root/'src/sklearn_function_transformer.f90')
    assert read(out/'fixture_correction.json')['verified']
    earlier=read(root/'validation/results/function_csr/diagnostic.json')
    csr_original=[hashlib.sha256(canonical(dict(config=r['config'],source=r['source'])).encode()).hexdigest() for r in earlier['records']]
    del earlier;gc.collect()
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    from verify_function_csr import independent as csr_independent
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==14 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==10 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        suites={};mixed_certificate=None;csr_certificate=None
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];report=read(r['path'])
            if key=='mixed':
                assert report['configurations']==6480 and not report['failures'] and oracle_hashes(report)==original
                assert report['rtol']==3e-14 and report['atol']==1e-15
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                mixed_certificate=independent(report['records'])
            elif key=='csr':
                assert report['configurations']==12672 and not report['failures']
                assert [hashlib.sha256(canonical(dict(config=v['config'],source=v['source'])).encode()).hexdigest() for v in report['records']]==csr_original
                assert report['rtol']==2e-14 and report['atol']==1e-15
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                csr_certificate=csr_independent(report['records'])
            else:
                assert all(c['passed'] for c in report['checks']);suites[key]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
            del report;gc.collect()
        memory=read(data['memory']['path']);assert sha(data['memory']['path'])==data['memory']['sha256'] and memory['passed']
        assert memory['executable_sha256']==data['binaries']['test_function_csr']['sha256']
        summary[profile]=dict(native_programs=14,new_guards=10,mixed=mixed_certificate,csr=csr_certificate,legacy=suites,peak_working_set_bytes=memory['peak_working_set_bytes'])
    work=Path((out/'workspace.txt').read_text().strip()).resolve()
    expected={'reference_function_mixed_driver.exe','reference_function_mixed_driver_v2.exe','test_function_mixed.exe','test_function_mixed_clones.exe'}
    paths=[Path(p) for p in deleted if Path(p).parent==work] if cleanup else list(work.glob('*.exe'));assert {p.name for p in paths}==expected
    for path in paths:
        digest=deleted[str(path)]['sha256'] if cleanup else sha(path);binaries[str(path)]=digest;artifact(str(path),digest)
    for path,digest in first_exes+corrected_exes:artifact(path,digest)
    clones=read(out/'preliminary_clones.json');assert clones['passed'];artifact(clones['executable'],clones['sha256'])
    assert read(out/'preliminary_guards.json')['passed']
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        if path=='src/sklearn_function_transformer.f90':continue
        old=subprocess.run(['git','show','34d3175:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==286
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_function_mixed.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,baseline='34d3175',unchanged_native_sources=unchanged,baseline_comparison='Git blobs with CRLF normalized to LF',
        executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Mixed FunctionTransformer verification PASS: stable 6480/12672 Source cases, strict error families, independent storage identities and 286 unchanged sources',flush=True)


if __name__=='__main__':main()
