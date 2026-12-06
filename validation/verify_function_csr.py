"""Audit CSR FunctionTransformer storage, lifecycle, clone profiles and cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,gc
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import scipy.sparse as sp


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def canonical(obj):return json.dumps(obj,sort_keys=True,allow_nan=True)
def oracle_hashes(report):
    return [hashlib.sha256(canonical(dict(config=r['config'],source=r['source'])).encode()).hexdigest() for r in report['records']]


def independent(records):
    from compare_function_csr import fixture
    counts=dict(configurations=0,inverse_checks=0,inconsistent=0,empty_batches=0,unvalidated_sparse=0)
    maximum=0.
    def forward(x,mode):
        z=x.copy()
        if mode in [1,3]:z.data=x.data*2
        if mode==2:z.data=x.data*x.data
        if mode==4:z.eliminate_zeros()
        if mode==5:
            indices=[];data=[]
            for row in range(x.shape[0]):
                start,end=x.indptr[row:row+2];indices.extend(x.indices[start:end][::-1]);data.extend(x.data[start:end][::-1])
            z=sp.csr_matrix((np.array(data),np.array(indices,dtype=np.int32),x.indptr.copy()),shape=x.shape)
        if mode==7:z=sp.csr_matrix(x.shape,dtype=float)
        return z
    def inverse(x,mode):
        z=x.copy()
        if mode==1:z.data=x.data*.5
        if mode==2:z.data=np.sqrt(x.data)
        if mode==3:z.data=x.data/3
        if mode==6:z=sp.csr_matrix((x.data.copy(),x.indices.copy(),x.indptr.copy()),shape=(x.shape[0],x.shape[1]+2))
        return z
    for r in records:
        c=r['config'];v=r['native'];x,q=fixture(c);calls=[0,0];rows=[0,0]
        checked=c['bits']==3 and bool(c['check']);consistent=True
        if checked:
            step=max(1,c['n']//100);sample=x[::step].copy();roundtrip=inverse(forward(sample,c['mode']),c['mode'])
            calls=[1,1];rows=[sample.shape[0]]*2
            sample.sum_duplicates();roundtrip.sum_duplicates()
            consistent=np.array_equal(sample.indices,roundtrip.indices) and np.array_equal(sample.indptr,roundtrip.indptr)
            if consistent:consistent=np.allclose(sample.data,roundtrip.data,rtol=1e-7,atol=1e-9)
        assert v['metadata']==[c['p'],int(checked),int(consistent)]
        value=x if c['operation']==0 else q
        if c['operation'] in [0,1] and c['bits']&1:
            z=forward(value,c['mode']);calls[0]+=1;rows[0]+=value.shape[0]
        elif c['operation']==2 and c['bits']&2:
            z=inverse(value,c['mode']);calls[1]+=1;rows[1]+=value.shape[0]
        else:z=value.copy()
        assert v['trace']==calls+rows
        assert v['shape']==[*z.shape,z.nnz]
        assert v['indices']==(z.indices+1).tolist() and v['indptr']==(z.indptr+1).tolist()
        data=np.asarray(v['data']);assert data.shape==z.data.shape and np.allclose(data,z.data,rtol=2e-14,atol=1e-15)
        maximum=max(maximum,float(np.max(abs(data-z.data),initial=0)))
        assert v['names']==(['x'+str(i) for i in range(c['p'])] if c['naming'] else [])
        counts['configurations']+=1;counts['inverse_checks']+=int(checked);counts['inconsistent']+=int(not consistent)
        counts['empty_batches']+=int(c['n']==0);counts['unvalidated_sparse']+=int(not c['validate'])
    assert counts['configurations']==12672
    return dict(counts=counts,max_absolute_data_error=maximum,
        method='Independent callback-fixture arithmetic, CSR canonical inverse comparisons, row sampling, lifecycle counters and names; shared fixture generation and SciPy CSR primitives; no sklearn FunctionTransformer calls')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/function_csr'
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
    initial=read(out/'diagnostic.json');assert initial['configurations']==12672 and not initial['failures']
    initial_oracles=oracle_hashes(initial);initial_binary=[(p,h) for p,h in initial['inputs_sha256'].items() if p.endswith('.exe')]
    del initial;gc.collect()
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==11 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==5 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        suites={};certificates=None
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];report=read(r['path'])
            if key=='csr':
                assert report['configurations']==12672 and not report['failures'] and oracle_hashes(report)==initial_oracles
                assert report['rtol']==2e-14 and report['atol']==1e-15
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                certificates=independent(report['records'])
            else:
                assert all(c['passed'] for c in report['checks']);suites[key]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
            del report;gc.collect()
        memory=read(data['memory']['path']);assert sha(data['memory']['path'])==data['memory']['sha256'] and memory['passed']
        assert memory['executable_sha256']==data['binaries']['test_function_csr']['sha256']
        assert memory['dense_design_bytes']==80000000000000
        summary[profile]=dict(native_programs=11,new_guards=5,configurations=12672,independent=certificates,legacy=suites,peak_working_set_bytes=memory['peak_working_set_bytes'])
    for attempt,reason in [(1,'reference_transform_functions.mod'),(2,'FileNotFoundError')]:
        failed=out/('profile_harness_attempt'+str(attempt))
        assert read(failed/'profiles_terminal.json')==[dict(profile=p,returncode=1) for p in ['checked','optimized']]
        for profile in ['checked','optimized']:
            old=read(failed/(profile+'.json'))
            assert len(old['native'])==11 and all(r['returncode']==0 for r in old['native'])
            assert reason in (failed/(profile+'.log')).read_text(encoding='utf8')
            for path,digest in old['inputs_sha256'].items():
                if Path(path).name=='check_function_csr_profiles.py':assert sha(failed/'check_function_csr_profiles.py')==digest
                else:artifact(path,digest)
            for path,digest in old['objects_sha256'].items():artifact(path,digest)
            for path,r in old['retained_objects'].items():
                artifact(path,r['sha256'])
                assert sha(failed/'profile_artifacts'/profile/Path(r['copy']).name)==r['sha256']
            for r in old['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
            for key,r in old['audits'].items():
                copied=failed/Path(r['path']).name;assert sha(copied)==r['sha256']
                if key=='csr':
                    earlier=read(copied);assert not earlier['failures'] and oracle_hashes(earlier)==initial_oracles
                    del earlier;gc.collect()
    work=Path((out/'workspace.txt').read_text().strip()).resolve()
    expected={'reference_function_csr_driver.exe','test_function_csr.exe','test_function_csr_clones.exe'}
    paths=[Path(p) for p in deleted if Path(p).parent==work] if cleanup else list(work.glob('*.exe'));assert {p.name for p in paths}==expected
    for path in paths:
        digest=deleted[str(path)]['sha256'] if cleanup else sha(path);binaries[str(path)]=digest;artifact(str(path),digest)
    for path,digest in initial_binary:artifact(path,digest)
    assert read(out/'preliminary_native.json')['passed']
    artifact(str(work/'test_function_csr.exe'),read(out/'preliminary_memory.json')['executable_sha256'])
    unchanged=[];changed={'src/sklearn_function_transformer.f90','src/sklearn_feature_composition.f90','src/sklearn_compose.f90'}
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        if path in changed:continue
        old=subprocess.run(['git','show','e1cda87:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==284
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_function_csr.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,baseline='e1cda87',unchanged_native_sources=unchanged,baseline_comparison='Git blobs with CRLF normalized to LF',
        executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('CSR FunctionTransformer verification PASS: stable 12672-case Source oracles, clone profiles, independent lifecycle identities and 284 unchanged sources',flush=True)


if __name__=='__main__':main()
