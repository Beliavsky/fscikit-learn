"""Audit IsolationForest CSR queries, frozen builds, retained paths and cleanup."""
from pathlib import Path
import argparse,hashlib,json,math,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def canonical(obj):return json.dumps(obj,sort_keys=True,allow_nan=True)
def oracles(report):
    return canonical([dict(config=r['config'],source=r.get('source'),source_error=r.get('source_error')) for r in report['records']])


def independent(report):
    from compare_isolation_csr import fixtures
    errors={};counts=dict(accepted=0,paired_rejections=0,trees=0,leaf_traversals=0,near_zero_decisions=0,storage_differences=0)
    def check(name,a,b):
        a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape
        assert np.allclose(a,b,rtol=3e-10,atol=3e-10,equal_nan=True),(name,a,b)
        finite=np.isfinite(a)&np.isfinite(b)
        errors[name]=max(errors.get(name,0.),float(np.max(abs(a[finite]-b[finite]),initial=0)))
    def average_path(n):
        if n<=1:return 0.
        if n==2:return 1.
        return 2*(math.log(n-1)+.577215664901532860606512090082)-2*(n-1)/n
    for record,(config,_,_,dense,raw) in zip(report['records'],fixtures(),strict=True):
        assert record['config']==config and not record['differences']
        if 'source_error' in record:
            assert record['returncode']==1;counts['paired_rejections']+=1;continue
        forest=report['forests'][record['forest_key']];meta=forest['meta'];p=int(meta[4]);subsample=int(meta[3])!=p
        # SciPy supplies only CSR dtype conversion/canonicalization. The tree
        # traversal and anomaly formula below call no sklearn query routines.
        with np.errstate(all='ignore'):
            sparse_values=raw.astype(np.float32).toarray()
            dense_values=dense.astype(np.float32)
        for sparse,values,prefix in [(False,dense_values,''),(True,sparse_values,'sparse_')]:
            depths=np.zeros(len(values))
            for tree in forest['trees']:
                left=np.asarray(tree['left'],dtype=int)-1;right=np.asarray(tree['right'],dtype=int)-1
                features=np.asarray(tree['feature'],dtype=int)-1;selection=np.asarray(tree['features'],dtype=int)-1
                threshold=np.asarray(tree['threshold']);missing=np.asarray(tree['missing'],dtype=bool)
                sample_counts=np.asarray(tree['count'],dtype=int)
                depth=np.zeros(len(left),dtype=int);pending=[0];visited=set()
                while pending:
                    node=pending.pop();assert node not in visited;visited.add(node)
                    if left[node]>=0:
                        for child in [left[node],right[node]]:
                            assert 0<=child<len(left);depth[child]=depth[node]+1;pending.append(child)
                assert len(visited)==len(left)
                for row in range(len(values)):
                    node=0;steps=0
                    while left[node]>=0:
                        feature=selection[features[node]] if subsample else features[node]
                        value=float(values[row,feature])
                        go_left=(not sparse and missing[node]) if math.isnan(value) else value<=threshold[node]
                        node=left[node] if go_left else right[node];steps+=1;assert steps<=len(left)
                    depths[row]+=depth[node]+average_path(sample_counts[node]);counts['leaf_traversals']+=1
            denominator=len(forest['trees'])*average_path(int(meta[2]))
            scores=-np.exp2(-depths/denominator) if denominator else np.full(len(values),-.5)
            decision=scores-meta[0];native=record['native']
            check(prefix+'scores',scores,native[prefix+'scores']);check(prefix+'decision',decision,native[prefix+'decision'])
            # Exact algebra uses retained native scores/offset; independent
            # transcendental rounding near zero is counted explicitly.
            native_scores=np.asarray(native[prefix+'scores']);native_decision=np.asarray(native[prefix+'decision'])
            assert np.array_equal(native_decision,native_scores-meta[0])
            assert np.array_equal(np.where(native_decision>=0,1,-1),native[prefix+'predict'])
            away=abs(decision)>1e-12
            assert np.array_equal(np.where(decision[away]>=0,1,-1),np.asarray(native[prefix+'predict'])[away])
            counts['near_zero_decisions']+=int(np.count_nonzero(~away))
        counts['accepted']+=1;counts['trees']+=len(forest['trees'])
        counts['storage_differences']+=int(record['sparse_dense_differ'])
    assert counts['accepted']==768 and counts['paired_rejections']==24 and counts['storage_differences']==585,counts
    return dict(counts=counts,max_absolute_errors=errors,
                method='Independent retained-native-tree traversal and path-length anomaly formula; shared fixtures and SciPy CSR float32 conversion; no sklearn score/predict/tree.apply calls; near-zero transcendental rounding counted separately, Source labels remain strict')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/isolation_csr'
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
    first=read(out/'attempt1/diagnostic.json');reference=read(out/'diagnostic_forest.json')
    assert first['fixtures']==reference['fixtures']==792 and not first['failures'] and not reference['failures']
    assert oracles(first)==oracles(reference)
    assert len(reference['forests'])==256
    terminal=read(out/'profiles_terminal.json');assert terminal==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==6 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==6 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        reports={}
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];reports[key]=read(r['path'])
        csr=reports['csr'];assert csr['verification_complete'] and not csr['failures'] and csr['groups']==56064 and csr['rejections']==24
        assert oracles(csr)==oracles(reference)
        for path,digest in csr['source_sha256'].items():artifact(path,digest)
        assert csr['validator_sha256']==sha(root/'validation/compare_isolation_csr.py')
        dense=reports['dense'];assert all(r['passed'] for r in dense['checks'])
        missing=reports['missing'];assert missing['verification_complete'] and not missing['failures'] and missing['fixtures']==132 and missing['groups']==8960 and missing['rejections']==4
        guard=reports['old_guards'];assert guard['verification_complete'] and len(guard['checks'])==11 and all(r['passed'] for r in guard['checks'])
        memory=read(data['memory']['path']);assert sha(data['memory']['path'])==data['memory']['sha256'] and memory['passed']
        assert memory['executable_sha256']==data['binaries']['test_isolation_csr']['sha256']
        assert memory['dense_design_bytes']==memory['full_sized_temporary_bytes']==24000000000
        summary[profile]=dict(native_programs=6,new_guards=6,fixtures=792,groups=56064,paired_rejections=24,
            dense_groups=len(dense['checks']),missing_groups=8960,old_guards=11,independent=independent(csr),peak_working_set_bytes=memory['peak_working_set_bytes'])
    work=Path((out/'workspace.txt').read_text().strip()).resolve()
    names={'reference_isolation_csr_driver.exe','test_isolation_csr.exe','test_isolation_csr_v2.exe'}
    paths=[Path(p) for p in deleted if Path(p).parent==work] if cleanup else list(work.glob('*.exe'));assert {p.name for p in paths}==names
    for path in paths:
        digest=deleted[str(path)]['sha256'] if cleanup else sha(path);binaries[str(path)]=digest;artifact(str(path),digest)
    preliminary=read(out/'preliminary_native.json');assert preliminary['passed'];artifact(preliminary['executable'],preliminary['executable_sha256'])
    artifact(str(work/'reference_isolation_csr_driver.exe'),first['executable_sha256'])
    artifact(str(work/'test_isolation_csr.exe'),read(out/'preliminary_memory.json')['executable_sha256'])
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        if path=='src/sklearn_isolation_forest.f90':continue
        old=subprocess.run(['git','show','61887ef:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==286
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_isolation_csr.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,baseline='61887ef',unchanged_native_sources=unchanged,baseline_comparison='Git blobs with CRLF normalized to LF',
        executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('IsolationForest CSR verification PASS: two profiles, stable 792-case Source oracles, independent tree replay and 286 unchanged sources',flush=True)


if __name__=='__main__':main()
