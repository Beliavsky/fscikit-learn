"""Verify text callback evidence and plan bounded, hash-checked EXE cleanup."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import io
import tarfile
import shutil
import subprocess
import numpy as np
from sklearn.utils import murmurhash3_32
from collections import Counter



def matrix_certificate(record):
    c=record['config'];v=record['native'];tokens=v['tokens'];rows=len(tokens)
    matrix=np.zeros(v['shape']);indptr=v['indptr'];indices=v['indices'];data=v['data']
    for i in range(rows):
        for j in range(indptr[i],indptr[i+1]):matrix[i,indices[j]]=data[j]
    if c['family']==0:
        expected=np.zeros((rows,31));expected_indices=[];expected_ptr=[0]
        for i,words in enumerate(tokens):
            counts={}
            for word in words:
                hashed=int(murmurhash3_32(word,seed=0,positive=False));column=abs(hashed)%31
                counts[column]=counts.get(column,0)+(1 if hashed>=0 else -1)
            for column in sorted(counts):
                expected_indices.append(column);expected[i,column]=1 if c['binary'] else counts[column]
            expected_ptr.append(len(expected_indices))
        assert indices==expected_indices and indptr==expected_ptr
    else:
        vocabulary=sorted(set(word for words in tokens for word in words));lookup={word:i for i,word in enumerate(vocabulary)}
        counts=np.zeros((rows,len(vocabulary)),dtype=np.int64 if c['family']==1 else float)
        for i,words in enumerate(tokens):
            for word in words:counts[i,lookup[word]]+=1
        if c['binary']:counts=(counts!=0).astype(counts.dtype)
        chosen=np.arange(len(vocabulary))
        if c['maximum'] and len(vocabulary)>c['maximum']:chosen=np.sort(np.argsort(-counts.sum(axis=0))[:c['maximum']])
        names=[vocabulary[i] for i in chosen];assert names==v['names']
        expected=counts[:,chosen].astype(float)
        if c['family']==2:
            idf=np.log((1+rows)/(1+np.count_nonzero(expected,axis=0)))+1
            assert np.allclose(idf,v['idf'],rtol=3e-13,atol=3e-13)
            expected*=idf
    if c['family']!=1 and c['norm']:
        divisor=np.abs(expected).sum(axis=1) if c['norm']==1 else np.sqrt((expected*expected).sum(axis=1))
        expected=np.divide(expected,divisor[:,None],out=np.zeros_like(expected),where=divisor[:,None]!=0)
    assert matrix.shape==expected.shape and np.allclose(matrix,expected,rtol=3e-13,atol=3e-13)
    return float(np.max(abs(matrix-expected),initial=0))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-cleanup', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root/'validation/results/text_callbacks'
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load = lambda p: json.loads(Path(p).read_text(encoding='utf8'))
    reports = {}
    plan = load(out/'cleanup_plan.json') if args.after_cleanup else None
    removed = {r['path']: r for r in plan['files']} if plan else {}

    def check(path, digest):
        p = Path(path).resolve()
        if str(p) in removed:
            assert not p.exists() and removed[str(p)]['sha256'] == digest, str(p)
        else:
            assert sha(p) == digest, str(p)

    def report(path):
        p = Path(path).resolve()
        reports[str(p)] = sha(p)
        return load(p)

    package = report(out/'package.json')
    assert package['passed'] and package['returncode'] == 0
    for p, digest in package['inputs_sha256'].items(): check(p, digest)
    check(out/'package.log', package['log_sha256'])
    for p, digest in package['binaries_sha256'].items(): check(p, digest)
    snapshot = report(out/'snapshot.json')
    assert len(snapshot) == 289
    missing_origins = []
    for original, item in snapshot.items():
        check(item['copy'], item['sha256'])
        if Path(original).exists(): check(original, item['sha256'])
        else: missing_origins.append(original)
    consumer = report(out/'consumer_artifacts.json')
    assert len(consumer) == 3
    for original, item in consumer.items():
        check(item['copy'], item['sha256'])
        if Path(original).exists(): check(original, item['sha256'])
    assert sha(out/'consumer_manifest.toml') == package['manifest_sha256']
    assert sha(out/'consumer_main.f90') == package['example_copy_sha256']
    symbols = report(out/'package_symbols.json')
    assert symbols['verified'] and len(symbols['required_symbols']) == 3
    check(symbols['archive'], symbols['archive_sha256'])
    nm = Path('C:/Programs/Octave-11.1.0/mingw64/bin/nm.exe')
    result = subprocess.run([str(nm), symbols['archive']], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, check=True)
    assert all(s in result.stdout for s in symbols['required_symbols'])
    
    original = report(out/'attempt1/diagnostic.json')
    diagnostic = report(out/'diagnostic.json')
    assert original['configurations'] == 864 and not original['failures']
    assert diagnostic['configurations'] == 1152 and not diagnostic['failures']
    for old, new in zip(original['records'], diagnostic['records'][:864]):
        assert old['config'] == new['config'] and old['source'] == new['source']
    summaries = {}
    expected_audits = {'callbacks', 'hashing', 'learned', 'fixed', 'tfidf', 'csr_guards', 'fixed_guards'}
    programs = dict(hashing='reference_hashing_vectorizer_driver', learned='reference_text_csr_driver',
                    fixed='reference_text_fixed_driver', tfidf='reference_tfidf_csr_driver')
    scripts = dict(hashing='compare_hashing_vectorizer.py', learned='compare_text_csr.py',
                   fixed='compare_text_fixed.py', tfidf='compare_tfidf_csr.py')
    expected_counts = dict(hashing=(1779,14232), learned=(304,3880), fixed=(696,12752), tfidf=(162,880))
    for profile in ['checked', 'optimized']:
        data = report(out/(profile+'.json'))
        assert data['status'] == 'complete' and len(data['native']) == 9
        assert all(t['returncode'] == 0 for t in data['native'])
        assert len(data['guards']) == 8
        messages = dict(analyzer_unset='analyzer callback is unset', accent_unset='accent callback is unset',
                        token_unallocated='text callback token is unallocated', analyzer_unallocated='text callback token is unallocated',
                        preprocess_utf8='UTF-8', accent_utf8='UTF-8', token_utf8='UTF-8', count_unset='analyzer callback is unset')
        assert {t['mode'] for t in data['guards']} == set(messages)
        for t in data['guards']:
            assert t['returncode'] != 0 and 'fscikit-learn:' in t['stdout'] and messages[t['mode']] in t['stdout']
            assert not any(v in t['stderr'] for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        for path,digest in data['inputs_sha256'].items():check(path,digest)
        assert len(data['retained_objects']) == 4
        for origin,item in data['retained_objects'].items():
            check(item['copy'],item['sha256'])
            if Path(origin).exists():check(origin,item['sha256'])
            if Path(origin).suffix == '.mod':assert item['sha256'] == sha(out/'deps_fresh'/Path(origin).name)
        for path,digest in data['objects_sha256'].items():assert data['retained_objects'][path]['sha256']==digest
        for item in data['binaries'].values():check(item['path'],item['sha256'])
        assert set(data['audits']) == expected_audits
        counts = {}
        for name,item in data['audits'].items():
            assert item['returncode']==0
            check(item['path'],item['sha256']);r=report(item['path'])
            if name == 'callbacks':
                assert (r['configurations'],r['accepted'],r['rejected']) == (1152,1152,0) and not r['failures']
                assert r['rtol']==r['atol']==3e-13
                assert r['versions']==dict(sklearn='1.6.1',numpy='2.2.6',scipy='1.15.3')
                for path,digest in r['inputs_sha256'].items():check(path,digest)
                maximum=0
                for old,current in zip(diagnostic['records'],r['records']):
                    assert old['config']==current['config'] and old['source']==current['source'] and not current['differences']
                    source,native=current['source'],current['native']
                    for field in source:
                        if field in ['data','idf']:
                            assert np.asarray(native[field]).shape==np.asarray(source[field]).shape
                            assert np.allclose(native[field],source[field],rtol=3e-13,atol=3e-13,equal_nan=True)
                        else:assert native[field]==source[field]
                    maximum=max(maximum,matrix_certificate(current))
                independent=report(out/(profile+'_independent.json'))
                assert independent['certificates']==1152 and independent['maximum_reconstruction_error']==maximum
                for path,digest in independent['inputs_sha256'].items():check(path,digest)
                counts[name]=dict(configurations=1152,independent_certificates=1152,maximum_reconstruction_error=maximum)
            elif name.endswith('_guards'):
                assert r['verification_complete'] and all(t['passed'] for t in r['cases'])
                assert len(r['cases'])==(18 if name=='csr_guards' else 15)
                counts[name]=len(r['cases'])
            else:
                assert r['verification_complete']
                if name=='hashing':
                    assert all(set(t)=={'fixture','field','max_abs_error'} for t in r['checks'])
                    assert all(0<=t['max_abs_error']<=2.1e-14 for t in r['checks'])
                    assert all(t['max_abs_error']==0 for t in r['checks'] if t['field'] not in ['data','row_norms'])
                else:assert all(t['passed'] for t in r['checks'])
                assert (r['fixtures'],r['comparison_groups'])==expected_counts[name]
                assert len(r['checks'])==r['comparison_groups']
                assert r['executable_sha256']==data['binaries'][programs[name]]['sha256']
                check(root/'validation'/scripts[name],r['validator_sha256'])
                import sklearn
                for path,digest in r['source_sha256'].items():check(Path(sklearn.__file__).parent/path,digest)
                if name=='hashing':
                    assert len(r['rejections'])==13 and len(r['analyzer_fingerprints'])==1779
                    assert all(t['source_sha256']==t['native_sha256'] for t in r['analyzer_fingerprints'])
                counts[name]=dict(fixtures=r['fixtures'],groups=r['comparison_groups'],matched_source_rejections=len(r.get('source_rejections',[])))
        item=data['memory'];check(item['path'],item['sha256']);memory=report(item['path'])
        assert memory['passed'] and memory['returncode']==0 and memory['dense_design_bytes']==16000000000
        assert 0<memory['peak_working_set_bytes']<memory['limit_bytes']==128*1024**2
        assert memory['executable_sha256']==data['binaries']['test_text_callbacks']['sha256']
        check(root/'validation/check_text_callbacks_memory.py',memory['runner_sha256'])
        summaries[profile]=dict(native_tests=8,examples=1,guards=8,audits=counts,peak_working_set_bytes=memory['peak_working_set_bytes'])
    paths = subprocess.run(['git', 'ls-files', 'src'], cwd=root, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, check=True).stdout.splitlines()
    archived = subprocess.run(['git', 'archive', '4f4b04e', 'src'], cwd=root,
                              stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout
    changed = {'src/sklearn_hashing_text.f90', 'src/sklearn_feature_extraction_text.f90'}
    unchanged = {}
    with tarfile.open(fileobj=io.BytesIO(archived)) as baseline:
        members = {m.name: m for m in baseline.getmembers() if m.isfile()}
        assert set(members) == set(paths)
        for name in paths:
            if name in changed: continue
            original = baseline.extractfile(members[name]).read()
            assert (root/name).read_bytes().replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n'), name
            unchanged[str(root/name)] = sha(root/name)
    assert len(unchanged) == 284
    if args.after_cleanup:
        verified = load(out/'verification.json')
        assert verified['verifier_sha256'] == sha(__file__)
        for key in ['reports_sha256', 'unchanged_sources_sha256']:
            for p, digest in verified[key].items(): check(p, digest)
        assert all(not Path(p).exists() for p in removed)
        result = dict(all_planned_executables_removed=True, files=len(removed),
                      removed_bytes=sum(t['bytes'] for t in removed.values()),
                      retained_artifacts_verified=True, free_bytes=shutil.disk_usage(out).free)
        (out/'cleanup.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result)); return
    roots = [Path((out/'workspace.txt').read_text().strip()).resolve(), Path(package['workspace']).resolve()]
    temporary = Path(os.environ['TEMP']).resolve()
    files = []
    for work in roots:
        assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-text-callbacks-') and not work.is_symlink()
        for p in work.rglob('*.exe'):
            target = p.resolve()
            assert target.is_relative_to(work) and not p.is_symlink()
            files.append(dict(path=str(target), bytes=p.stat().st_size, sha256=sha(p)))
    assert len({t['path'] for t in files}) == len(files)
    (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str, roots)), files=files), indent=2)+'\n')
    result = dict(artifact_verification_complete=True, implementation='443fcd8',
                  overall_sklearn_translation_complete=False, universal_numerical_parity=False,
                  profiles=summaries, missing_original_snapshot_files=missing_origins,
                  initial_864_source_oracles_unchanged=True, callback_source_oracles_unchanged=True,
                  verifier_sha256=sha(__file__), reports_sha256=reports,
                  unchanged_sources_sha256=unchanged)
    (out/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Verified both profiles; cleanup planned:', len(files), 'executables,', sum(t['bytes'] for t in files), 'bytes')


if __name__ == '__main__': main()
