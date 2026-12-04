"""Fresh dense/CSR PCA builds, namespaced ARPACK and retained solver contracts."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

TESTS = ['test_arpack', 'test_pca_sparse', 'test_pca_search', 'test_pca_solvers', 'test_pca_probability',
         'test_cluster_decomposition', 'test_truncated_sparse', 'test_nmf_sparse', 'test_incremental_pca',
         'test_pipeline', 'test_pipeline_matrix', 'test_column_transformer', 'test_feature_union', 'test_frozen',
         'test_search', 'test_matrix_search', 'test_halving', 'test_validation', 'test_matrix_validation']
DRIVERS = ['reference_pca_sparse_driver', 'reference_pca_search_driver',
           'reference_pca_solvers_driver', 'reference_pca_probability_driver']
SCRIPTS = ['compare_pca_sparse.py', 'check_pca_sparse_memory.py', 'compare_pca_search.py',
           'compare_pca_solvers.py', 'compare_pca_probability.py']


def retained_sources(root):
    def previous(name):
        return subprocess.run(['git', 'show', '8372124:src/'+name], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, check=True).stdout
    old = previous('sklearn_decomposition.f90'); new = (root/'src/sklearn_decomposition.f90').read_text()
    def body(text, name):
        start = re.search(r'(?m)^  (?:real\(dp\) )?(?:subroutine|function) '+name+r'\b', text)
        end = re.search(r'(?m)^  end (?:subroutine|function)\b', text[start.end():])
        return text[start.start():start.end()+end.end()]
    for name in ['pca_fit', 'pca_transform', 'pca_inverse', 'pca_fit_transform', 'pca_rank_likelihood',
                 'pca_complete_columns', 'pca_covariance', 'pca_probability_factor']:
        assert body(old, name) == body(new, name), name
    old = previous('sklearn_randomized_svd_core.f90'); new = (root/'src/sklearn_randomized_svd_core.f90').read_text()
    assert old[old.index('\ncontains\n'):] == new[new.index('\ncontains\n'):], 'shared QR/SVD bodies changed'
    old = previous('sklearn_search_adapters.f90'); new = (root/'src/sklearn_search_adapters.f90').read_text()
    pca = re.compile(r'(?ms)^([ \t]*)type is\(pca\).*?(?=^\1(?:type is|class is|class default|end select))')
    new = new.replace('    type(pca)::fresh_pca\n', '')
    assert pca.sub('', old) == pca.sub('', new), 'non-PCA search adapter behavior changed'
    return True


def affected_modules(root):
    sources, dependencies = {}, {}
    for path in (root/'src').glob('*.f90'):
        text = path.read_text()
        names = re.findall(r'(?im)^\s*module\s+(?!procedure\b|function\b|subroutine\b)(\w+)', text)
        if not names:
            continue
        assert len(names) == 1, path
        name = names[0].lower(); sources[name] = path
        dependencies[name] = {s.lower() for s in re.findall(r'(?im)^\s*use\s+(\w+)', text)}
    affected = {'sklearn_arpack', 'sklearn_randomized_svd_core', 'sklearn_decomposition', 'sklearn_search_adapters'}
    while True:
        expanded = affected | {n for n, d in dependencies.items() if d & affected}
        if expanded == affected:
            break
        affected = expanded
    order, done = [], set()
    while done != affected:
        ready = sorted(n for n in affected-done if not ((dependencies[n] & affected)-done))
        assert ready, 'module dependency cycle'
        order.extend(ready); done.update(ready)
    return [(n, sources[n]) for n in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve(); work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True); a.report.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = affected_modules(root); vendor = sorted((root/'vendor/arpack/src').glob('*.f90'))
    files = [*[p for _, p in modules], *vendor, root/'vendor/arpack/PROVENANCE.json',
             root/'src/sklearn_sparse.f90', root/'src/sklearn_sparse_moments.f90', root/'src/sklearn_common.f90',
             *[root/'test'/(n+'.f90') for n in TESTS], *[root/'app'/(n+'.f90') for n in DRIVERS],
             *[root/'validation'/n for n in SCRIPTS], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', *[p for p in (root/'LICENSES').iterdir() if p.is_file()],
             *[p for p in deps.iterdir() if p.is_file()]]
    frozen = {str(p): sha(p) for p in files}
    preserved = retained_sources(root)
    provenance = json.loads((root/'vendor/arpack/PROVENANCE.json').read_text())
    for item in provenance['files']:
        assert hashlib.sha256((root/item['local']).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == item['adapted_sha256_normalized_lf']
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    optimized = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects = []
    for path in vendor:
        obj = work/(path.stem+'.o')
        subprocess.run([str(fc), *flags, *optimized, '-c', str(path), '-o', str(obj)], stdin=subprocess.DEVNULL, check=True)
        objects.append(obj)
    for name, path in modules:
        obj = work/(name+'.o')
        scoped = optimized if name in {'sklearn_arpack', 'sklearn_randomized_svd_core', 'sklearn_decomposition'} else checked
        subprocess.run([str(fc), *flags, *scoped, '-c', str(path), '-o', str(obj)], stdin=subprocess.DEVNULL, check=True)
        objects.append(obj)
    binaries, native = {}, []
    for folder, names in [('test', TESTS), ('app', DRIVERS)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')),
                *map(str, objects), str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence = {}
    def run(key, script, arguments, generated=None):
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(root/'validation'/script), *arguments,
                        *(['--report', str(report)] if generated is None else [])], stdin=subprocess.DEVNULL, check=True)
        if generated is not None:
            shutil.copy2(generated, report)
        nested = json.loads(report.read_text())
        assert nested.get('passed', True) and not nested.get('failures', [])
        if key == 'sparse':
            assert nested['configurations'] == 284 and nested['successful'] == 265 and nested['paired_rejections'] == 19
        if key == 'composition':
            assert len(nested['cases']) == 2 and not nested['cases'][0]['source_differences']
            assert all(len(c['independent_replays']) == 19 and all(r['passed'] for r in c['independent_replays']) for c in nested['cases'])
            assert all(c['case'] == 'near-degenerate' for c in nested['source_failures'])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    exe = lambda n: binaries[n]['path']
    legacy = 'release' if a.profile == 'optimized' else 'checked'
    run('sparse', SCRIPTS[0], ['--executable', exe(DRIVERS[0])])
    run('memory', SCRIPTS[1], ['--executable', exe(DRIVERS[0])])
    run('composition', SCRIPTS[2], ['--executable', exe(DRIVERS[1]), '--allow-spectral-diagnostics'])
    for key, script, driver in [('solvers', SCRIPTS[3], DRIVERS[2]), ('probability', SCRIPTS[4], DRIVERS[3])]:
        run(key, script, ['--executable', exe(driver), '--profile', legacy], root/'validation/results'/('pca_'+key+'_'+legacy+'.json'))
        invalid = root/'validation/results'/('pca_'+key+'_invalid_'+legacy+'.json')
        report = a.report.with_name(a.report.stem+'_'+key+'_invalid.json'); shutil.copy2(invalid, report)
        nested = json.loads(report.read_text()); assert all(c['passed'] for c in nested['checks'])
        evidence[key+'_invalid'] = dict(report=str(report), sha256=sha(report))
    assert frozen == {str(p): sha(p) for p in files}
    assert all(sha(b['path']) == b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True, profile=a.profile, native=native,
        evidence=evidence, binaries=binaries, inputs_sha256=frozen,
        objects_sha256={str(p): sha(p) for p in objects}, rebuilt_modules=[n for n, _ in modules],
        vendor_provenance_verified=True, retained_sources_verified=preserved), indent=2)+'\n')
    print(a.profile, 'sparse PCA profile COMPLETE', flush=True)


if __name__ == '__main__':
    main()
