"""Fresh checked/scoped optimized FeatureAgglomeration integration evidence."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys


def retained(root):
    old = subprocess.run(['git', 'show', 'f2a787b:src/sklearn_cluster.f90'],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout
    new = (root/'src/sklearn_cluster.f90').read_text()
    def region(text, start, end):
        return text[text.index(start):text.index(end, text.index(start))]
    fit_start = '  subroutine feature_agg_fit(self,x)'
    old_fit = region(old, fit_start, '  function feature_agg_transform')
    new_fit = region(new, fit_start, '  subroutine feature_pooling_controls')
    assert old_fit.replace("    call require(any(self%pooling_func==['mean  ','median','max   ']),'unknown feature pooling function')",
                           '    call feature_pooling_controls(self)') == new_fit
    old_ft = region(old, '  function feature_agg_fit_transform', '  function birch_center_norms')
    assert old_ft == region(new, '  function feature_agg_fit_transform', '  function birch_center_norms')
    for start, end in [('  public :: feature_agglomeration', '  public :: birch'),
                       ('  type :: feature_agglomeration', '  end type'),
                       (fit_start, '  function birch_center_norms')]:
        old = old.replace(region(old, start, end), region(new, start, end), 1)
    assert old == new, 'unrelated clustering source changed'
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args(); root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve()
    work = a.report.resolve().parent/a.report.stem; work.mkdir(parents=True, exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests = ['test_feature_pooling', 'test_feature_agglomeration', 'test_linkage_tree',
             'test_single_tree', 'test_structured_ward', 'test_cluster_decomposition',
             'test_weighted_kmeans', 'test_elkan_kmeans', 'test_birch',
             'test_affinity_propagation', 'test_mean_shift_seeding',
             'test_spectral_controls', 'test_spectral_qr', 'test_cluster_functions']
    drivers = ['reference_feature_pooling_driver', 'reference_feature_agglomeration_driver']
    scripts = ['compare_feature_pooling.py', 'compare_feature_agglomeration.py',
               'check_feature_pooling_guards.py', 'check_feature_pooling_memory.py']
    files = [root/'src/sklearn_cluster.f90', root/'src/sklearn.f90',
             *[root/'test'/(n+'.f90') for n in tests], *[root/'app'/(n+'.f90') for n in drivers],
             *[root/'validation'/n for n in scripts], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', root/'LICENSES/scikit-learn-COPYING',
             root/'LICENSES/numpy-COPYING', *deps.glob('*')]
    frozen = {str(p): sha(p) for p in files}; preserved = retained(root)
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    obj = work/'sklearn_cluster.o'
    subprocess.run([str(fc), *flags, *scoped, '-c', str(root/'src/sklearn_cluster.f90'), '-o', str(obj)],
                   stdin=subprocess.DEVNULL, check=True)
    facade = work/'sklearn.o'
    subprocess.run([str(fc), *flags, *checked, '-c', str(root/'src/sklearn.f90'), '-o', str(facade)],
                   stdin=subprocess.DEVNULL, check=True)
    binaries = {}; native = []
    for folder, names in [('test', tests), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')), str(obj),
                            str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                            '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence = {}
    for key, script, driver in [('source', scripts[0], drivers[0]), ('legacy', scripts[1], drivers[1]),
                                 ('guards', scripts[2], tests[0]), ('memory', scripts[3], drivers[0])]:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(root/'validation'/script), '--executable', binaries[driver]['path'],
                        '--report', str(report), *(['--workers', '4'] if key == 'source' else [])],
                       stdin=subprocess.DEVNULL, check=True)
        nested = json.loads(report.read_text()); assert nested.get('passed', True) and not nested.get('failures', [])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    assert frozen == {str(p): sha(p) for p in files}
    for b in binaries.values(): assert sha(b['path']) == b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True, profile=a.profile, evidence=evidence,
        binaries=binaries, native=native, inputs_sha256=frozen,
        objects_sha256={str(p): sha(p) for p in [obj, facade]}, retained_sources_verified=preserved), indent=2)+'\n')
    print(a.profile, 'Feature pooling profile COMPLETE', flush=True)


if __name__ == '__main__': main()
