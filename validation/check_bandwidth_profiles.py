"""Fresh checked/scoped optimized batched bandwidth integration evidence."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys


def retained(root):
    def previous(name):
        return subprocess.run(['git','show','013f0bc:src/'+name+'.f90'], stdin=subprocess.DEVNULL,
            capture_output=True,text=True,check=True).stdout
    old=previous('sklearn_cluster');new=(root/'src/sklearn_cluster.f90').read_text()
    start='  real(dp) function estimate_bandwidth(';end='  logical function mode_before'
    old=old.replace('  use sklearn_neighbors,only:nearest_neighbors\n',
        '  use sklearn_neighbors,only:nearest_neighbors\n  use sklearn_boosting_loss,only:bandwidth_sum=>boosting_sum\n',1)
    old=old[:old.index(start)]+new[new.index(start):new.index(end)]+old[old.index(end):]
    assert old==new,'unrelated clustering calculation changed'
    old=previous('sklearn_neighbor_gram');new=(root/'src/sklearn_neighbor_gram.f90').read_text()
    start=' real(dp)function neighbor_middle_term'
    assert old[:old.index(start)]==new[:new.index(start)],'row norm changed'
    for name in ['sklearn_neighbors','sklearn_neighbor_query','sklearn_neighbor_selection',
                 'sklearn_neighbor_tree','sklearn_neighbor_ball_tree','sklearn_boosting_loss','sklearn']:
        assert previous(name)==(root/'src'/(name+'.f90')).read_text(),name+' changed'
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args(); os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1'); root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve()
    work = a.report.resolve().parent/a.report.stem; work.mkdir(parents=True, exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests = ['test_bandwidth_batches', 'test_mean_shift_seeding', 'test_modes_spectral', 'test_cluster_functions', 'test_cluster_decomposition', 'test_neighbor_gram', 'test_nearest_neighbors_queries', 'test_neighbor_tree', 'test_neighbor_ball_tree', 'test_neighbor_selection', 'test_functional_neighbor_graphs', 'test_neighbors_outlier', 'test_optics', 'test_affinity_propagation', 'test_feature_pooling', 'test_birch', 'test_single_tree', 'test_structured_ward']
    drivers = ['reference_bandwidth_batches_driver', 'reference_mean_shift_seeding_driver', 'reference_neighbor_gram_driver', 'reference_modes_density_driver']
    scripts = ['compare_bandwidth_batches.py', 'compare_mean_shift_seeding.py', 'compare_neighbor_gram.py', 'compare_modes_density.py', 'check_bandwidth_memory.py']
    files = [*[root/'src'/(n+'.f90') for n in ['sklearn_cluster','sklearn_neighbor_gram','sklearn_neighbor_query','sklearn_neighbors','sklearn_neighbor_tree','sklearn_neighbor_ball_tree','sklearn_boosting_loss','sklearn']],
             *[root/'test'/(n+'.f90') for n in tests], *[root/'app'/(n+'.f90') for n in drivers],
             *[root/'validation'/n for n in scripts], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', root/'LICENSES/scikit-learn-COPYING',
             root/'LICENSES/numpy-COPYING', root/'LICENSES/OpenBLAS-LICENSE', root/'LICENSES/OpenBLAS-level3-BSD', *deps.glob('*')]
    frozen = {str(p): sha(p) for p in files}; preserved = retained(root)
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects=[]
    for module in ['sklearn_neighbor_gram','sklearn_neighbor_query','sklearn_cluster']:
        obj=work/(module+'.o')
        subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],
            stdin=subprocess.DEVNULL,check=True);objects.insert(0,obj)
    facade = work/'sklearn.o'
    subprocess.run([str(fc), *flags, *checked, '-c', str(root/'src/sklearn.f90'), '-o', str(facade)],
                   stdin=subprocess.DEVNULL, check=True)
    binaries = {}; native = []
    for folder, names in [('test', tests), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')), *map(str,objects),
                            str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                            '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence = {}
    for key, script, driver in [('source',scripts[0],drivers[0]),('legacy',scripts[1],drivers[1]),
            ('gram',scripts[2],drivers[2]),('tails',scripts[2],drivers[2]),
            ('modes',scripts[3],drivers[3]),('memory',scripts[4],drivers[0])]:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(root/'validation'/script), '--executable', binaries[driver]['path'],
                        '--report', str(report), *(['--workers', '4'] if key == 'source' else ['--tails'] if key=='tails' else [])],
                       stdin=subprocess.DEVNULL, check=True)
        nested = json.loads(report.read_text()); assert nested.get('passed', True) and not nested.get('failures', [])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    assert frozen == {str(p): sha(p) for p in files}
    for b in binaries.values(): assert sha(b['path']) == b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True, profile=a.profile, evidence=evidence,
        binaries=binaries, native=native, inputs_sha256=frozen,
        objects_sha256={str(p): sha(p) for p in [*objects, facade]}, retained_sources_verified=preserved), indent=2)+'\n')
    print(a.profile, 'Batched bandwidth profile COMPLETE', flush=True)


if __name__ == '__main__': main()
