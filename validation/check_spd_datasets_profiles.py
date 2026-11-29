"""Reproduce checked/scoped optimized SPD and retained dataset audits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES = ['sklearn_nystroem_svd', 'sklearn_spd_datasets', 'sklearn_datasets', 'sklearn']
PROGRAMS = ['test_spd_datasets', 'test_geometric_datasets', 'test_structured_datasets',
            'test_sample_generators', 'test_regression_datasets', 'test_classification_datasets',
            'test_multilabel_datasets', 'test_bicluster_datasets', 'test_datasets_gp',
            'test_nystroem_svd', 'test_kernel_approximation', 'test_nystroem_csr']
DRIVERS = ['reference_spd_datasets_driver', 'reference_geometric_datasets_driver']
FACADE = '''program facade_probe
use sklearn, only: make_spd_matrix,dp
implicit none
real(dp),allocatable::x(:,:)
x=make_spd_matrix(1,42)
if(abs(x(1,1)-1.9507143064099162_dp)>1.e-14_dp) error stop 'facade generator'
end program
'''


def main():
    parser = argparse.ArgumentParser()
    for key in ['objects', 'binaries', 'archive', 'compiler', 'shim', 'report']:
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    args = parser.parse_args()
    for key in ['objects', 'binaries', 'archive', 'compiler', 'shim', 'report']:
        setattr(args, key, getattr(args, key).resolve())
    os.environ['PATH'] = str(args.compiler.parent)+os.pathsep+os.environ.get('PATH', '')
    paths = [f'src/{m}.f90' for m in MODULES]
    paths += [f'test/{p}.f90' for p in PROGRAMS]+[f'app/{p}.f90' for p in DRIVERS]
    paths += ['src/sklearn_common.f90', 'src/sklearn_legacy_rng.f90',
              'validation/compare_spd_datasets.py', 'validation/compare_geometric_datasets.py',
              'validation/check_spd_datasets_profiles.py', 'THIRD_PARTY_NOTICES.md',
              'LICENSE', 'LICENSES/scifort-linalg-LICENSE.md', 'LICENSES/scikit-learn-COPYING']
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    result = dict(verification_complete=False, profile=args.profile, archive_sha256=digest,
                  inputs_sha256=inputs, compiler_sha256=sha(args.compiler), shim_sha256=sha(args.shim),
                  optimized_scope=MODULES if args.profile == 'optimized' else [], native=[], comparisons={},
                  facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():
        args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='spd-datasets-', dir=args.report.parent) as folder:
        work = Path(folder)
        frozen = work/'checked.a'
        shutil.copyfile(args.archive, frozen)
        assert sha(frozen) == digest == sha(args.archive)
        objects = []
        flags = ['-J'+str(work), '-I'+str(work), '-I'+str(args.objects)]
        harness = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
        def link(source, binary):
            subprocess.run([str(args.compiler), *harness, *flags, str(source),
                            *map(str, reversed(objects)), str(frozen), '-static-libgfortran',
                            str(args.shim), '-Wl,--wrap=setlocale', '-o', str(binary)], check=True)
        if args.profile == 'optimized':
            for module in MODULES:
                obj = work/(module+'.o')
                subprocess.run([str(args.compiler), '-O3', '-funroll-loops', *flags, '-c',
                                str(ROOT/'src'/(module+'.f90')), '-o', str(obj)], check=True)
                objects.append(obj)
            result['optimized_objects_sha256'] = {p.name:sha(p) for p in objects}
            for folder, programs in [('test', PROGRAMS), ('app', DRIVERS)]:
                for program in programs:
                    link(ROOT/folder/(program+'.f90'), work/(program+'.exe'))
        probe = work/'facade_probe.f90'
        probe.write_text(FACADE)
        link(probe, work/'facade_probe.exe')
        subprocess.run([str(work/'facade_probe.exe')], check=True)
        result['facade_verified'] = True
        def executable(program, folder):
            return work/(program+'.exe') if args.profile == 'optimized' else args.binaries/folder/(program+'.exe')
        def native(program):
            binary = executable(program, 'test')
            before = sha(binary)
            run = subprocess.run([str(binary)], text=True, capture_output=True)
            assert run.returncode == 0, (program, run.stdout[-1000:], run.stderr[-2000:])
            assert sha(binary) == before
            print(program, 'PASS', flush=True)
            return dict(program=program, binary_sha256=before, passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            result['native'] = list(pool.map(native, PROGRAMS))
        checkpoint()
        for key, script, driver in [('spd', 'compare_spd_datasets.py', DRIVERS[0]),
                                    ('geometric', 'compare_geometric_datasets.py', DRIVERS[1])]:
            report = args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable, str(ROOT/'validation'/script), '--executable',
                            str(executable(driver, 'app')), '--profile', args.profile,
                            '--report', str(report)], check=True)
            result['comparisons'][key] = dict(report=str(report), sha256=sha(report))
            checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    result['verification_complete'] = True
    checkpoint()
    print(args.profile, 'SPD and retained dataset audits COMPLETE', flush=True)


if __name__ == '__main__':
    main()
