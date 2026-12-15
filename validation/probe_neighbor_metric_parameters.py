"""Small checked dependency build; does not replace full fpm/O3 validation."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import build_neighbor_metric_parameters as cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-only', action='store_true', help='Run the targeted native regression only; no reference grids')
    args = parser.parse_args()
    out = cfg.OUT
    syntax_path = out / 'syntax_report.json'
    syntax = json.loads(syntax_path.read_text())
    assert syntax['status'] == 'passed'
    units = [Path(p) for p in syntax['completed']]
    assert len(units) == 87 and all(p.is_file() for p in units)
    if args.test_only:
        units = [p for p in units if p.parent.name != 'app']
    # Reuse only the dependency ordering. Every current unit is compiled below
    # and its current hash is frozen; the historical syntax result is no proof
    # of correctness for source changes made since that check.
    temp = Path(tempfile.gettempdir()).resolve()
    # The measured three-program probe uses about 50 MiB; the single-test
    # variant omits both drivers and their raw comparison reports.
    minimum_mib = 128 if args.test_only else 256
    assert shutil.disk_usage(temp).free >= minimum_mib * 1024**2, f'Need {minimum_mib} MiB for the small dependency probe'
    work = Path(tempfile.mkdtemp(prefix='fsklearn-neighbor-parameter-probe-')).resolve()
    c_sources = sorted((cfg.ROOT / 'src').glob('*.c'))
    inputs = [*units, *c_sources, cfg.FC, cfg.FC.with_name('gcc.exe'), Path(__file__), syntax_path]
    inputs += [cfg.ROOT / 'validation' / (name + '.py') for name in
               ['build_neighbor_metric_parameters', 'compare_neighbor_parameter_queries',
                'compare_neighbor_parameter_outputs', 'neighbor_parameter_reference']]
    report = dict(status='running',
                  scope='targeted checked dependency probe; full fpm/package and O3 validation still required',
                  workspace=str(work), inputs={str(p): cfg.sha(p) for p in inputs},
                  completed=[], binaries={}, comparisons={})
    report['test_only'] = args.test_only
    env = dict(os.environ, PATH=str(cfg.FC.parent) + os.pathsep + os.environ['PATH'],
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', GFORTRAN_ERROR_BACKTRACE='0')

    def save():
        (out / 'probe_package_report.json').write_text(json.dumps(report, indent=2) + '\n')

    def run(args, label, require_success=True):
        assert shutil.disk_usage(temp).free >= 50 * 1024**2, 'Disk headroom below 50 MiB'
        with (out / ('probe_' + label + '.log')).open('w') as log:
            result = subprocess.run(list(map(str, args)), cwd=work, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if require_success:
            assert result.returncode == 0, (label, result.returncode, str(out / ('probe_' + label + '.log')))
        return result.returncode

    try:
        save()
        objects = []
        drivers = []
        flags = ['-cpp', '-ffree-line-length-none', '-fcheck=all', '-fbacktrace',
                 '-ffpe-trap=invalid,zero,overflow', '-O0']
        for path in c_sources:
            obj = work / (path.stem + '.o')
            run([cfg.FC.with_name('gcc.exe'), '-std=c99', '-Wall', '-Wextra', '-Werror',
                 '-c', path, '-o', obj], path.stem)
            objects.append(obj)
        for index, path in enumerate(units):
            obj = work / (path.stem + '.o')
            run([cfg.FC, *flags, '-J', work, '-I', work, '-c', path, '-o', obj], path.stem)
            report['completed'].append(str(path))
            save()
            if path.parent.name in ['test', 'app']:
                exe = work / (path.stem + '.exe')
                run([cfg.FC, '-static-libgfortran', '-Wl,--strip-debug', obj, *reversed(objects), '-o', exe], path.stem + '_link')
                report['binaries'][path.stem] = dict(sha256=cfg.sha(exe), bytes=exe.stat().st_size)
                if path.parent.name == 'test':
                    run([exe], path.stem + '_run')
                    report['native_test'] = 'passed'
                else:
                    label = 'queries' if path.stem.endswith('queries') else 'outputs'
                    drivers.append((label, exe))
            else:
                objects.append(obj)
            print(index + 1, '/', len(units), path.stem, flush=True)
        for label, exe in drivers:
            comparison = out / ('probe_parameter_' + label + '.json')
            comparison.unlink(missing_ok=True)
            code = run([sys.executable, cfg.ROOT / 'validation' / ('compare_neighbor_parameter_' + label + '.py'),
                        '--executable', exe, '--report', comparison], label + '_comparison', require_success=False)
            report['comparisons'][label] = dict(path=str(comparison), returncode=code,
                                                sha256=cfg.sha(comparison) if comparison.exists() else None)
            save()
            print(label, 'comparison exit:', code, flush=True)
        assert all(cfg.sha(p) == h for p, h in report['inputs'].items())
        report['status'] = ('passed_native_regression_only' if args.test_only else 'passed_targeted_only' if all(v['returncode']==0 for v in report['comparisons'].values())
                            else 'failed_comparisons')
    except BaseException as error:
        report.update(status='failed', reason=repr(error))
        raise
    finally:
        assert work.parent == temp and work.name.startswith('fsklearn-neighbor-parameter-probe-')
        entries = [work, *work.rglob('*')]
        assert not any(p.is_symlink() or p.is_junction() or
                       (getattr(p.lstat(), 'st_file_attributes', 0) & 0x400) for p in entries)
        files = [p for p in entries if p.is_file()]
        removed = dict(files=len(files), logical_bytes=sum(p.stat().st_size for p in files))
        shutil.rmtree(work)
        report['cleanup'] = dict(removed=not work.exists(), **removed)
        save()
    if report['status'] not in ['passed_targeted_only', 'passed_native_regression_only']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
