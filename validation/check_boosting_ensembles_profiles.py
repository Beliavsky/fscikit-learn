"""Reproduce boosting voting/stacking and retained checked/scoped optimized audits."""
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
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES = ['sklearn_voting', 'sklearn_stacking', 'sklearn_ensemble', 'sklearn']
PROGRAMS = ['test_boosting_ensembles', 'test_voting', 'test_stacking',
            'test_hist_boosting', 'test_gradient_boosting_warm_start']
DRIVERS = ['reference_boosting_ensembles_driver', 'boosting_ensembles_invalid_driver',
           'reference_voting_driver', 'reference_stacking_driver', 'invalid_input_driver']
FACADE = """program facade_probe
use sklearn, only: dp,voting_classifier,voting_estimator,hist_gradient_boosting_classifier
implicit none
type(voting_classifier)::model
type(voting_estimator)::bases(1)
type(hist_gradient_boosting_classifier)::base
real(dp)::x(12,1)
real(dp),allocatable::p(:,:)
integer::i,y(12)
x(:,1)=[(real(i,dp),i=1,12)];y=[(mod(i,2),i=1,12)]
base%max_iter=2;base%min_samples_leaf=1;bases(1)%name='hist'
allocate(bases(1)%estimator,source=base);model%voting='soft'
call model%fit(x,y,bases)
p=model%predict_proba(x)
if(any(shape(p)/=[12,2])) error stop 'boosting voting facade'
end program
"""



def main():
    ap = argparse.ArgumentParser()
    for key in ['objects', 'binaries', 'archive', 'compiler', 'shim', 'report']:
        ap.add_argument('--'+key, required=True, type=Path)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    args = ap.parse_args()
    for key in ['objects', 'binaries', 'archive', 'compiler', 'shim', 'report']:
        setattr(args, key, getattr(args, key).resolve())
    os.environ['PATH'] = str(args.compiler.parent)+os.pathsep+os.environ.get('PATH', '')
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    paths = [f'src/{m}.f90' for m in MODULES]
    paths += [f'test/{p}.f90' for p in PROGRAMS]+[f'app/{p}.f90' for p in DRIVERS]
    paths += ['src/sklearn_base_dispatch.f90','src/sklearn_ieee_math.f90','src/sklearn_composite_scores.f90',
              'src/sklearn_sgd_clone.f90', 'src/sklearn_classic_gradient_boosting.f90',
              'src/sklearn_hist_gradient_boosting.f90', 'src/sklearn_common.f90',
              'validation/compare_boosting_ensembles.py', 'validation/check_boosting_ensembles_invalid_inputs.py',
              'validation/compare_voting.py','validation/compare_stacking.py',
              'validation/compare_calibrated_boosting.py','validation/compare_classifier_chains.py',
              'validation/compare_weighted_trees.py','validation/fixtures/stacking_logistic_roundoff.json',
              'validation/check_invalid_inputs.py', 'validation/check_boosting_ensembles_profiles.py',
              'THIRD_PARTY_NOTICES.md', 'LICENSE', 'LICENSES/scikit-learn-COPYING']
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    import sklearn
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['ensemble/_voting.py','ensemble/_stacking.py','base.py','utils/_response.py',
               'model_selection/_validation.py', 'model_selection/_split.py',
               'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py']}
    result = dict(verification_complete=False, profile=args.profile, archive_sha256=digest,
                  inputs_sha256=inputs, source_sha256=sources, compiler_sha256=sha(args.compiler),
                  shim_sha256=sha(args.shim), optimized_scope=MODULES if args.profile == 'optimized' else [],
                  native=[], comparisons={}, facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='boosting-ensembles-', dir=args.report.parent) as folder:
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
                for program in programs:link(ROOT/folder/(program+'.f90'), work/(program+'.exe'))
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
        with ThreadPoolExecutor(max_workers=4) as pool:result['native'] = list(pool.map(native, PROGRAMS))
        checkpoint()
        for key, script, driver in [('boosting', 'compare_boosting_ensembles.py', DRIVERS[0]),
                                    ('boosting_guards', 'check_boosting_ensembles_invalid_inputs.py', DRIVERS[1])]:
            report = args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable, str(ROOT/'validation'/script), '--executable',
                            str(executable(driver, 'app')), '--profile', args.profile, '--report', str(report)], check=True)
            result['comparisons'][key] = dict(report=str(report), sha256=sha(report));checkpoint()
        for key,script,driver,filename in [
                ('voting','compare_voting.py',DRIVERS[2],'voting.json'),
                ('stacking','compare_stacking.py',DRIVERS[3],'stacking_checked.json')]:
            legacy=work/key
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',
                            str(executable(driver,'app')),
                            '--results-dir',str(legacy)],check=True)
            copied=args.report.with_name(args.report.stem+'_'+key+'.json')
            shutil.copyfile(legacy/filename,copied)
            result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied));checkpoint()
        sys.path.insert(0, str(ROOT/'validation'))
        from check_invalid_inputs import CASES
        checks = []
        binary = executable(DRIVERS[4], 'app');before = sha(binary)
        for case, expected in CASES.items():
            if not case.startswith(('stk_', 'vot_')):continue
            run = subprocess.run([str(binary), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output[-2000:])
            checks.append(dict(case=case, expected=expected, passed=True))
        assert len(checks) == 79 and sha(binary) == before
        result['retained_guards'] = dict(checks=checks, executable_sha256=before);checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'boosting voting/stacking and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
