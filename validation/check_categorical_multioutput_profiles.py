"""Reproduce categorical multioutput/chain and retained checked/scoped optimized audits."""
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
MODULES = ['sklearn_multioutput','sklearn_response_storage','sklearn_matrix_classification','sklearn_pipeline','sklearn_search_adapters','sklearn_matrix_models','sklearn_matrix_responses','sklearn_matrix_scorers','sklearn_metric_scorers','sklearn_scorers','sklearn_search','sklearn_validation','sklearn']
PROGRAMS = ['test_categorical_multioutput','test_multioutput','test_classifier_chain',
 'test_incremental_multioutput','test_multioutput_boosting','test_mlp_meta','test_regressor_chain','test_sgd_clone']
DRIVERS = ['reference_categorical_multioutput_driver','reference_incremental_multioutput_driver',
 'reference_multioutput_driver','reference_classifier_chain_driver','invalid_input_driver']
FACADE = (ROOT/'test/test_categorical_multioutput.f90').read_text().replace(
 'use sklearn_multioutput,only:', 'use sklearn,only:', 1)





def main():
    ap = argparse.ArgumentParser()
    for key in ['objects', 'archive', 'compiler', 'shim', 'report']:
        ap.add_argument('--'+key, required=True, type=Path)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    args = ap.parse_args()
    for key in ['objects', 'archive', 'compiler', 'shim', 'report']:
        setattr(args, key, getattr(args, key).resolve())
    os.environ['PATH'] = str(args.compiler.parent)+os.pathsep+os.environ.get('PATH', '')
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    paths = [f'src/{m}.f90' for m in MODULES]
    paths += [f'test/{p}.f90' for p in PROGRAMS]+[f'app/{p}.f90' for p in DRIVERS]
    paths += ['validation/check_categorical_multioutput_profiles.py','validation/compare_categorical_multioutput.py',
              'validation/compare_incremental_multioutput.py','validation/compare_multioutput.py',
              'validation/compare_classifier_chains.py','validation/check_invalid_inputs.py',
              'THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn_*.f90')]
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    import sklearn
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['multioutput.py', 'base.py', 'utils/_response.py','utils/validation.py',
               'model_selection/_validation.py', 'model_selection/_split.py',
               'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py','naive_bayes.py',
               'preprocessing/_label.py','linear_model/_stochastic_gradient.py','linear_model/_perceptron.py',
               'linear_model/_passive_aggressive.py','neural_network/_multilayer_perceptron.py','linear_model/_base.py','neighbors/_regression.py']}
    result = dict(verification_complete=False, profile=args.profile, sklearn=sklearn.__version__, archive_sha256=digest,
                  inputs_sha256=inputs, source_sha256=sources, compiler_sha256=sha(args.compiler),
                  shim_sha256=sha(args.shim), optimized_scope=MODULES if args.profile == 'optimized' else [],
                  native=[], comparisons={}, rebuilt_scope=MODULES, facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='categorical-multioutput-', dir=args.report.parent) as folder:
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
        # Rebuild the complete affected dependency closure in either profile.
        for module in MODULES:
            obj = work/(module+'.o')
            subprocess.run([str(args.compiler), *(['-O3','-funroll-loops'] if args.profile=='optimized' else harness), *flags, '-c',
                            str(ROOT/'src'/(module+'.f90')), '-o', str(obj)], check=True)
            objects.append(obj)
        result['objects_sha256'] = {p.name:sha(p) for p in objects}
        for folder, programs in [('test', PROGRAMS), ('app', DRIVERS)]:
            for program in programs:link(ROOT/folder/(program+'.f90'), work/(program+'.exe'))
        result['drivers_sha256']={n:sha(work/(n+'.exe')) for n in DRIVERS}
        probe = work/'facade_probe.f90'
        probe.write_text(FACADE)
        link(probe, work/'facade_probe.exe')
        subprocess.run([str(work/'facade_probe.exe')], check=True)
        result['facade_verified'] = True
        def executable(program, folder):
            return work/(program+'.exe')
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
        sys.path.insert(0, str(ROOT/'validation'))
        from check_invalid_inputs import CASES
        checks = []
        binary = executable('invalid_input_driver', 'app');before = sha(binary)
        for case, expected in CASES.items():
            if not case.startswith(('mo_', 'rch_', 'cch_')):continue
            run = subprocess.run([str(binary), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output[-2000:])
            checks.append(dict(case=case, expected=expected, passed=True))
        assert len(checks) == sum(case.startswith(('mo_', 'rch_', 'cch_')) for case in CASES) and sha(binary) == before
        result['retained_guards'] = dict(checks=checks, executable_sha256=before);checkpoint()
        for key,script,driver in [('categorical','compare_categorical_multioutput.py',DRIVERS[0]),
                                  ('incremental','compare_incremental_multioutput.py',DRIVERS[1])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--exe',str(executable(driver,'app')),
                            '--report',str(report)],check=True)
            result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
        for key,script,driver,filename in [
                ('multioutput','compare_multioutput.py',DRIVERS[2],'multioutput.json'),
                ('classifier_chains','compare_classifier_chains.py',DRIVERS[3],'classifier_chains.json')]:
            legacy=work/key
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',
                            str(executable(driver,'app')),'--profile',args.profile,
                            '--results-dir',str(legacy)],check=True)
            copied=args.report.with_name(args.report.stem+'_'+key+'.json')
            shutil.copyfile(legacy/filename,copied)
            result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied));checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'categorical multioutput/chain and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
