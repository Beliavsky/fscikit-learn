"""Reproduce incremental multioutput/chain and retained checked/scoped optimized audits."""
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
PROGRAMS = ['test_incremental_multioutput','test_multioutput_boosting','test_multioutput','test_regressor_chain',
 'test_classifier_chain','test_mlp_meta','test_mlp_matrix','test_pipeline_matrix','test_matrix_validation',
 'test_matrix_search','test_matrix_responses','test_sgd_clone']
DRIVERS = ['reference_multioutput_boosting_driver', 'multioutput_boosting_invalid_driver',
 'reference_multioutput_driver', 'reference_chain_driver', 'reference_classifier_chain_driver',
 'invalid_input_driver','reference_incremental_multioutput_driver','reference_mlp_meta_driver']
FACADE = (ROOT/'test/test_incremental_multioutput.f90').read_text().replace(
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
    paths += ['src/sklearn_sgd_clone.f90', 'src/sklearn_classic_gradient_boosting.f90',
              'src/sklearn_hist_gradient_boosting.f90', 'src/sklearn_common.f90',
              'validation/compare_multioutput_boosting.py', 'validation/check_multioutput_boosting_invalid_inputs.py',
              'validation/compare_multioutput.py', 'validation/compare_chains.py', 'validation/compare_classifier_chains.py',
              'validation/fixtures/regressor_chain_lazy_l2.json',
              'validation/check_invalid_inputs.py', 'validation/check_incremental_multioutput_profiles.py',
              'THIRD_PARTY_NOTICES.md', 'LICENSE', 'LICENSES/scikit-learn-COPYING']
    paths += ['validation/compare_incremental_multioutput.py','validation/compare_mlp_meta.py']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn_*.f90')]
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    import sklearn
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['multioutput.py', 'base.py', 'utils/_response.py',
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
    with tempfile.TemporaryDirectory(prefix='multioutput-boosting-', dir=args.report.parent) as folder:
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
        # Validate the repaired weight-capability probes against actual source fits.
        import numpy as np
        from sklearn.linear_model import LinearRegression
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.multioutput import MultiOutputRegressor,RegressorChain
        rows=np.arange(1,37);x=np.column_stack([rows%5+1,rows%7+1,rows%3+1]).astype(float)
        y=np.column_stack([2*x[:,0]-x[:,1]+1,x[:,1]+x[:,2]-2]);weights=rows/36
        capabilities=[]
        for constructor in [MultiOutputRegressor,RegressorChain]:
            model=constructor(LinearRegression()).fit(x,y,sample_weight=weights)
            error=float(np.max(np.abs(model.predict(x)-y)));assert error<1e-10
            capabilities.append(dict(wrapper=constructor.__name__,base='LinearRegression',accepted=True,max_error=error))
            try:constructor(KNeighborsRegressor()).fit(x,y,sample_weight=weights)
            except (TypeError,ValueError) as exc:
                capabilities.append(dict(wrapper=constructor.__name__,base='KNeighborsRegressor',accepted=False,error=type(exc).__name__))
            else:raise AssertionError('source KNN regression accepted fit sample_weight')
        assert not hasattr(MultiOutputRegressor(LinearRegression()),'partial_fit')
        result['source_ols_partial_available']=False
        result['source_weight_capabilities']=capabilities
        checks = []
        binary = executable(DRIVERS[5], 'app');before = sha(binary)
        for case, expected in CASES.items():
            if not case.startswith(('mo_', 'rch_', 'cch_')):continue
            run = subprocess.run([str(binary), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output[-2000:])
            checks.append(dict(case=case, expected=expected, passed=True))
        assert len(checks) == sum(case.startswith(('mo_', 'rch_', 'cch_')) for case in CASES) and sha(binary) == before
        result['retained_guards'] = dict(checks=checks, executable_sha256=before);checkpoint()
        for key,script,driver in [('incremental','compare_incremental_multioutput.py',DRIVERS[6]),
                                  ('mlp_meta','compare_mlp_meta.py',DRIVERS[7])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--exe',str(executable(driver,'app')),
                            '--report',str(report)],check=True)
            result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
        for key, script, driver in [('boosting', 'compare_multioutput_boosting.py', DRIVERS[0]),
                                    ('boosting_guards', 'check_multioutput_boosting_invalid_inputs.py', DRIVERS[1])]:
            report = args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable, str(ROOT/'validation'/script), '--executable',
                            str(executable(driver, 'app')), '--profile', args.profile, '--report', str(report)], check=True)
            result['comparisons'][key] = dict(report=str(report), sha256=sha(report));checkpoint()
        for key,script,driver,filename in [
                ('multioutput','compare_multioutput.py',DRIVERS[2],'multioutput.json'),
                ('regressor_chains','compare_chains.py',DRIVERS[3],'chains.json'),
                ('classifier_chains','compare_classifier_chains.py',DRIVERS[4],'classifier_chains.json')]:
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
    print(args.profile, 'incremental multioutput/chain and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
