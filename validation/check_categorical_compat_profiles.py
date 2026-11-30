"""Reproduce categorical classifier compatibility and checked/scoped optimized audits."""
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
MODULES = ['sklearn_categorical_nb', 'sklearn_naive_bayes', 'sklearn_base_dispatch', 'sklearn_multiclass', 'sklearn_multioutput', 'sklearn_bagging', 'sklearn_response_storage', 'sklearn_self_training', 'sklearn_threshold', 'sklearn_voting', 'sklearn_semi_supervised', 'sklearn_stacking', 'sklearn_ensemble', 'sklearn_matrix_classification', 'sklearn_matrix_regression', 'sklearn_model_selection_features', 'sklearn_feature_selection', 'sklearn_feature_composition', 'sklearn_compose', 'sklearn_frozen', 'sklearn_calibrated_classifier', 'sklearn_pipeline', 'sklearn_calibration', 'sklearn_search_adapters', 'sklearn_matrix_models', 'sklearn_matrix_responses', 'sklearn_matrix_scorers', 'sklearn_metric_scorers', 'sklearn_scorers', 'sklearn_search', 'sklearn_validation', 'sklearn']
PROGRAMS = ['test_categorical_compat','test_categorical_nb','test_categorical_signed',
 'test_voting','test_bagging','test_stacking','test_threshold','test_self_training_bases',
 'test_self_training','test_model_selection_features','test_incremental_selector','test_mlp_selector']
DRIVERS = ['reference_categorical_compat_driver','reference_categorical_signed_driver',
 'reference_categorical_nb_driver','reference_categorical_smoothing_driver','reference_nb_weighted_scores_driver',
 'invalid_input_driver','reference_threshold_driver']
FACADE = (ROOT/'test/test_categorical_compat.f90').read_text().replace(
 'use sklearn_naive_bayes,only:', 'use sklearn,only:',1)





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
    paths += ['validation/compare_categorical_compat.py','validation/compare_self_training_bases.py',
              'validation/compare_categorical_signed.py','validation/compare_categorical_nb.py',
              'validation/compare_categorical_smoothing.py','validation/compare_nb_weighted_scores.py',
              'validation/check_categorical_signed.py','validation/check_invalid_inputs.py','validation/compare_threshold.py',
              'validation/check_categorical_compat_profiles.py',
              'THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn_*.f90')]
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    import sklearn
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['naive_bayes.py','base.py','utils/validation.py',
     'utils/_response.py','preprocessing/_label.py','ensemble/_voting.py','ensemble/_bagging.py',
     'ensemble/_stacking.py','model_selection/_classification_threshold.py',
     'semi_supervised/_self_training.py','feature_selection/_from_model.py','feature_selection/_base.py']}
    result = dict(verification_complete=False, profile=args.profile, sklearn=sklearn.__version__, archive_sha256=digest,
                  inputs_sha256=inputs, source_sha256=sources, compiler_sha256=sha(args.compiler),
                  shim_sha256=sha(args.shim), optimized_scope=MODULES if args.profile == 'optimized' else [],
                  native=[], comparisons={}, rebuilt_scope=MODULES, facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='categorical-compat-', dir=args.report.parent) as folder:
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
        sys.path.insert(0,str(ROOT/'validation'))
        from check_invalid_inputs import CASES
        checks=[];binary=executable('invalid_input_driver','app');before=sha(binary)
        for case,expected in CASES.items():
            if not case.startswith('cat_'):continue
            run=subprocess.run([str(binary),case],capture_output=True,text=True,timeout=120)
            output=run.stdout+run.stderr
            assert run.returncode!=0 and 'fscikit-learn:' in output and expected in output,(case,output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(case,output[-2000:])
            checks.append(dict(case=case,expected=expected,passed=True))
        assert checks and sha(binary)==before
        result['retained_guards']=dict(checks=checks,executable_sha256=before);checkpoint()
        suites = [
         ('compatibility','compare_categorical_compat.py','--exe','reference_categorical_compat_driver'),
         ('signed','compare_categorical_signed.py','--executable','reference_categorical_signed_driver'),
         ('original','compare_categorical_nb.py','--executable','reference_categorical_nb_driver'),
         ('smoothing','compare_categorical_smoothing.py','--executable','reference_categorical_smoothing_driver'),
         ('weighted_scores','compare_nb_weighted_scores.py','--executable','reference_nb_weighted_scores_driver'),
         ('signed_guards','check_categorical_signed.py','--executable','test_categorical_signed')]
        # Original categorical tests use shared scratch filenames, so profiles run sequentially.
        for name,script,option,driver in suites:
            child=args.report.with_name(args.report.stem+'_'+name+'.json')
            command=[sys.executable,str(ROOT/'validation'/script),option,str(work/(driver+'.exe')),'--report',str(child)]
            if name in ['original','smoothing']:
                command+=['--profile','release' if args.profile=='optimized' else 'checked']
            subprocess.run(command,check=True)
            result['comparisons'][name]=dict(report=str(child),sha256=sha(child));checkpoint()
        legacy=work/'threshold_legacy';legacy_profile='release' if args.profile=='optimized' else 'checked'
        subprocess.run([sys.executable,str(ROOT/'validation/compare_threshold.py'),'--executable',
                        str(work/'reference_threshold_driver.exe'),'--results-dir',str(legacy),'--seeds','42','--profile',legacy_profile],check=True)
        child=args.report.with_name(args.report.stem+'_threshold_legacy.json')
        shutil.copyfile(legacy/('threshold_'+legacy_profile+'.json'),child)
        result['comparisons']['threshold_legacy']=dict(report=str(child),sha256=sha(child));checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'categorical classifier and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
