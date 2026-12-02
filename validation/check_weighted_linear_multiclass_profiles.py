"""Verify weighted direct-linear multiclass dispatch and retained behavior."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES = ['sklearn_multiclass', 'sklearn_matrix_models', 'sklearn_matrix_responses', 'sklearn_matrix_scorers', 'sklearn_metric_scorers', 'sklearn_scorers', 'sklearn_search', 'sklearn_validation', 'sklearn']
PROGRAMS = ['test_weighted_linear_multiclass','test_sparse_multiclass_regressors','test_sparse_multiclass','test_discrete_multiclass','test_pa_multiclass','test_categorical_multiclass','test_multiclass','test_multiclass_boosting','test_sgd_clone']
DRIVERS = ['reference_multiclass_driver','reference_sparse_multiclass_driver','invalid_input_driver']
FACADE = (ROOT/'test/test_weighted_linear_multiclass.f90').read_text().replace(
 'use sklearn_multiclass,only:', 'use sklearn,only:', 1)
assert 'use sklearn,only:' in FACADE


def dependency_scope():
    files = {path.stem: path for path in (ROOT/'src').glob('sklearn*.f90')}
    dependencies = {name: set(re.findall(r'^\s*use\s+(sklearn\w*)', path.read_text(), re.M | re.I)) & files.keys()
        for name, path in files.items()}
    closure = {'sklearn_multiclass'}
    while True:
        expanded = closure | {name for name, deps in dependencies.items() if deps & closure}
        if expanded == closure:
            break
        closure = expanded
    order = []
    while len(order) < len(closure):
        ready = sorted(name for name in closure-set(order) if (dependencies[name] & closure) <= set(order))
        assert ready, 'cyclic integration dependencies'
        order.extend(ready)
    return order


def helper_inputs(paths):
    """Freeze local Python imports used by drivers, suites and the verifier."""
    pending = list(paths)
    seen = set(paths)
    while pending:
        path = pending.pop()
        if not path.endswith('.py'):
            continue
        for node in ast.walk(ast.parse((ROOT/path).read_text())):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) else
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if not module:
                    continue
                local = ROOT/'validation'/(module.split('.')[0]+'.py')
                if local.is_file():
                    name = str(local.relative_to(ROOT))
                    if name not in seen:
                        seen.add(name); pending.append(name)
    return sorted(seen)





def main():
    assert MODULES == dependency_scope(), 'refresh the affected module scope'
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
    paths += ['validation/audit_weighted_linear_multiclass.py','validation/check_weighted_linear_multiclass_profiles.py','validation/compare_weighted_linear_multiclass.py','validation/compare_sparse_multiclass_regressors.py','validation/compare_sparse_multiclass.py','validation/compare_discrete_multiclass.py','validation/compare_svc_sparse.py','validation/compare_kernel_svm_sparse.py','validation/probe_sparse_multiclass_ties.py','validation/compare_categorical_multiclass.py','validation/compare_pa_multiclass.py',
              'validation/compare_multiclass.py','validation/compare_classifier_chains.py',
              'validation/check_invalid_inputs.py','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn_*.f90')]
    inputs = {p:sha(ROOT/p) for p in helper_inputs(paths)}
    digest = sha(args.archive)
    dependency_modules={str(p):sha(p) for p in args.objects.glob('*.mod')}
    import sklearn
    import numpy
    import scipy
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['multiclass.py', 'multioutput.py', 'base.py', 'utils/_response.py','utils/validation.py',
               'model_selection/_validation.py', 'model_selection/_split.py',
               'ensemble/_hist_gradient_boosting/gradient_boosting.py', 'ensemble/_gb.py','naive_bayes.py',
               'preprocessing/_label.py','linear_model/_stochastic_gradient.py','linear_model/_perceptron.py',
               'linear_model/_passive_aggressive.py','neural_network/_multilayer_perceptron.py','linear_model/_base.py','neighbors/_regression.py','svm/_base.py','svm/_classes.py','svm/src/libsvm/svm.cpp']}
    result = dict(verification_complete=False, profile=args.profile, sklearn=sklearn.__version__,
                  numpy=numpy.__version__, scipy=scipy.__version__, archive_sha256=digest,
                  inputs_sha256=inputs, source_sha256=sources, compiler_sha256=sha(args.compiler),
                  shim_sha256=sha(args.shim), optimized_scope=MODULES if args.profile == 'optimized' else [],
                  native=[], comparisons={}, dependency_modules_sha256=dependency_modules, rebuilt_scope=MODULES, facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='weighted-linear-multiclass-', dir=args.report.parent) as folder:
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
            if not case.startswith(('mwr_', 'mwo_', 'mwc_')):continue
            run = subprocess.run([str(binary), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output[-2000:])
            checks.append(dict(case=case, expected=expected, passed=True))
        assert len(checks) == 97 and sha(binary) == before
        result['retained_guards'] = dict(checks=checks, executable_sha256=before);checkpoint()
        guard=executable('test_weighted_linear_multiclass','test')
        guard_digest=sha(guard)
        rejected=subprocess.run([str(guard),'unsupported'],capture_output=True,text=True)
        output=rejected.stdout+rejected.stderr
        assert rejected.returncode!=0 and 'multiclass base has no native weighted fit' in output
        assert 'SIGFPE' not in output and 'Fortran runtime error' not in output
        assert sha(guard)==guard_digest
        result['weighted_descendant_guard']=dict(passed=True,executable_sha256=guard_digest)
        checkpoint()
        for key,script in [('weighted_dense','compare_weighted_linear_multiclass.py'),('weighted_canonical','compare_weighted_linear_multiclass.py'),('weighted_raw','compare_weighted_linear_multiclass.py'),('regressors','compare_sparse_multiclass_regressors.py'),('sparse','compare_sparse_multiclass.py'),('retained','compare_multiclass.py')]:
            legacy=work/key
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',
                            str(executable('reference_sparse_multiclass_driver' if key in ['sparse','regressors','weighted_canonical','weighted_raw'] else 'reference_multiclass_driver','app')),'--profile',args.profile,
                            '--results-dir',str(legacy)]+(['--storage',key.removeprefix('weighted_')] if key.startswith('weighted_') else []),check=True)
            copied=args.report.with_name(args.report.stem+'_'+key+'.json')
            shutil.copyfile(legacy/'multiclass.json',copied)
            result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied));checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(p)==digest for p,digest in dependency_modules.items())
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'weighted linear multiclass and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
