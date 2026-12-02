"""Verify CSR chains, signed NB responses and retained multioutput behavior."""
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
MODULES = ['sklearn_naive_bayes', 'sklearn_multioutput', 'sklearn_response_storage', 'sklearn_matrix_classification', 'sklearn_pipeline', 'sklearn_search_adapters', 'sklearn_matrix_models', 'sklearn_matrix_responses', 'sklearn_matrix_scorers', 'sklearn_metric_scorers', 'sklearn_scorers', 'sklearn_search', 'sklearn_validation', 'sklearn']
PROGRAMS = ['test_sparse_chains','test_nb_signed_queries','test_sparse_multioutput','test_multioutput','test_classifier_chain','test_regressor_chain',
            'test_incremental_multioutput','test_categorical_multioutput','test_multioutput_boosting',
            'test_mlp_meta','test_pipeline_matrix','test_matrix_responses','test_matrix_search','test_matrix_validation']
DRIVERS = ['reference_sparse_chain_driver','reference_sparse_multioutput_driver','reference_multioutput_driver','reference_classifier_chain_driver',
           'reference_incremental_multioutput_driver','reference_categorical_multioutput_driver','invalid_input_driver']
FACADE = (ROOT/'test/test_sparse_chains.f90').read_text().replace(
 'use sklearn_multioutput,only:', 'use sklearn,only:', 1)
assert 'use sklearn,only:' in FACADE
GUARDS = {'unsupported_reg':'multioutput base has no native sparse fit',
          'unsupported_clf':'multioutput base has no native sparse fit',
          'weighted_pa':'passive aggressive fit has no sample_weight',
          'weighted_mlp':'MLP fit has no sample_weight in sklearn 1.6.1',
          'target_length':'X and y sample counts differ',
          'features':'multioutput feature count mismatch',
          'add_targets':'multioutput partial_fit cannot add targets'}
CHAIN_GUARDS = {'unfitted':'regression chain is not fitted', 'nan':'X contains NaN or infinity',
                'targets':'X and y sample counts differ', 'features':'regression chain feature count mismatch',
                'order':'regression chain order must be a permutation',
                'cv':'regression chain cv must be zero or at least two',
                'response':'classification chain base lacks requested response method',
                'unsupported':'multioutput base has no native sparse fit'}
NB_GUARDS = {name: ('sparse discrete NB requires nonnegative data' if 'sparse' in name
                    else 'discrete NB requires nonnegative data') for name in
             ['train_dense_mn','train_sparse_mn','train_dense_cn','train_sparse_cn']}




def dependency_scope():
    files = {path.stem: path for path in (ROOT/'src').glob('sklearn*.f90')}
    dependencies = {name: set(re.findall(r'^\s*use\s+(sklearn\w*)', path.read_text(), re.M | re.I)) & files.keys()
        for name, path in files.items()}
    closure = {'sklearn_multioutput'}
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
    assert MODULES == ['sklearn_naive_bayes']+dependency_scope(), 'refresh the affected module scope'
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
    paths += ['validation/audit_sparse_chains.py','validation/check_sparse_chains_profiles.py','validation/compare_sparse_chains.py','validation/probe_sparse_chain_storage.py',
              'validation/compare_sparse_multioutput.py','validation/compare_multioutput.py',
              'validation/compare_classifier_chains.py','validation/compare_incremental_multioutput.py',
              'validation/compare_categorical_multioutput.py','validation/check_invalid_inputs.py',
              'THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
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
    with tempfile.TemporaryDirectory(prefix='sparse-chains-', dir=args.report.parent) as folder:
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
        assert sha(work/'sklearn_naive_bayes.mod')==sha(args.objects/'sklearn_naive_bayes.mod'), 'NB interface changed; rebuild its full consumer closure'
        result['nb_interface_unchanged']=True
        result['nb_interface_sha256']=sha(work/'sklearn_naive_bayes.mod')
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
            if not case.startswith(('mo_', 'cch_', 'rch_')):continue
            run = subprocess.run([str(binary), case], text=True, capture_output=True)
            output = run.stdout+run.stderr
            assert run.returncode != 0 and 'fscikit-learn:' in output and expected in output, (case, output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output[-2000:])
            checks.append(dict(case=case, expected=expected, passed=True))
        assert len(checks) == sum(case.startswith(('mo_', 'rch_', 'cch_')) for case in CASES) and sha(binary) == before
        result['retained_guards'] = dict(checks=checks, executable_sha256=before);checkpoint()
        guard=executable('test_sparse_multioutput','test');guard_digest=sha(guard)
        result['sparse_guards']=[]
        for case,expected in GUARDS.items():
            rejected=subprocess.run([str(guard),case],capture_output=True,text=True)
            output=rejected.stdout+rejected.stderr
            assert rejected.returncode!=0 and expected in output, (case,output)
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output
            assert sha(guard)==guard_digest
            result['sparse_guards'].append(dict(case=case,expected=expected,passed=True))
        checkpoint()
        result['chain_and_nb_guards']=[]
        for program,cases in [('test_sparse_chains',CHAIN_GUARDS),('test_nb_signed_queries',NB_GUARDS)]:
            binary=work/(program+'.exe');before=sha(binary)
            for case,expected in cases.items():
                rejected=subprocess.run([str(binary),case],text=True,capture_output=True)
                output=rejected.stdout+rejected.stderr
                assert rejected.returncode and expected in output,(program,case,output)
                assert 'SIGFPE' not in output and 'Fortran runtime error' not in output
                result['chain_and_nb_guards'].append(dict(program=program,case=case,expected=expected,passed=True))
            assert sha(binary)==before
        checkpoint()
        for key,script,driver,filename in [
            ('csr_chains','compare_sparse_chains.py','reference_sparse_chain_driver','sparse_chains.json'),
            ('sparse','compare_sparse_multioutput.py','reference_sparse_multioutput_driver','multioutput.json'),
            ('dense','compare_multioutput.py','reference_multioutput_driver','multioutput.json'),
            ('chains','compare_classifier_chains.py','reference_classifier_chain_driver','classifier_chains.json'),
            ('incremental','compare_incremental_multioutput.py','reference_incremental_multioutput_driver',None),
            ('categorical','compare_categorical_multioutput.py','reference_categorical_multioutput_driver',None)]:
            copied=args.report.with_name(args.report.stem+'_'+key+'.json')
            if filename:
                location=work/key
                options=['--executable',str(work/(driver+'.exe')),'--results-dir',str(location)]
            else:
                options=['--exe',str(work/(driver+'.exe')),'--report',str(copied)]
            subprocess.run([sys.executable,str(ROOT/'validation'/script),*options],check=True)
            if filename:shutil.copyfile(location/filename,copied)
            result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied));checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(p)==digest for p,digest in dependency_modules.items())
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'sparse chains, signed NB and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
