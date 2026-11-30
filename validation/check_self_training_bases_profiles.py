"""Reproduce self-training classifier and retained checked/scoped optimized audits."""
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
MODULES = ['sklearn_self_training','sklearn_semi_supervised','sklearn']
PROGRAMS = ['test_self_training_bases','test_self_training','test_mlp_warm','test_sgd_clone',
 'test_hist_boosting','test_gradient_boosting_warm_start','test_adaboost']
DRIVERS = ['reference_self_training_bases_driver','reference_self_training_driver','invalid_input_driver']
FACADE = (ROOT/'test/test_self_training_bases.f90').read_text().replace(
 'use sklearn_self_training,only:', 'use sklearn,only:',1)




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
    paths += ['validation/compare_self_training_bases.py','validation/compare_self_training.py',
              'validation/check_invalid_inputs.py','validation/check_self_training_bases_profiles.py',
              'THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn_*.f90')]
    inputs = {p:sha(ROOT/p) for p in paths}
    digest = sha(args.archive)
    import sklearn
    source = Path(sklearn.__file__).parent
    sources = {p:sha(source/p) for p in ['semi_supervised/_self_training.py','base.py','utils/validation.py',
     'utils/_response.py','naive_bayes.py','preprocessing/_label.py','neural_network/_multilayer_perceptron.py',
     'neural_network/_stochastic_optimizers.py','linear_model/_stochastic_gradient.py','linear_model/_perceptron.py',
     'linear_model/_passive_aggressive.py','linear_model/_ridge.py','linear_model/_logistic.py','linear_model/_base.py',
     'ensemble/_hist_gradient_boosting/gradient_boosting.py','ensemble/_gb.py','ensemble/_weight_boosting.py',
     'tree/_classes.py','dummy.py','neighbors/_classification.py','svm/_classes.py','svm/_base.py']}
    result = dict(verification_complete=False, profile=args.profile, sklearn=sklearn.__version__, archive_sha256=digest,
                  inputs_sha256=inputs, source_sha256=sources, compiler_sha256=sha(args.compiler),
                  shim_sha256=sha(args.shim), optimized_scope=MODULES if args.profile == 'optimized' else [],
                  native=[], comparisons={}, rebuilt_scope=MODULES, facade_probe_sha256=hashlib.sha256(FACADE.encode()).hexdigest())
    def checkpoint():args.report.write_text(json.dumps(result, indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='self-training-bases-', dir=args.report.parent) as folder:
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
        checks=[];binary=executable(DRIVERS[2],'app');before=sha(binary)
        for case,expected in CASES.items():
            if not case.startswith('st_'):continue
            run=subprocess.run([str(binary),case],capture_output=True,text=True,timeout=120)
            output=run.stdout+run.stderr
            assert run.returncode!=0 and 'fscikit-learn:' in output and expected in output,(case,output[-2000:])
            assert 'SIGFPE' not in output and 'Fortran runtime error' not in output,(case,output[-2000:])
            checks.append(dict(case=case,expected=expected,passed=True))
        assert len(checks)==19 and sha(binary)==before
        result['retained_guards']=dict(checks=checks,executable_sha256=before);checkpoint()
        import numpy as np
        from sklearn.semi_supervised import SelfTrainingClassifier
        from sklearn.naive_bayes import GaussianNB
        from sklearn.linear_model import Perceptron
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            labels=np.array([0,1,-1,-1]);quiet=SelfTrainingClassifier(GaussianNB()).fit(np.zeros((4,1)),labels)
            assert np.isnan(quiet.predict_proba(np.zeros((2,1)))).all()
            assert np.array_equal(quiet.transduction_,labels) and quiet.termination_condition_=='no_change'
            no_probability=[]
            for cap,full in [(0,False),(3,True)]:
                y=np.array([0,1,0,1]) if full else labels
                model=SelfTrainingClassifier(Perceptron(max_iter=3,tol=None,shuffle=False),max_iter=cap).fit(np.arange(4).reshape(-1,1),y)
                assert model.n_iter_==0 and not hasattr(model,'predict_proba')
                no_probability.append(dict(max_iter=cap,fully_labeled=full,iterations=0,accepted=True))
        result['source_acceptances']=dict(undefined_probabilities=True,no_probability=no_probability);checkpoint()
        child=args.report.with_name(args.report.stem+'_bases.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_self_training_bases.py'),'--exe',
                        str(executable(DRIVERS[0],'app')),'--report',str(child)],check=True)
        result['comparisons']['bases']=dict(report=str(child),sha256=sha(child));checkpoint()
        legacy=work/'legacy'
        subprocess.run([sys.executable,str(ROOT/'validation/compare_self_training.py'),'--executable',
                        str(executable(DRIVERS[1],'app')),'--results-dir',str(legacy)],check=True)
        child=args.report.with_name(args.report.stem+'_legacy.json');shutil.copyfile(legacy/'self_training.json',child)
        result['comparisons']['legacy']=dict(report=str(child),sha256=sha(child));checkpoint()
    assert sha(args.archive) == digest
    assert all(sha(ROOT/p) == value for p, value in inputs.items())
    assert all(sha(source/p) == value for p, value in sources.items())
    result['verification_complete'] = True;checkpoint()
    print(args.profile, 'self-training classifier and retained audits COMPLETE', flush=True)


if __name__ == '__main__':main()
