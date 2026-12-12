"""Build a fresh checked Gaussian-process constructor-default consumer."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, tempfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation/results/gp_defaults'
FC = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
FPM = ROOT/'validation/tools/fpm-0.14.0.exe'
TESTS = ['test_gp_defaults','test_gpc_likelihood','test_gpc_optimizer','test_gpc_ovo','test_gpr_optimizer','test_datasets_gp','test_target_joint','test_gp_pairwise','test_kernel_dispatch','test_kernel_callback','test_public_kernels','test_kernel_real_degree','test_kernel_state','test_dense_kernel_rounding','test_gp_compound','test_gp_kernel_parameters','test_gp_search','test_gp_multioutput','test_parameter_space','test_search','test_matrix_search','test_pca_search','test_decomposition_search','test_kmeans_search','test_mixture_search','test_range_parameters','test_target_parameters','test_target_free_search','test_target_joint_search','test_truncated_search','test_pa_validation_search','test_perceptron_search','test_logistic_control_search','test_parameter_distances','test_gp_composition','test_regressor_chain','test_classifier_chain','test_sparse_multioutput','test_sparse_chains','test_incremental_multioutput','test_multioutput_boosting','test_bagging_multioutput','test_categorical_multioutput','test_gpr_multioutput','test_lda_defaults','test_gp_classification','test_gp_callable','test_gp_kernels','test_gp_kernel_models','test_gp_sampling', 'test_discriminant_composition', 'test_discriminant_svd', 'test_discriminant_priors', 'test_discriminant_eigen', 'test_discriminant_dummy_kernel', 'test_discriminant_auto', 'test_lda', 'test_lda_sparse', 'test_qda_svd', 'test_voting', 'test_bagging', 'test_bagging_responses', 'test_bagging_composition', 'test_stacking', 'test_self_training', 'test_self_training_bases', 'test_multiclass', 'test_multioutput', 'test_multioutput_bases', 'test_pipeline_classification', 'test_pipeline_supervised', 'test_calibration_pipeline', 'test_calibration_plans', 'test_calibrated', 'test_frozen', 'test_model_selection_features', 'test_recursive_selection', 'test_recursive_general', 'test_recursive_parameters', 'test_recursive_log_proba', 'test_recursive_composition', 'test_sequential_general', 'test_sequential_selection', 'test_sequential_weights', 'test_sgd_clone', 'test_matrix_responses']
FLAGS = '-ffree-line-length-none -fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(workspace=None):
    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(workspace).resolve() if workspace else Path(tempfile.mkdtemp(prefix='fsklearn-gp-defaults-')).resolve()
    assert work.parent == Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-gp-defaults-')
    consumer = work/'consumer'; consumer.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=str(FC.parent)+os.pathsep+os.environ['PATH'], OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    inputs = [p for folder in ['src', 'vendor'] for p in (ROOT/folder).rglob('*')
              if p.is_file() and p.suffix.lower() in ['.f90', '.f', '.c', '.h', '.toml']]
    inputs += [ROOT/'fpm.toml', FC, FC.with_name('gcc.exe'), FPM, Path(__file__), ROOT/'validation/windows_locale_copy.c']
    inputs += [ROOT/'test'/(name+'.f90') for name in TESTS]
    report = dict(status='running', workspace=str(work), inputs={str(p):sha(p) for p in inputs}, binaries={}, tests=[], guards=[])
    def save():
        (OUT/'package_report.json').write_text(json.dumps(report, indent=2)+'\n')
    def run(args, label):
        with (OUT/(label+'.log')).open('w') as log:
            process = subprocess.run(list(map(str, args)), cwd=consumer, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            report.update(status='failed', failure_log=str(OUT/(label+'.log'))); save()
            raise RuntimeError(label+': '+(OUT/(label+'.log')).read_text(errors='replace')[-3500:])
    save()
    shim = work/'windows_locale_copy.o'
    run([FC.with_name('gcc.exe'), '-std=c99', '-Wall', '-Wextra', '-Werror', '-c', ROOT/'validation/windows_locale_copy.c', '-o', shim], 'locale_shim')
    manifest = 'name="gp-defaults-consumer"\nversion="0.1.0"\n[build]\nauto-executables=false\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n'
    for name in TESTS:
        folder = consumer/name; folder.mkdir(exist_ok=True)
        (folder/'main.f90').write_bytes((ROOT/'test'/(name+'.f90')).read_bytes())
        manifest += '\n[[executable]]\nname="'+name+'"\nsource-dir="'+name+'"\nmain="main.f90"\n'
    (consumer/'fpm.toml').write_text(manifest)
    print('Building fresh checked gp-defaults fpm consumer', flush=True)
    run([FPM, 'build', '--compiler', 'gfortran.exe', '--c-compiler', 'gcc.exe', '--c-flag', '-std=c99 -Wall -Wextra -Werror',
         '--flag', FLAGS, '--link-flag', '-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug', '--jobs', '4'], 'package')
    for name in TESTS:
        paths = list((consumer/'build').rglob(name+'.exe')); assert len(paths) == 1, (name, paths)
        exe = paths[0]; report['binaries'][str(exe)] = dict(sha256=sha(exe), bytes=exe.stat().st_size)
        run([exe], name); report['tests'].append(name); save()
    guards = dict(reg_optimizer='GP unsupported optimizer',clf_optimizer='GPC unsupported optimizer',reg_restart='GP optimizer restart count',clf_restart='GPC optimizer restart count')
    exe=next(p for p in map(Path,report['binaries']) if p.stem=='test_gp_defaults')
    for case,message in guards.items():
        process=subprocess.run([str(exe),case],env=env,capture_output=True,text=True)
        text=process.stdout+process.stderr;(OUT/(case+'.log')).write_text(text)
        assert process.returncode and 'fscikit-learn:' in text and message in text and 'Fortran runtime error' not in text and 'SIGFPE' not in text,(case,text)
        report['guards'].append(case);save()
    assert all(sha(p) == h for p, h in report['inputs'].items())
    report.update(status='passed', locale_shim_sha256=sha(shim)); save()
    print(f'Checked public consumer: {len(TESTS)} suites and {len(guards)} guards PASS', flush=True)
    return report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path)
    build(parser.parse_args().workspace)
