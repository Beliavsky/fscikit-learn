"""Frozen checked/scoped O3 scorer integration and reference comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
MODULES = ['sklearn_ranking', 'sklearn_metrics', 'sklearn_naive_bayes', 'sklearn_named_metrics', 'sklearn_neural_network', 'sklearn_ridge_classification', 'sklearn_sgd', 'sklearn_mlp_adapters', 'sklearn_perceptron', 'sklearn_linear_model', 'sklearn_dictionary', 'sklearn_iterative_impute', 'sklearn_self_training', 'sklearn_sgd_clone', 'sklearn_weighted_linear', 'sklearn_decomposition', 'sklearn_model_selection', 'sklearn_multiclass', 'sklearn_preprocessing', 'sklearn_semi_supervised', 'sklearn_base_dispatch', 'sklearn_multioutput', 'sklearn_recursive_selection', 'sklearn_sequential_selection', 'sklearn_tree_embedding', 'sklearn_bagging', 'sklearn_response_storage', 'sklearn_threshold', 'sklearn_voting', 'sklearn_stacking', 'sklearn_ensemble', 'sklearn_matrix_classification', 'sklearn_matrix_regression', 'sklearn_model_selection_features', 'sklearn_feature_selection', 'sklearn_feature_composition', 'sklearn_compose', 'sklearn_frozen', 'sklearn_calibrated_classifier', 'sklearn_pipeline', 'sklearn_calibration', 'sklearn_search_adapters', 'sklearn_matrix_models', 'sklearn_matrix_responses', 'sklearn_matrix_scorers', 'sklearn_metric_scorers', 'sklearn_scorers', 'sklearn_search', 'sklearn_validation', 'sklearn']
TESTS = ['test_incremental_selector', 'test_nb_label_encoding', 'test_nb_sparse', 'test_nb_signed', 'test_nb_smoothing', 'test_nb_weighted_scores', 'test_perceptron_controls', 'test_pa_warm_clone', 'test_pa_warm', 'test_pa_validation', 'test_pa_seeded', 'test_pa_partial', 'test_pa_csr', 'test_passive_aggressive', 'test_sgd_classifier', 'test_sgd_weights', 'test_sgd_validation', 'test_sgd_clone', 'test_sgd_csr', 'test_mlp_selector', 'test_mlp_single_class', 'test_mlp_partial', 'test_mlp_lbfgs', 'test_mlp_early', 'test_mlp_warm', 'test_neural_network', 'test_mlp_targets', 'test_mlp_stochastic', 'test_mlp_sparse', 'test_voting', 'test_multioutput', 'test_multioutput_boosting', 'test_regressor_chain', 'test_classifier_chain', 'test_transformed_target', 'test_threshold', 'test_threshold_boosting', 'test_model_selection_features', 'test_calibrated', 'test_calibrated_boosting', 'test_mlp_meta', 'test_mlp_vector_selection', 'test_pipeline_classification', 'test_ridge_classification', 'test_ridge_matrix_classification', 'test_bagging', 'test_stacking', 'test_frozen', 'test_make_scorer', 'test_pipeline_selection', 'test_pipeline_matrix', 'test_pipeline', 'test_pipeline_supervised', 'test_mlp_matrix', 'test_neighbor_dummy_matrix', 'test_matrix_permutation', 'test_matrix_search', 'test_matrix_curves', 'test_matrix_validation', 'test_matrix_responses', 'test_multilabel_scoring', 'test_multiclass_auc', 'test_score_ranking', 'test_scorers', 'test_search', 'test_validation', 'test_error_metrics',
         'test_classification_metrics', 'test_probability_metrics', 'test_ranking',
         'test_likelihood_ratios', 'test_pa_validation_search', 'test_perceptron_search']


def main():
    ap = argparse.ArgumentParser()
    for name in ['objects', 'archive', 'compiler', 'shim', 'report']:
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    a = ap.parse_args()
    for name in ['objects', 'archive', 'compiler', 'shim', 'report']:
        setattr(a, name, getattr(a, name).resolve())
    os.environ['PATH'] = str(a.compiler.parent)+os.pathsep+os.environ.get('PATH', '')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    import sklearn
    import numpy
    import scipy
    src = Path(sklearn.__file__).parent
    paths = [ROOT/'src'/f'{n}.f90' for n in MODULES]
    paths += [ROOT/'test'/f'{n}.f90' for n in TESTS]
    paths += [ROOT/'app/reference_scorers_driver.f90', ROOT/'app/reference_multiclass_auc_driver.f90',
        ROOT/'validation/compare_multiclass_auc.py', ROOT/'app/reference_multilabel_scoring_driver.f90',
        ROOT/'validation/compare_multilabel_scoring.py', ROOT/'example/scorers_example.f90',
        ROOT/'example/multilabel_scoring_example.f90', ROOT/'app/reference_matrix_responses_driver.f90',
        ROOT/'validation/compare_matrix_responses.py',ROOT/'validation/compare_ranking_widths.py',
        ROOT/'app/reference_matrix_validation_driver.f90', ROOT/'validation/compare_matrix_validation.py',
        ROOT/'validation/compare_matrix_curves.py',
        ROOT/'app/reference_matrix_search_driver.f90', ROOT/'validation/compare_matrix_search.py',
        ROOT/'validation/compare_matrix_permutation.py', ROOT/'app/reference_curve_driver.f90',
        ROOT/'validation/compare_permutation_test_score.py', ROOT/'validation/curve_reference.py',
        ROOT/'validation/compare_function_transformer.py',
        ROOT/'app/reference_incremental_selector_driver.f90',ROOT/'validation/compare_incremental_selector.py',
        ROOT/'app/reference_nb_sparse_driver.f90',ROOT/'validation/compare_nb_sparse.py',ROOT/'validation/compare_gp_kernels.py',
        ROOT/'app/reference_mlp_selector_driver.f90',ROOT/'validation/compare_mlp_selector.py',
        ROOT/'app/model_selector_invalid_driver.f90',ROOT/'validation/check_model_selector_invalid_inputs.py',
        ROOT/'app/reference_model_selector_driver.f90',ROOT/'validation/compare_model_selector.py',
        ROOT/'validation/model_selector_tree_certificate.py',
        ROOT/'app/reference_mlp_meta_driver.f90', ROOT/'validation/compare_mlp_meta.py',
        ROOT/'app/reference_mlp_vector_driver.f90', ROOT/'validation/compare_mlp_vector_selection.py',
        ROOT/'app/reference_make_scorer_driver.f90', ROOT/'validation/compare_make_scorer.py',
        ROOT/'validation/compare_pipeline_classification.py',ROOT/'validation/compare_ridge_matrix_classification.py',
        ROOT/'app/reference_ridge_matrix_classification_driver.f90',ROOT/'app/reference_ridge_classification_driver.f90',
        ROOT/'validation/compare_ridge_classification.py',ROOT/'app/reference_pipeline_models.f90',
        ROOT/'app/reference_pipeline_driver.f90',ROOT/'app/pipeline_invalid_driver.f90',
        ROOT/'validation/compare_pipeline.py',ROOT/'validation/pipeline_knn_certificate.py',
        ROOT/'validation/check_pipeline_invalid_inputs.py',
        ROOT/'validation/compare_neighbor_dummy_matrix.py', ROOT/'validation/compare_mlp_matrix.py', ROOT/'validation/compare_pipeline_selection.py',
        Path(__file__), ROOT/'validation/compare_scorers.py', ROOT/'LICENSE',
        ROOT/'LICENSES/scikit-learn-COPYING', ROOT/'LICENSES/numpy-COPYING', ROOT/'THIRD_PARTY_NOTICES.md']
    # Freeze every native dependency too: scorer semantics delegate to metrics
    # and estimator responses throughout this package.
    paths += list((ROOT/'src').glob('sklearn_*.f90'))
    paths += [src/p for p in ['metrics/_scorer.py', 'utils/_response.py',
        'metrics/_classification.py', 'metrics/_regression.py', 'metrics/_ranking.py',
        'metrics/cluster/_supervised.py', 'metrics/_base.py', 'base.py',
        'utils/validation.py','utils/multiclass.py','utils/_encode.py','preprocessing/_label.py',
        'ensemble/_voting.py','ensemble/_bagging.py','ensemble/_stacking.py','ensemble/_base.py',
        'utils/metaestimators.py','utils/random.py','compose/_target.py','feature_selection/_from_model.py',
        'feature_selection/_base.py','model_selection/_classification_threshold.py',
        'multioutput.py','multiclass.py','model_selection/_validation.py','model_selection/_split.py',
        'tree/_classes.py','ensemble/_forest.py','linear_model/_base.py','linear_model/_ridge.py',
        'linear_model/_coordinate_descent.py','kernel_ridge.py','gaussian_process/_gpr.py',
        'gaussian_process/kernels.py','naive_bayes.py','linear_model/_stochastic_gradient.py','linear_model/_perceptron.py','linear_model/_passive_aggressive.py',
        'utils/_metadata_requests.py','model_selection/_search.py','pipeline.py','preprocessing/_data.py',
        'neighbors/_base.py','neighbors/_regression.py','neighbors/_classification.py',
        'preprocessing/_target_encoder.py','feature_selection/_univariate_selection.py',
        'linear_model/_logistic.py','linear_model/_linear_loss.py','_loss/loss.py','dummy.py','neural_network/_multilayer_perceptron.py',
        'neural_network/_stochastic_optimizers.py','neural_network/_base.py']]
    paths += list((src/'utils').glob('_random*.pyd'))
    paths += list((src/'tree').glob('*.pyd')) + list((src/'linear_model').glob('_cd_fast*.pyd'))
    paths += list((src/'linear_model').glob('_sgd_fast*.pyd'))
    paths += list((src/'neighbors').glob('*.pyd')) + list((src/'_loss').glob('*.pyd'))
    paths += list((src/'metrics/_pairwise_distances_reduction').glob('*.pyd'))
    paths += [Path(numpy.__file__).parent/p for p in ['_core/_methods.py','_core/fromnumeric.py',
        'lib/_function_base_impl.py']]
    import numpy._core._multiarray_umath
    import numpy.random._generator
    import numpy.random._pcg64
    import numpy.random.mtrand
    import numpy.random._mt19937
    import scipy.special._ufuncs
    import scipy.optimize._lbfgsb
    paths += [Path(scipy.__file__).parent/'optimize'/name for name in
        ['_lbfgsb_py.py','_minimize.py','_optimize.py','_differentiable_functions.py','_numdiff.py']]
    paths += [Path(scipy.optimize._lbfgsb.__file__)]
    from threadpoolctl import threadpool_info
    paths += [Path(numpy._core._multiarray_umath.__file__),
              Path(numpy.random._generator.__file__),Path(numpy.random._pcg64.__file__),
              Path(numpy.random.mtrand.__file__),Path(numpy.random._mt19937.__file__),
              Path(scipy.special._ufuncs.__file__), Path(sys.base_prefix)/'python313.dll']
    paths += [Path(pool['filepath']) for pool in threadpool_info()]
    paths += [a.compiler, a.shim, a.archive, Path(sys.executable)]
    inputs = {str(p.resolve()): sha(p) for p in paths}
    result = dict(verification_complete=False, profile=a.profile, inputs_sha256=inputs,
        sklearn=sklearn.__version__, numpy=numpy.__version__, scipy=scipy.__version__,
        optimized_scope=MODULES if a.profile=='optimized' else [], native=[])
    def save():
        a.report.write_text(json.dumps(result, indent=2)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='scorer-audit-', dir=a.report.parent) as d:
        work = Path(d)
        archive = work/'checked.a'
        shutil.copyfile(a.archive, archive)
        assert sha(archive) == inputs[str(a.archive)]
        flags = ['-J'+str(work), '-I'+str(work), '-I'+str(a.objects)]
        mode = ['-O3', '-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all',
            '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
        objects = []
        # Always rebuild changed modules into an isolated directory. This also
        # permits preflight against the last completed dependency archive.
        for n in MODULES:
            obj = work/f'{n}.o'
            subprocess.run([str(a.compiler), *mode, *flags, '-c',
                str(ROOT/'src'/f'{n}.f90'), '-o', str(obj)], check=True)
            objects.append(obj)
        result['objects_sha256'] = {p.name:sha(p) for p in objects}
        def link(source, out, extra=()):
            subprocess.run([str(a.compiler), '-fcheck=all', '-fbacktrace',
                '-ffpe-trap=invalid,zero,overflow', *flags, str(source),
                *map(str,extra), *map(str, reversed(objects)), str(archive), '-static-libgfortran',
                str(a.shim), '-Wl,--wrap=setlocale', '-o', str(out)], check=True)
        for n in TESTS:
            exe = work/f'{n}.exe'
            link(ROOT/'test'/f'{n}.f90', exe)
            digest = sha(exe)
            p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
            assert p.returncode==0, (n, p.stdout, p.stderr)
            assert sha(exe)==digest
            result['native'].append(dict(name=n, executable_sha256=digest,
                stdout=p.stdout, stderr=p.stderr, returncode=p.returncode))
            save()
        example = work/'example.exe'
        link(ROOT/'example/scorers_example.f90', example)
        p = subprocess.run([str(example)], capture_output=True, text=True, check=True)
        result['facade_example'] = dict(executable_sha256=sha(example), stdout=p.stdout)
        example = work/'multilabel_example.exe'
        link(ROOT/'example/multilabel_scoring_example.f90', example)
        p = subprocess.run([str(example)], capture_output=True, text=True, check=True)
        result['multilabel_example'] = dict(executable_sha256=sha(example), stdout=p.stdout)
        facade_source = work/'facade_auc.f90'
        text = (ROOT/'test/test_multiclass_auc.f90').read_text()
        marker = 'use sklearn_metrics,only:roc_auc_score,roc_auc_score_raw'
        assert marker in text
        facade_source.write_text(text.replace(marker, 'use sklearn,only:roc_auc_score,roc_auc_score_raw'))
        facade_exe = work/'facade_auc.exe'
        link(facade_source, facade_exe)
        p = subprocess.run([str(facade_exe)], capture_output=True, text=True, check=True)
        result['facade_auc'] = dict(executable_sha256=sha(facade_exe), stdout=p.stdout)
        facade_source = work/'facade_multilabel.f90'
        text = (ROOT/'test/test_multilabel_scoring.f90').read_text()
        assert 'use sklearn_metrics,only:' in text and 'use sklearn_scorers,only:' in text
        text = text.replace('use sklearn_metrics,only:', 'use sklearn,only:')
        text = text.replace('use sklearn_scorers,only:', 'use sklearn,only:')
        facade_source.write_text(text)
        facade_exe = work/'facade_multilabel.exe'
        link(facade_source, facade_exe)
        p = subprocess.run([str(facade_exe)], capture_output=True, text=True, check=True)
        result['facade_multilabel'] = dict(executable_sha256=sha(facade_exe), stdout=p.stdout)
        facade_source = work/'facade_matrix_responses.f90'
        text = (ROOT/'test/test_matrix_responses.f90').read_text()
        assert 'use sklearn_metrics,only:' in text and 'use sklearn_scorers,only:' in text
        text = text.replace('use sklearn_metrics,only:', 'use sklearn,only:')
        text = text.replace('use sklearn_scorers,only:', 'use sklearn,only:')
        facade_source.write_text(text)
        facade_exe = work/'facade_matrix_responses.exe'
        link(facade_source, facade_exe)
        p = subprocess.run([str(facade_exe)], capture_output=True, text=True, check=True)
        result['facade_matrix_responses'] = dict(executable_sha256=sha(facade_exe), stdout=p.stdout)
        suites = [('incremental_selector_comparison','reference_incremental_selector_driver','compare_incremental_selector'),('mlp_selector_comparison','reference_mlp_selector_driver','compare_mlp_selector'),('mlp_meta_comparison','reference_mlp_meta_driver','compare_mlp_meta'),('mlp_vector_comparison','reference_mlp_vector_driver','compare_mlp_vector_selection'),('comparison','reference_scorers_driver','compare_scorers'),
            ('multiclass_comparison','reference_multiclass_auc_driver','compare_multiclass_auc'),
            ('multilabel_comparison','reference_multilabel_scoring_driver','compare_multilabel_scoring'),
            ('matrix_responses_comparison','reference_matrix_responses_driver','compare_matrix_responses'),
            ('matrix_validation_comparison','reference_matrix_validation_driver','compare_matrix_validation'),
            ('matrix_curves_comparison','reference_matrix_validation_driver','compare_matrix_curves'),
            ('matrix_search_comparison','reference_matrix_search_driver','compare_matrix_search'),
            ('matrix_permutation_comparison','reference_matrix_validation_driver','compare_matrix_permutation'),
            ('legacy_permutation_comparison','reference_curve_driver','compare_permutation_test_score'),
            ('neighbor_dummy_comparison','reference_matrix_validation_driver','compare_neighbor_dummy_matrix'),
            ('mlp_matrix_comparison','reference_matrix_validation_driver','compare_mlp_matrix'),
            ('pipeline_selection_comparison','reference_matrix_validation_driver','compare_pipeline_selection'),
            ('make_scorer_comparison','reference_make_scorer_driver','compare_make_scorer'),
            ('pipeline_classification_comparison','reference_matrix_validation_driver','compare_pipeline_classification'),
            ('ridge_matrix_classification_comparison','reference_ridge_matrix_classification_driver','compare_ridge_matrix_classification'),
            ('widths_comparison','reference_multilabel_scoring_driver','compare_ranking_widths')]
        for driver in dict.fromkeys(driver for key,driver,script in suites):
            link(ROOT/'app'/(driver+'.f90'),work/(driver+'.exe'))
        def compare(suite):
            key,driver,script=suite
            child=a.report.with_name(a.report.stem+'_'+key+'.json')
            extra=['--profile','release' if a.profile=='optimized' else 'checked'] if script=='compare_permutation_test_score' else []
            if script in ['compare_neighbor_dummy_matrix','compare_mlp_matrix','compare_pipeline_selection','compare_pipeline_classification']:extra=['--search-exe',str(work/'reference_matrix_search_driver.exe')]
            subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),
                '--exe',str(work/(driver+'.exe')),'--report',str(child),*extra],check=True)
            return key,dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for key,child in pool.map(compare,suites):
                result[key]=child
        # Retain the complete pre-existing vector Pipeline and Ridge contracts.
        helper=work/'reference_pipeline_models.o'
        subprocess.run([str(a.compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',
            *flags,'-c',str(ROOT/'app/reference_pipeline_models.f90'),'-o',str(helper)],check=True)
        executable=work/'reference_pipeline_driver.exe'
        link(ROOT/'app/reference_pipeline_driver.f90',executable,[helper])
        child=a.report.with_name(a.report.stem+'_legacy_pipeline.json')
        profile='release' if a.profile=='optimized' else 'checked'
        subprocess.run([sys.executable,str(ROOT/'validation/compare_pipeline.py'),'--executable',str(executable),
            '--profile',profile,'--report',str(child)],check=True)
        result['legacy_pipeline']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        executable=work/'reference_ridge_classification_driver.exe'
        link(ROOT/'app/reference_ridge_classification_driver.f90',executable)
        child=a.report.with_name(a.report.stem+'_legacy_ridge.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_ridge_classification.py'),'--exe',str(executable),
            '--report',str(child)],check=True)
        result['legacy_ridge']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        executable=work/'pipeline_invalid_driver.exe'
        link(ROOT/'app/pipeline_invalid_driver.f90',executable)
        child=a.report.with_name(a.report.stem+'_pipeline_guards.json')
        subprocess.run([sys.executable,str(ROOT/'validation/check_pipeline_invalid_inputs.py'),'--executable',str(executable),
            '--profile',profile,'--report',str(child)],check=True)
        result['pipeline_guards']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        executable=work/'reference_model_selector_driver.exe'
        link(ROOT/'app/reference_model_selector_driver.f90',executable)
        child=a.report.with_name(a.report.stem+'_legacy_selector.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_model_selector.py'),'--executable',str(executable),
            '--profile',profile,'--report',str(child)],check=True)
        result['legacy_selector']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        executable=work/'model_selector_invalid_driver.exe'
        link(ROOT/'app/model_selector_invalid_driver.f90',executable)
        child=a.report.with_name(a.report.stem+'_selector_guards.json')
        subprocess.run([sys.executable,str(ROOT/'validation/check_model_selector_invalid_inputs.py'),'--executable',str(executable),
            '--profile',profile,'--report',str(child)],check=True)
        result['selector_guards']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        executable=work/'reference_nb_sparse_driver.exe'
        link(ROOT/'app/reference_nb_sparse_driver.f90',executable)
        child=a.report.with_name(a.report.stem+'_nb_sparse.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_nb_sparse.py'),'--executable',str(executable),
            '--profile',profile,'--report',str(child)],check=True)
        result['nb_sparse']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
        child=child.with_name(child.stem+'_invalid.json')
        result['nb_sparse_guards']=dict(report=str(child),sha256=sha(child),result=json.loads(child.read_text()))
    assert all(sha(p)==digest for p,digest in inputs.items())
    result['verification_complete'] = True
    save()
    print(json.dumps(dict(profile=a.profile, native_tests=len(TESTS),
        verification_complete=True, comparison=result['comparison']['result']['cases'])))


if __name__=='__main__':
    main()
