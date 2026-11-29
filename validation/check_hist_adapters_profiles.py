"""Reproducible checked and scoped -O3 histogram adapter audits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','compiler','shim','archive','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--all-native',action='store_true');args=ap.parse_args()
    os.environ['PATH']=str(args.compiler.resolve().parent)+os.pathsep+os.environ.get('PATH','')
    args.report=args.report.resolve()
    archive=args.archive.resolve();digest=sha(archive)
    paths=['src/sklearn_histogram_tree.f90','src/sklearn_hist_gradient_boosting.f90','src/sklearn_ensemble.f90',
           'app/reference_hist_interactions_driver.f90','app/hist_boosting_invalid_driver.f90',
           'test/test_hist_interactions.f90','validation/compare_hist_interactions.py',
           'validation/compare_hist_boosting.py','validation/compare_histogram_tree.py',
           'validation/check_hist_boosting_invalid_inputs.py','validation/check_hist_adapters_profiles.py','src/sklearn_partial_dependence.f90','src/sklearn_inspection.f90',
           'test/test_hist_pdp.f90','test/test_partial_dependence.f90','test/test_inspection.f90',
           'app/reference_hist_pdp_driver.f90','app/hist_pdp_invalid_driver.f90','app/reference_dependence_driver.f90',
           'app/invalid_input_driver.f90','validation/compare_hist_pdp.py','validation/check_hist_pdp_invalid_inputs.py',
           'validation/compare_partial_dependence.py','validation/check_invalid_inputs.py','src/sklearn_resampling.f90',
           'test/test_hist_validation.f90','test/test_hist_boosting.f90','app/reference_hist_boosting_driver.f90','test/test_resampling.f90','test/test_array_resampling.f90','test/test_group_splitters.f90',
           'app/reference_hist_validation_driver.f90','app/reference_hist_validation_split_driver.f90',
           'app/reference_resampling_driver.f90','validation/compare_hist_validation.py',
           'validation/compare_hist_validation_splits.py','validation/compare_resampling.py','src/sklearn_feature_sets.f90',
           'test/test_feature_sets.f90','app/reference_feature_sets_driver.f90','validation/compare_feature_sets.py',
           'LICENSES/cpython-LICENSE.txt','THIRD_PARTY_NOTICES.md',
           'src/sklearn_pcg64_rng.f90','app/reference_hist_features_driver.f90','app/reference_pcg64_driver.f90',
           'test/test_hist_features.f90','test/test_pcg64_rng.f90','validation/compare_hist_features.py',
           'validation/compare_pcg64.py','validation/check_hist_feature_order.py']
    paths+=['test/test_hist_scoring.f90','app/reference_hist_scoring_driver.f90',
            'app/hist_scoring_invalid_driver.f90','validation/compare_hist_scoring.py',
            'validation/check_hist_scoring_invalid_inputs.py']
    paths+=['src/sklearn_histogram_binning.f90','test/test_hist_categorical.f90',
            'app/reference_hist_categorical_driver.f90','app/hist_categorical_invalid_driver.f90',
            'validation/compare_hist_categorical.py','validation/check_hist_categorical_invalid_inputs.py']
    paths+=['src/sklearn_sgd_clone.f90','src/sklearn_base_dispatch.f90','src/sklearn_parameter_space.f90',
            'src/sklearn_search_adapters.f90','src/sklearn_search.f90','src/sklearn_validation.f90',
            'test/test_hist_adapters.f90','test/test_search.f90','app/reference_hist_adapters_driver.f90','app/hist_adapters_invalid_driver.f90',
            'validation/compare_hist_adapters.py','validation/check_hist_adapters_invalid_inputs.py',
            'validation/compare_pipeline.py','validation/compare_search.py','validation/cross_validation_reference.py',
            'validation/compare_cross_validate.py','validation/compare_cross_val_predict.py',
            'validation/curve_reference.py','validation/compare_learning_curve.py','validation/compare_validation_curve.py',
            'validation/compare_permutation_test_score.py','validation/check_search_invalid_inputs.py',
            'validation/check_validation_invalid_inputs.py','validation/check_pipeline_invalid_inputs.py',
            'app/reference_pipeline_driver.f90','app/reference_search_driver.f90','app/reference_validation_driver.f90',
            'app/reference_curve_driver.f90','app/search_invalid_driver.f90','app/validation_invalid_driver.f90',
            'app/pipeline_invalid_driver.f90','app/reference_pipeline_models.f90','app/curve_invalid_driver.f90','validation/check_curve_invalid_inputs.py']
    paths=list(dict.fromkeys(paths))
    inputs={p:sha(ROOT/p) for p in paths}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
                compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
                native=[],comparisons={},optimized_scope=['sklearn_resampling','sklearn_feature_sets','sklearn_pcg64_rng','sklearn_histogram_binning','sklearn_histogram_tree','sklearn_hist_gradient_boosting','sklearn_partial_dependence','sklearn_inspection','sklearn_sgd_clone','sklearn_base_dispatch','sklearn_parameter_space','sklearn_search_adapters','sklearn_search','sklearn_validation'])
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    programs=sorted(p for p in (ROOT/'test').glob('*.f90') if re.search(r'^\s*program\s',p.read_text(),re.I|re.M)) if args.all_native else [ROOT/'test'/p for p in ['test_hist_adapters.f90','test_parameter_space.f90','test_pipeline.f90','test_pipeline_supervised.f90','test_search.f90','test_validation.f90','test_learning_curves.f90','test_sgd_clone.f90','test_cv_clone.f90','test_bagging.f90','test_voting.f90','test_hist_categorical.f90','test_hist_scoring.f90','test_hist_interactions.f90','test_hist_boosting.f90','test_hist_features.f90','test_pcg64_rng.f90','test_feature_sets.f90','test_hist_validation.f90','test_resampling.f90','test_array_resampling.f90','test_group_splitters.f90','test_hist_pdp.f90','test_partial_dependence.f90','test_inspection.f90']]
    drivers=[ROOT/'app'/p for p in ['reference_hist_interactions_driver.f90','reference_hist_boosting_driver.f90',
                                  'reference_histogram_tree_driver.f90','hist_boosting_invalid_driver.f90','reference_hist_features_driver.f90','reference_pcg64_driver.f90','reference_feature_sets_driver.f90','reference_hist_validation_driver.f90','reference_hist_validation_split_driver.f90','reference_resampling_driver.f90','reference_hist_pdp_driver.f90','hist_pdp_invalid_driver.f90','reference_dependence_driver.f90','invalid_input_driver.f90','reference_hist_scoring_driver.f90','hist_scoring_invalid_driver.f90','reference_hist_categorical_driver.f90','hist_categorical_invalid_driver.f90','reference_hist_adapters_driver.f90','hist_adapters_invalid_driver.f90','reference_pipeline_driver.f90','reference_search_driver.f90','reference_validation_driver.f90','reference_curve_driver.f90','search_invalid_driver.f90','validation_invalid_driver.f90','pipeline_invalid_driver.f90','curve_invalid_driver.f90']]
    with tempfile.TemporaryDirectory(prefix='hist-interactions-',dir=args.report.parent) as temporary:
        work=Path(temporary)
        if args.profile=='optimized':
            frozen=work/'checked.a';shutil.copyfile(archive,frozen);assert sha(frozen)==digest==sha(archive)
            flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects.resolve())]
            objects=[]
            for module in ['sklearn_resampling','sklearn_pcg64_rng','sklearn_feature_sets','sklearn_histogram_binning','sklearn_histogram_tree','sklearn_hist_gradient_boosting','sklearn_partial_dependence','sklearn_inspection','sklearn_sgd_clone','sklearn_base_dispatch','sklearn_parameter_space','sklearn_search_adapters','sklearn_search','sklearn_validation']:
                obj=work/(module+'.o');objects.append(obj)
                subprocess.run([str(args.compiler),'-O3','-funroll-loops',*flags,'-c',str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True)
            result['optimized_object_sha256']={p.name:sha(p) for p in objects}
            helper=ROOT/'app/reference_pipeline_models.f90'
            helper_object=work/'reference_pipeline_models.o'
            subprocess.run([str(args.compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',
                            *flags,'-c',str(helper),'-o',str(helper_object)],check=True)
            for p in programs+drivers:
                subprocess.run([str(args.compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',*flags,
                    str(p),*([str(helper_object)] if p.stem=='reference_pipeline_driver' else []),
                    *map(str,reversed(objects)),str(frozen),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale',
                    '-o',str(work/(p.stem+'.exe'))],check=True)
        def executable(p):return work/(p.stem+'.exe') if args.profile=='optimized' else args.binaries/p.relative_to(ROOT).with_suffix('.exe')
        def native(p):
            binary=executable(p);before=sha(binary)
            run=subprocess.run([str(binary)],capture_output=True,text=True)
            assert run.returncode==0 and sha(binary)==before,(p,run.stdout[-1000:],run.stderr[-1500:])
            print(p.stem,'PASS',flush=True)
            return dict(program=p.stem,binary_sha256=before,passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:result['native']=list(pool.map(native,programs))
        checkpoint()
        constrained=args.report.with_name(args.report.stem+'_comparisons.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_hist_interactions.py'),'--executable',str(executable(drivers[0])),
                        '--report',str(constrained)],check=True)
        result['comparisons']['interactions']=dict(report=str(constrained),sha256=sha(constrained));checkpoint()
        for key,script,driver in [('feature_sampling','compare_hist_features.py',drivers[4]),
                                  ('pcg64','compare_pcg64.py',drivers[5]),
                                  ('feature_order','check_hist_feature_order.py',drivers[4]),
                                  ('feature_sets','compare_feature_sets.py',drivers[6]),
                                  ('validation_loss','compare_hist_validation.py',drivers[7]),
                                  ('validation_splits','compare_hist_validation_splits.py',drivers[8]),
                                  ('hist_pdp','compare_hist_pdp.py',drivers[10]),
                                  ('hist_scoring','compare_hist_scoring.py',drivers[14]),
                                  ('hist_categorical','compare_hist_categorical.py',drivers[16]),
                                  ('hist_adapters','compare_hist_adapters.py',drivers[18]),
                                  ('hist_adapters_guards','check_hist_adapters_invalid_inputs.py',drivers[19]),
                                  ('hist_categorical_guards','check_hist_categorical_invalid_inputs.py',drivers[17]),
                                  ('hist_scoring_guards','check_hist_scoring_invalid_inputs.py',drivers[15]),
                                  ('hist_pdp_guards','check_hist_pdp_invalid_inputs.py',drivers[11])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(executable(driver)),
                            '--report',str(report)],check=True)
            evidence=json.loads(report.read_text())
            if key=='feature_order':
                assert evidence['literal_sklearn_parity'] and evidence['reference_adaptation'] is None
                assert evidence['known_literal_sklearn_gaps']==[]
            if key=='feature_sets':
                assert evidence['exact_comparison_groups']==7832 and evidence['exact_integer_values']==6345121
            result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
        dependence_dir=work/'dependence'
        subprocess.run([sys.executable,str(ROOT/'validation/compare_partial_dependence.py'),'--executable',str(executable(drivers[12])),
                        '--results-dir',str(dependence_dir)],check=True)
        copied=args.report.with_name(args.report.stem+'_partial_dependence.json')
        shutil.copyfile(dependence_dir/'partial_dependence.json',copied)
        result['comparisons']['partial_dependence']=dict(report=str(copied),sha256=sha(copied));checkpoint()
        sys.path.insert(0,str(ROOT/'validation'))
        from check_invalid_inputs import CASES
        guards=[];binary=executable(drivers[13]);binary_hash=sha(binary)
        for case,expected in CASES.items():
            if not case.startswith('pd_'):continue
            run=subprocess.run([str(binary),case],capture_output=True,text=True)
            output=run.stdout+run.stderr
            assert run.returncode!=0 and 'fscikit-learn:' in output and expected in output,(case,expected,output[-2000:])
            guards.append(dict(case=case,expected=expected,passed=True))
        assert len(guards)==31 and sha(binary)==binary_hash
        result['legacy_pdp_guards']=dict(checks=guards,binary_sha256=binary_hash);checkpoint()
        resampling_dir=work/'resampling'
        subprocess.run([sys.executable,str(ROOT/'validation/compare_resampling.py'),'--executable',str(executable(drivers[9])),
                        '--results-dir',str(resampling_dir)],check=True)
        copied=args.report.with_name(args.report.stem+'_resampling.json')
        shutil.copyfile(resampling_dir/'resampling.json',copied)
        result['comparisons']['resampling']=dict(report=str(copied),sha256=sha(copied));checkpoint()
        profile='checked' if args.profile=='checked' else 'release'
        for script,driver,report in [('compare_hist_boosting.py',drivers[1],'hist_boosting'),
                                     ('compare_histogram_tree.py',drivers[2],'histogram_tree'),
                                     ('check_hist_boosting_invalid_inputs.py',drivers[3],'hist_boosting_invalid')]:
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(executable(driver)),
                            '--profile',profile],check=True)
            original=ROOT/'validation/results'/f'{report}_{profile}.json'
            copied=args.report.with_name(args.report.stem+'_'+report+'.json');shutil.copyfile(original,copied)
            result['comparisons'][report]=dict(report=str(copied),sha256=sha(copied));checkpoint()
        profile='checked' if args.profile=='checked' else 'release'
        for key,script,driver in [('pipeline','compare_pipeline.py',drivers[20]),
                                  ('search','compare_search.py',drivers[21]),
                                  ('cross_validate','compare_cross_validate.py',drivers[22]),
                                  ('cross_val_predict','compare_cross_val_predict.py',drivers[22]),
                                  ('learning_curve','compare_learning_curve.py',drivers[23]),
                                  ('validation_curve','compare_validation_curve.py',drivers[23]),
                                  ('permutation_test_score','compare_permutation_test_score.py',drivers[23]),
                                  ('search_invalid','check_search_invalid_inputs.py',drivers[24]),
                                  ('validation_invalid','check_validation_invalid_inputs.py',drivers[25]),
                                  ('pipeline_invalid','check_pipeline_invalid_inputs.py',drivers[26]),
                                  ('curve_invalid','check_curve_invalid_inputs.py',drivers[27])]:
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(executable(driver)),
                            '--profile',profile],check=True)
            original=ROOT/'validation/results'/f'{key}_{profile}.json'
            copied=args.report.with_name(args.report.stem+'_'+key+'.json');shutil.copyfile(original,copied)
            result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied));checkpoint()
    assert sha(archive)==digest
    assert all(sha(ROOT/p)==value for p,value in inputs.items())
    result['verification_complete']=True;checkpoint()
    print(args.profile,len(programs),'native programs and histogram adapter audits COMPLETE',flush=True)

if __name__=='__main__':main()
