"""Audit TheilSen RNG-only arithmetic change, compare Source, clean artifacts."""
from pathlib import Path
import hashlib,json,os,stat,subprocess,sys
import build_theil_stream as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit():
 old=subprocess.check_output(['git','show','96efd878:src/sklearn_linear_model.f90'],cwd=ROOT,text=True)
 a=old.index('  type, extends(linear_regression) :: theil_sen_regressor');b=old.index('  type, extends(linear_regression) :: tweedie_regressor',a)
 part=old[a:b].replace('    procedure :: fit_dense=>theil_sen_fit','    procedure :: fit_dense=>theil_sen_fit\n    procedure :: predict_dense=>theil_sen_predict\n    procedure :: fit_stream=>theil_sen_fit_stream\n    generic :: fit=>fit_stream');expected=old[:a]+part+old[b:]
 expected=expected.replace('module sklearn_linear_model\n','module sklearn_linear_model\n  use sklearn_theil_spatial_median,only:theil_spatial_median\n  use sklearn_theil_least_squares,only:theil_lstsq\n  use sklearn_numpy_matvec,only:numpy_matvec\n',1)
 a=expected.index('  subroutine theil_sen_fit(self,x,y)');b=expected.index('  ! sklearn 1.6.1 _huber.py',a)
 part=expected[a:b].replace('    real(dp), allocatable :: design',"""    type(legacy_random_state)::rng
    call rng%seed(self%random_state)
    call theil_sen_fit_core(self,x,y,rng)
  end subroutine

  subroutine theil_sen_fit_stream(self,x,y,random_state)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(legacy_random_state),intent(inout)::random_state
    call theil_sen_fit_core(self,x,y,random_state)
  end subroutine

  subroutine theil_sen_fit_core(self,x,y,rng)
    class(theil_sen_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(legacy_random_state),intent(inout)::rng
    real(dp), allocatable :: design""",1)
 part=part.replace('combinations,coin,cutoff','combinations,cutoff').replace('    self%n_subsamples_=m','    self%n_features_in_=p;self%n_targets_=1\n    self%n_subsamples_=m',1)
 part=part.replace('      call seed_rng(self%random_state)\n','').replace("""        do j=1,m
          call random_number(coin); pick=min(n,j+int(coin*(n-j+1)))""","""        ! RandomState.choice(replace=False) shuffles the complete population.
        ! Retain draws for the discarded tail to match subsequent subsets/state.
        do j=n,2,-1
          pick=rng%integer_index(j)""",1)
 part=part.replace('real(dp), allocatable :: design(:,:),weights(:,:),s(:),u(:,:),v(:,:),center(:)','real(dp), allocatable :: weights(:,:),center(:)').replace('real(dp) :: combinations,cutoff','real(dp) :: combinations').replace('n,p,q,m,k,i,j,h,pick,tmp,first','n,p,q,m,i,j,h,pick,tmp,first')
 start=part.index('    allocate(design(');finish=part.index('    call theil_spatial_median',start)
 part=part[:start]+"    call theil_lstsq(x,y,self%subsets_,self%fit_intercept,weights)\n    allocate(center(q));first=merge(2,1,self%fit_intercept)\n"+part[finish:]
 expected=expected[:a]+part+expected[b:]
 position=expected.index('  ! sklearn 1.6.1 _huber.py')
 expected=expected[:position]+"""  function theil_sen_predict(self,x)result(y)
    class(theil_sen_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::y(size(x,1))
    call check_positive_regression(self)
    call require(.not.self%matrix_target_,'matrix-target TheilSen prediction is unavailable')
    call require(allocated(self%coef_),'TheilSen estimator is not fitted')
    call check_xy(transpose(x),size(self%coef_))
    y=numpy_matvec(x,self%coef_,c_order=.true.)+self%intercept_
  end function

"""+expected[position:]
 begin=expected.index('  subroutine theil_spatial_median(');finish=expected.index('  subroutine theil_sen_fit(',begin)
 expected=expected[:begin]+expected[finish:]
 assert (ROOT/'src/sklearn_linear_model.f90').read_text()==expected
 changed=set(subprocess.check_output(['git','diff','--name-only','96efd878','--','src'],cwd=ROOT,text=True).splitlines());assert changed in [{'src/sklearn_linear_model.f90'},{'src/sklearn_linear_model.f90','src/sklearn_theil_least_squares.f90','src/sklearn_theil_spatial_median.f90'}],changed
 return dict(baseline='96efd878',changes_only_stream_dispatch_sampling_gelss_theil_prediction_and_feature_metadata=True,modified_weiszfeld_formula_retained_numpy_scipy_reductions_used=True,exhaustive_enumeration_unchanged=True)

def main():
 reviewed=audit();provenance=json.loads((ROOT/'vendor/lapack-svd/GELSS-PROVENANCE.json').read_bytes())
 assert provenance['root']=='DGELSS' and provenance['upstream']['version']=='3.12.0'
 imported={'vendor/lapack-svd/src/fsk_svd_dgelss.f90','vendor/lapack-svd/src/fsk_svd_drscl.f90'}|{'vendor/lapack-svd/src/fsk_svd_theil_'+name+'.f90' for name in ['dgeqrf','dgeqr2','dgelqf','dgelq2','dgebrd','dgebd2','dlabrd','dlarfg']}
 assert set(v['local'] for v in provenance['files'])==imported
 for item in provenance['files']:
  assert hashlib.sha256((ROOT/item['local']).read_text().encode()).hexdigest()==item['adapted_sha256_normalized_lf']
 assert sha(ROOT/'vendor/lapack-svd/LICENSE')==provenance['license_sha256']
 vendor_changes=set(subprocess.check_output(['git','diff','--name-only','96efd878','--','vendor/lapack-svd/src'],cwd=ROOT,text=True).splitlines())
 norm=json.loads((ROOT/'vendor/lapack-svd/NRM2-PROVENANCE.json').read_bytes())
 assert hashlib.sha256((ROOT/norm['local']).read_text().encode()).hexdigest()==norm['adapted_sha256_normalized_lf']
 assert sha(ROOT/'vendor/lapack-svd'/norm['license'])==norm['license_sha256']
 assert vendor_changes in [set(),imported|{norm['local']}],vendor_changes
 package=json.loads((OUT/'package_report.json').read_bytes());assert package['status']=='passed' and package['tests']==cfg.TESTS
 frozen=dict(package['inputs'])
 for name in ['check_theil_stream','compare_theil_stream','compare_theil_sen','probe_theil_gelss','import_gelss_lapack','import_svd_lapack']:
  p=ROOT/'validation'/(name+'.py');frozen[str(p)]=sha(p)
 for name in ['LICENSE','GELSS-PROVENANCE.json','NRM2-PROVENANCE.json','OPENBLAS-NRM2-LICENSE']:
  p=ROOT/'vendor/lapack-svd'/name;frozen[str(p)]=sha(p)
 if not (OUT/'gelss_probe/report.json').exists():
  subprocess.run([sys.executable,str(ROOT/'validation/probe_theil_gelss.py')],cwd=ROOT,check=True)
 probe=json.loads((OUT/'gelss_probe/report.json').read_bytes());assert probe['status']=='passed' and probe['cleanup']['removed'] and not Path(probe['workspace']).exists()
 assert all(sha(p)==h for p,h in probe['inputs'].items())
 assert all(sha(p)==h for p,h in frozen.items())
 bins={Path(p).stem:Path(p) for p in package['binaries']}
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');results={}
 for label,script,exe in [('streams','compare_theil_stream','reference_theil_stream'),('retained','compare_theil_sen','reference_theil_sen_driver')]:
  with (OUT/(label+'.log')).open('w') as log:
   run=subprocess.run([sys.executable,str(ROOT/'validation'/(script+'.py')),'--executable',str(bins[exe]),'--report',str(OUT/(label+'.json'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert run.returncode==0,(label,(OUT/(label+'.log')).read_text(errors='replace')[-6000:])
  r=json.loads((OUT/(label+'.json')).read_bytes())
  if label=='retained':assert all(v['passed'] for v in r['checks'])
  else:assert r['status']=='passed'
  results[label]=r;print(label,'PASS',flush=True)
 # Negative scalar seeds are rejected even when a fit would otherwise be valid.
 from sklearn.linear_model import TheilSenRegressor
 import numpy as np
 rejected=False
 try:TheilSenRegressor(random_state=-1).fit(np.arange(6.).reshape(-1,1),np.arange(6.))
 except ValueError:rejected=True
 assert rejected
 run=subprocess.run([str(bins['test_theil_sen']),'negative_seed'],cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 assert run.returncode!=0 and 'legacy RNG seed must be nonnegative' in run.stdout and 'ERROR STOP' in run.stdout and 'SIGFPE' not in run.stdout,run.stdout
 (OUT/'negative_seed.log').write_text(run.stdout)
 assert all(sha(p)==h for p,h in frozen.items())
 count=total=loose=0
 for name,meta in package['binaries'].items():
  p=Path(name);assert p.resolve().parent==OUT.resolve()/'checked_binaries' and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT and sha(p)==meta['sha256']
  count+=1;total+=p.stat().st_size;p.unlink()
 (OUT/'checked_binaries').rmdir()
 for name in ['streams.in','streams.out']+[f'retained_theil_{seed}.{suffix}' for seed in [7,42,2026] for suffix in ['in','out']]:
  p=OUT/name;assert p.is_file() and p.resolve().parent==OUT.resolve() and not p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
  loose+=p.stat().st_size;p.unlink()
 assert package['workspace_cleanup']['removed'] and not Path(package['workspace']).exists()
 prior={'gelss_probe':probe['cleanup']};prior_bytes=probe['cleanup']['logical_bytes']
 for label,cleanup_name in [('jacobi_failure','jacobi_build_cleanup.json'),('gelss_capped_failure','gelss_capped_build_cleanup.json'),('gelss_layout_failure','gelss_layout_build_cleanup.json'),('extended_sample_failure','extended_sample_build_cleanup.json'),('wide_prediction_failure','wide_prediction_build_cleanup.json')]:
  previous_path=OUT/(label+'_package_report.json')
  if not previous_path.exists():continue
  previous=json.loads(previous_path.read_bytes());old_cleanup=json.loads((OUT/cleanup_name).read_bytes())
  assert previous['workspace_cleanup']['removed'] and not Path(previous['workspace']).exists()
  assert old_cleanup['files']==len(previous['binaries']) and old_cleanup['logical_bytes']==sum(m['bytes'] for m in previous['binaries'].values())
  prior[label]=dict(workspace=previous['workspace_cleanup'],executables=old_cleanup)
  prior_bytes+=previous['workspace_cleanup']['logical_bytes']+old_cleanup['logical_bytes']
 initial_probe=OUT/'gelss_probe/initial_report.json'
 if initial_probe.exists():
  initial=json.loads(initial_probe.read_bytes());assert initial['cleanup']['removed'] and not Path(initial['workspace']).exists()
  prior['initial_probe']=initial['cleanup'];prior_bytes+=initial['cleanup']['logical_bytes']
 extended_probe=OUT/'gelss_probe/extended_report.json'
 if extended_probe.exists():
  extended=json.loads(extended_probe.read_bytes());assert extended['cleanup']['removed'] and not Path(extended['workspace']).exists()
  prior['extended_probe']=extended['cleanup'];prior_bytes+=extended['cleanup']['logical_bytes']
 precision_probe=OUT/'gelss_probe/precision53_report.json'
 if precision_probe.exists():
  precision=json.loads(precision_probe.read_bytes());assert precision['cleanup']['removed'] and not Path(precision['workspace']).exists()
  prior['precision_probe']=precision['cleanup'];prior_bytes+=precision['cleanup']['logical_bytes']
 reduction_cleanup=OUT/'gelss_probe/failed_reduction_cleanup.json'
 if reduction_cleanup.exists():
  removed=json.loads(reduction_cleanup.read_bytes());prior['failed_reduction']=removed;prior_bytes+=sum(v['logical_bytes'] for v in removed)
 failed_extended=OUT/'gelss_probe/failed_extended_cleanup.json'
 if failed_extended.exists():
  removed=json.loads(failed_extended.read_bytes());prior['failed_extended']=removed;prior_bytes+=sum(v['logical_bytes'] for v in removed)
 failed_path=OUT/'gelss_probe/failed_manifest_cleanup.json'
 if failed_path.exists():
  failed_probe=json.loads(failed_path.read_bytes());prior['failed_probe']=failed_probe;prior_bytes+=sum(m['logical_bytes'] for m in failed_probe)
 cleanup=dict(prior_builds=prior,workspace=package['workspace_cleanup'],executables=dict(files=count,logical_bytes=total),loose_bytes=loose,total_logical_bytes=package['workspace_cleanup']['logical_bytes']+total+loose+prior_bytes)
 report=dict(status='passed',audit=reviewed,native_suites=cfg.TESTS,inputs=frozen,negative_scalar_seed_rejection=True,results={k:{a:b for a,b in v.items() if a not in ['records','checks','expected_rejections']} for k,v in results.items()},expected_source_rejections=len(results['streams']['expected_rejections']),retained_groups=len(results['retained']['checks']),cleanup=cleanup,evidence={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='report.json'})
 (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n');print('TheilSen sampling validated; checked artifacts removed',flush=True)
if __name__=='__main__':main()
