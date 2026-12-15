"""Compare all candidate/fold results, ordering, refits and typed parameters."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings,importlib
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1',GFORTRAN_ERROR_BACKTRACE='0')
import numpy as np,sklearn
import radius_search_reference as ref
ROOT=ref.ROOT;sha=ref.parameters.sha


def inputs():
 paths=[Path(__file__),Path(ref.__file__),Path(ref.parameters.__file__),ROOT/'app/reference_radius_search.f90']
 paths += [ROOT/'src'/(name+'.f90') for name in ['sklearn_parameter_space','sklearn_knn_search','sklearn_radius_search','sklearn_neighbors','sklearn_neighbor_query','sklearn_feature_composition','sklearn_imputer_estimators','sklearn_matrix_models','sklearn_pairwise_protocol',
  'sklearn_search_adapters','sklearn_search','sklearn_neighbor_graph','sklearn_neighbor_metric_params']]
 paths += [ROOT/'validation/neighbor_graph_search_reference.py']
 paths+=ref.parameters.reference_inputs()
 for name in ['sklearn.neighbors._graph','sklearn.pipeline','sklearn.compose._column_transformer','sklearn.base',
  'sklearn.model_selection._search','sklearn.model_selection._validation','sklearn.model_selection._split',
  'sklearn.utils._random','sklearn.utils.random','numpy.random.mtrand','numpy.random._mt19937']:
  paths.append(Path(importlib.import_module(name).__file__))
 return {str(p.resolve()):sha(p) for p in paths}


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);args=ap.parse_args()
 assert sklearn.__version__=='1.6.1'
 frozen=inputs();binary=sha(args.executable);raw=hashlib.sha256();reference=hashlib.sha256();native=hashlib.sha256()
 cases=[];failures=[];accepted=[];rejected=[];groups=0;candidate_fits=0
 args.report.write_text(json.dumps(dict(status='running',inputs=frozen,executable_sha256=binary),indent=2)+'\n')
 for index,c in enumerate(ref.fixtures()):
  values=ref.data(c);wire=ref.request(c,*values);raw.update(wire.encode());error=None;want=None
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   try:want=ref.source(c,*values)
   except (ValueError,TypeError,IndexError,NotImplementedError,np.linalg.LinAlgError) as e:error=ref.parameters.error_text(e)
  run=subprocess.run([str(args.executable)],input=wire,capture_output=True,text=True)
  entry=dict(index=index,case=c,source_error=error,native_returncode=run.returncode)
  if error is not None:
   text=run.stdout+run.stderr
   if run.returncode and 'fscikit-learn:' in text and not any(t in text for t in ['SIGFPE','SIGSEGV','Fortran runtime error']):rejected.append(index)
   else:failures.append(dict(index=index,case=c,field='rejection',output=text[-2000:]))
  else:
   accepted.append(index);candidate_fits+=int(want[0][0])*3
   for value in want:reference.update(np.asarray(value,dtype=np.float64).tobytes())
   lines=run.stdout.splitlines()
   if run.returncode or len(lines)!=len(want):failures.append(dict(index=index,case=c,field='execution/framing',stdout=run.stdout[-2000:],stderr=run.stderr[-1500:]))
   else:
    for field,expected in enumerate(want):
     actual=np.array([float(t) for t in lines[field].split()]);groups+=1;native.update(actual.tobytes())
     same=actual.shape==expected.shape and (np.array_equal(actual,expected) if (field in [0,4,11] or field==10 and c['task']==0) else np.allclose(actual,expected,rtol=3e-10,atol=3e-10,equal_nan=True))
     if not same:failures.append(dict(index=index,case=c,field=field,actual=actual.tolist(),expected=expected.tolist()))
  cases.append(entry)
  if (index+1)%8==0:print('Search configurations:',index+1,'failures:',len(failures),flush=True)
 assert all(sha(p)==value for p,value in frozen.items()) and sha(args.executable)==binary
 result=dict(status='passed' if not failures else 'failed',configurations=len(cases),accepted=len(accepted),
  matching_rejections=len(rejected),candidate_fold_fits=candidate_fits,groups=groups,cases=cases,accepted_indices=accepted,
  rejected_indices=rejected,failures=failures,inputs=frozen,executable_sha256=binary,input_sha256=raw.hexdigest(),
  reference_output_sha256=reference.hexdigest(),native_output_sha256=native.hexdigest(),no_reference_substitutions=True,
  scope='dense radius GridSearchCV/RandomizedSearchCV, direct and nested; fitted backend and typed controls; serial n_jobs')
 args.report.write_text(json.dumps(result,indent=2)+'\n')
 print({k:v for k,v in result.items() if k not in ['cases','accepted_indices','rejected_indices','failures','inputs']})
 if failures:raise SystemExit(1)


if __name__=='__main__':main()
