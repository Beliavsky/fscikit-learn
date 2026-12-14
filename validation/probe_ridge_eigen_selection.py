"""Retain the four covariance alpha-selection reprobes before workspace cleanup.

Run after build_ridge_cv_eigen_products.py and before its checker. --verify-only
checks the retained oracle, request and binary metadata after cleanup instead.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
import compare_ridge_cv_evr as oracle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ridge_cv_eigen_products'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--verify-only',action='store_true');args=ap.parse_args()
 package=json.loads((OUT/'package_report.json').read_text());assert package['status']=='passed'
 current={Path(k).stem:(Path(k),v) for k,v in package['binaries'].items()}
 baseline={Path(k).stem:(Path(k),v) for k,v in package['baseline']['binaries'].items()}
 exe={label:values['reference_ridge_cv_evr'] for label,values in [('current',current),('baseline',baseline)]}
 root=Path(oracle.sklearn.__file__).parent
 paths=[Path(oracle.__file__),root/'linear_model/_ridge.py',root/'linear_model/_base.py',root/'utils/validation.py',Path(oracle.np._core._multiarray_umath.__file__),Path(oracle.scipy.linalg._flapack.__file__),Path(oracle.sp._sparsetools.__file__),Path(oracle.sklearn.utils.sparsefuncs_fast.__file__),root/'utils/sparsefuncs.py']
 frozen={str(p):sha(p) for p in paths};binaries={label:record['sha256'] for label,(_,record) in exe.items()}
 target=OUT/'introduced_scores.json';saved=json.loads(target.read_text()) if args.verify_only else None
 if saved is not None:assert saved['source_inputs']==frozen and saved['binaries']==binaries
 env=dict(os.environ,PATH='C:/Programs/Octave-11.1.0/mingw64/bin'+os.pathsep+os.environ['PATH'])
 records=[]
 for index,case in enumerate(oracle.fixtures()):
  if index not in [1238,1240,1322,1324]:continue
  data=oracle.matrices(case);wire=oracle.request(case,data);want=oracle.source(case,data)
  record=dict(index=index,case=case,input_sha256=hashlib.sha256(wire.encode()).hexdigest(),outputs={})
  scores=want['scores'].ravel();record['outputs']['source']=dict(alpha=float(want['alpha'][0,0]),scores=scores.tolist(),score_spread=float(oracle.np.ptp(scores)))
  if saved is not None:
   previous=next(v for v in saved['cases'] if v['index']==index)
   assert all(previous[k]==record[k] for k in ['index','case','input_sha256']) and previous['outputs']['source']==record['outputs']['source']
   record['outputs'].update({k:v for k,v in previous['outputs'].items() if k!='source'})
  else:
   for label,(path,_) in exe.items():
    out=oracle.parse(subprocess.run([str(path)],input=wire,text=True,capture_output=True,check=True,env=env).stdout)
    scores=out['scores'].ravel();record['outputs'][label]=dict(alpha=float(out['alpha'][0,0]),scores=scores.tolist(),score_spread=float(oracle.np.ptp(scores)))
  records.append(record)
 assert all(sha(p)==h for p,h in frozen.items())
 if not args.verify_only:
  assert all(sha(path)==record['sha256'] for path,record in exe.values())
  result=dict(procedure='Independent reprobe using unchanged compare_ridge_cv_evr fixtures, matrices, request, source and parse functions; actual pre-change/current executables',source_inputs=frozen,binaries=binaries,cases=records)
  target.write_text(json.dumps(result,indent=2)+'\n')
 print('Ridge eigen selection reprobes verified:',len(records),'cases; oracle spread',max(v['outputs']['source']['score_spread'] for v in records))

if __name__=='__main__':main()
