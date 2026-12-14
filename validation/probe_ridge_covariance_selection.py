"""Automatically retain any newly differing alpha choices before cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
import compare_ridge_cv_evr as oracle
import compare_ridge_cv_preprocess as larger
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True);ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--fixtures',choices=['original','larger'],required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
 package=json.loads(args.package.read_text());raw=json.loads(args.raw.read_text());assert package['status']=='passed'
 inputs=dict(raw['inputs']);inputs[str(Path(__file__).resolve())]=sha(__file__)
 bins={label:{Path(path).stem:Path(path) for path in data} for label,data in [('current',package['binaries']),('baseline',package['baseline']['binaries'])]}
 executables={label:data['reference_ridge_cv_evr'] for label,data in bins.items()}
 assert all(sha(path)==raw['binaries'][label] for label,path in executables.items())
 indices={i for i,field in raw['changes']['introduced'] if field=='alpha'}
 env=dict(os.environ,PATH='C:/Programs/Octave-11.1.0/mingw64/bin'+os.pathsep+os.environ['PATH'])
 records=[];fixtures=oracle.fixtures() if args.fixtures=='original' else larger.fixtures()
 for index,case in enumerate(fixtures):
  if index not in indices:continue
  data=oracle.matrices(case);wire=oracle.request(case,data);reference=oracle.source(case,data)
  record=dict(index=index,case=case,input_sha256=hashlib.sha256(wire.encode()).hexdigest(),outputs={})
  actual={label:oracle.parse(subprocess.run([str(path)],input=wire,text=True,capture_output=True,check=True,env=env).stdout) for label,path in executables.items()}
  for label,out in dict(source=reference,**actual).items():
   scores=out['scores'].ravel();finite=bool(oracle.np.isfinite(scores).all())
   record['outputs'][label]=dict(alpha=float(out['alpha'][0,0]),scores=scores.tolist(),score_spread=float(oracle.np.ptp(scores)) if finite else None)
  records.append(record)
 assert {v['index'] for v in records}==indices and all(sha(path)==h for path,h in inputs.items()) and all(sha(path)==raw['binaries'][label] for label,path in executables.items())
 result=dict(fixtures=args.fixtures,source_inputs=inputs,binaries=raw['binaries'],cases=records)
 args.report.write_text(json.dumps(result,indent=2)+'\n');print(args.fixtures,'new alpha reprobes:',len(records))

if __name__=='__main__':main()
