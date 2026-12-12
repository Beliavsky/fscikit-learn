"""Check retained inverse outputs after undoing component scales, without rebuilding."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results-dir',type=Path,default=Path(__file__).resolve().parent/'results/projection_pinv');args=ap.parse_args();out=args.results_dir
 report=dict(status='running',validator_sha256=sha(__file__),profiles={},failures=[],evidence={})
 for profile in ['checked','optimized']:
  directory=out/(profile+'_reference');path=directory/'report.json';reference=json.loads(path.read_text());assert reference['status']=='passed'
  report['evidence'][str(path.resolve())]=sha(path);checks=[]
  for case in reference['cases']:
   label=f"case_{case['case']:05}"
   actual_path=directory/(label+'_actual.txt');source_path=directory/(label+'_source.txt')
   actual=np.fromstring(actual_path.read_text(),sep=' ');expected=np.loadtxt(source_path,ndmin=1)
   report['evidence'][str(actual_path.resolve())]=sha(actual_path);report['evidence'][str(source_path.resolve())]=sha(source_path)
   assert actual.shape==expected.shape
   topology=all(np.array_equal(f(actual),f(expected)) for f in [np.isnan,np.isposinf,np.isneginf])
   finite=np.isfinite(expected)&np.isfinite(actual);a=actual[finite]*case['scale'];e=expected[finite]*case['scale']
   difference=float(np.max(abs(a-e)/np.maximum(1,abs(e)),initial=0))
   ok=topology and np.allclose(a,e,rtol=2e-10,atol=2e-11)
   checks.append(dict(case=case['case'],scale=case['scale'],max_normalized_difference=difference,passed=bool(ok)))
   if not ok:report['failures'].append(dict(profile=profile,case=case['case'],difference=difference,topology=topology))
  report['profiles'][profile]=checks
 report['status']='failed' if report['failures'] else 'passed'
 (out/'scale_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(report['status'],{p:len(c) for p,c in report['profiles'].items()},'failures',report['failures'][:5])
 if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
