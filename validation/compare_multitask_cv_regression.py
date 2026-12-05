from pathlib import Path
import argparse,hashlib,json,sys
import compare_multitask_cv as legacy

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(p).resolve()):sha(p) for p in [__file__,legacy.__file__,a.executable]}
 legacy.RESULTS=a.report.parent/(a.report.stem+'_inputs');legacy.RESULTS.mkdir(exist_ok=True)
 checks=[];equivalences=[];legacy.cv_cases(a.executable.resolve(),checks,equivalences);legacy.base_cases(a.executable.resolve(),checks,equivalences)
 assert frozen=={p:sha(p) for p in frozen}
 a.report.write_text(json.dumps(dict(sklearn=legacy.sklearn.__version__,checks=checks,zero_alpha_equivalences=equivalences,inputs_sha256=frozen),indent=2)+'\n')
 print('Multi-task prior regression:',len(checks),'groups;',len(equivalences),'zero-alpha ratio equivalences',flush=True)
if __name__=='__main__':main()
