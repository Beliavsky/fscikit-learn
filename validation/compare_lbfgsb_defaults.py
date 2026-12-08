"""Require unchanged legacy optimizer trajectories with the new flag disabled."""
from pathlib import Path
import argparse,hashlib,json,subprocess
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();hashes={str(p):sha(p) for p in [args.executable,args.baseline,Path(__file__)]};records=[]
 for mode in ['default','false']:
  a=subprocess.run([str(args.baseline),mode],capture_output=True,text=True);b=subprocess.run([str(args.executable),mode],capture_output=True,text=True)
  assert a.returncode==b.returncode==0,(a.stderr,b.stderr)
  assert a.stdout==b.stdout,'Default L-BFGS-B trajectory changed'
  ends=[s for s in b.stdout.splitlines() if s.startswith('END ')];fg=[s for s in b.stdout.splitlines() if s.startswith('FG ')];assert len(ends)==12 and len(fg)>12
  records.append(dict(mode=mode,passed=True,configurations=len(ends),evaluations=len(fg),trajectory_sha256=hashlib.sha256(b.stdout.encode()).hexdigest()))
 assert hashes=={p:sha(p) for p in hashes}
 args.report.write_text(json.dumps(dict(passed=True,records=records,hashes=hashes),indent=2)+'\n');print('Default optimizer preserved',[(r['mode'],r['evaluations'])for r in records])
if __name__=='__main__':main()
