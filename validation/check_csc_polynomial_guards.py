"""Native index invariants; deliberately avoid unsafe/huge Source transforms."""
from pathlib import Path
import argparse,hashlib,json,subprocess

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True);a=ap.parse_args();out=a.directory.resolve()
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();frozen={str(Path(__file__).resolve()):sha(Path(__file__))};records=[]
 cases=[('raw_index',3,[1,3,3,3],[1,1],[2.,3.],'2 2 0 1 1 0','raw expansion index lies outside native output shape'),
        ('wide_columns',100000,[1]*100000+[2],[1],[1.],'0 2 0 0 1 0','CSC feature count exceeds native index range')]
 for name,p,ptr,idx,data,header,expected in cases:
  matrix=[f'{2 if name=="raw_index" else 1} {p} {len(data)}',' '.join(map(str,ptr)),' '.join(map(str,idx)),' '.join(map(str,data))]
  inp=out/(name+'_guard_input.txt');inp.write_text('1\n'+header+'\n'+'\n'.join(matrix+matrix)+'\n');frozen[str(inp)]=sha(inp)
  for profile in ['checked','optimized']:
   report=json.loads((out/(profile+'.json')).read_text());assert report['status']=='complete'
   binary=report['binaries']['reference_csc_polynomial_driver'];exe=Path(binary['path'])
   p=subprocess.run([str(exe),str(inp),str(out/(name+'_'+profile+'_guard_output.txt'))],stdin=subprocess.DEVNULL,capture_output=True,text=True)
   assert p.returncode and 'fscikit-learn:' in p.stdout and expected in p.stdout and 'SIGFPE' not in p.stderr,(name,profile,p.stdout,p.stderr)
   records.append(dict(case=name,profile=profile,source_invoked=False,executable=str(exe),sha256=sha(exe),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
 assert frozen=={p:sha(p) for p in frozen}
 (out/'native_guards.json').write_text(json.dumps(dict(passed=True,configurations=2,records=records,inputs_sha256=frozen),indent=2)+'\n');print('Native polynomial index guards: both cases pass in both profiles')
if __name__=='__main__':main()
