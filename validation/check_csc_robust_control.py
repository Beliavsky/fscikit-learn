"""Prove CSC fitted quantiles/normal adjustments match unchanged CSR bodies."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
import compare_csc_robust as shared

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True);a=ap.parse_args()
 root=Path(__file__).resolve().parents[1];out=a.directory.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');os.environ['PATH']=str(fc.parent)+os.pathsep+os.environ['PATH']
 driver=root/'app/reference_csc_robust_control_driver.f90';deps=out/'deps_fresh'
 frozen={str(p):sha(p) for p in [Path(__file__).resolve(),Path(shared.__file__).resolve(),driver,fc]}
 reference=json.loads((out/'checked_reference.json').read_text());rows=[];cases=[]
 for number,c in enumerate(shared.fixtures()):
  arrays=shared.inputs(c)
  if reference['records'][number]['source_error'] is not None:continue
  x=arrays[0];cases.append(number)
  rows += [' '.join(map(str,[c['scaling'],c['unit'],c['low'],c['high']])),f'{x.shape[0]} {x.shape[1]} {len(x.data)}',' '.join(map(str,x.indptr+1)),' '.join(map(str,x.indices+1)),' '.join(format(v,'.17g') for v in x.data)]
 inp=out/'csr_control_input.txt';inp.write_text(str(len(cases))+'\n'+'\n'.join(rows)+'\n');frozen[str(inp)]=sha(inp)
 results={}
 for profile in ['checked','optimized']:
  data=json.loads((out/(profile+'.json')).read_text());obj=next(Path(p) for p in data['objects_sha256'] if Path(p).name=='sklearn_robust_scaling.o');work=obj.parent;exe=work/'reference_csc_robust_control_driver.exe'
  command=[str(fc),'-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(work),'-I'+str(deps),str(driver),str(obj),str(deps/'dependency.a'),str(deps/'windows_locale_copy.o'),'-static-libgfortran','-Wl,--wrap=setlocale','-o',str(exe)]
  subprocess.run(command,stdin=subprocess.DEVNULL,check=True)
  p=subprocess.run([str(exe),str(inp)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
  assert p.returncode==0 and 'unchanged CSR controls: PASS' in p.stdout,(p.stdout,p.stderr)
  results[profile]=dict(path=str(exe),sha256=sha(exe),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
 assert frozen=={p:sha(p) for p in frozen}
 (out/'csr_control.json').write_text(json.dumps(dict(passed=True,configurations=len(cases),cases=cases,inputs_sha256=frozen,binaries=results),indent=2)+'\n')
 print('CSC/unchanged-CSR bitwise scale controls:',len(cases),'per profile')
if __name__=='__main__':main()
