"""Rebuild the previous shared core in the exact FactorAnalysis dependency closure."""
from pathlib import Path
import gzip,json,os,re,shutil,stat,subprocess,sys,tempfile
import build_randomized_economy as cfg
ROOT=cfg.ROOT;OUT=cfg.OUT;sha=cfg.sha

def main():
 files={p.stem.lower():p for p in (ROOT/'src').glob('*.f90')};seen=set()
 def visit(name):
  if name in seen or name not in files:return
  seen.add(name)
  for dep in re.findall(r'^\s*use(?:\s*,[^:\n]*::|\s*::)?\s*(\w+)',files[name].read_text(),re.M|re.I):visit(dep.lower())
 visit('sklearn_factor_analysis')
 inputs=[files[n] for n in sorted(seen)]+[Path(__file__),ROOT/'validation/compare_factor_state.py',ROOT/'app/reference_factor_state_driver.f90',OUT/'baseline_randomized_svd_core.f90',ROOT/'validation/windows_locale_copy.c']
 inputs += [p for p in (ROOT/'vendor/lapack-svd').rglob('*') if p.is_file() and p.suffix.lower() in ['.f90','.f','.c','.h','.toml']]
 frozen={str(p):sha(p) for p in inputs}
 work=Path(tempfile.mkdtemp(prefix='fsklearn-randomized-factor-')).resolve();(work/'src').mkdir();(work/'app').mkdir()
 for name in seen:shutil.copy2(OUT/'baseline_randomized_svd_core.f90' if name=='sklearn_randomized_svd_core' else files[name],work/'src'/(name+'.f90'))
 shutil.copy2(ROOT/'app/reference_factor_state_driver.f90',work/'app/main.f90')
 (work/'fpm.toml').write_text('name="randomized-factor-baseline"\n[dependencies]\nfsklearn-lapack-svd={path="'+(ROOT/'vendor/lapack-svd').as_posix()+'"}\n')
 env=dict(os.environ,PATH=str(cfg.FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 def run(args,label,allowed=(0,)):
  with (OUT/(label+'.log')).open('w') as log:p=subprocess.run(list(map(str,args)),cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
  assert p.returncode in allowed,(label,p.returncode,(OUT/(label+'.log')).read_text(errors='replace')[-3000:])
 shim=work/'shim.o';run([cfg.FC.with_name('gcc.exe'),'-c',ROOT/'validation/windows_locale_copy.c','-o',shim],'factor_baseline_shim')
 run([cfg.FPM,'build','--compiler','gfortran.exe','--flag',cfg.FLAGS,'--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug','--jobs','4'],'factor_baseline_build')
 exe,=list((work/'build').rglob('randomized-factor-baseline.exe'))
 run([sys.executable,ROOT/'validation/compare_factor_state.py','--executable',exe,'--report',OUT/'factor_baseline.json'],'factor_baseline',(0,1))
 before=json.loads((OUT/'factor_baseline.json').read_text())
 with gzip.open(OUT/'factor.json.gz','rt') as f:after=json.load(f)
 assert before['input_sha256']==after['input_sha256'] and before['configurations']==after['configurations']
 def fields(data):return {(i,d.get('repeat',-1),d['field']) for i,v in enumerate(data['records']) for d in v['differences']}
 old=fields(before);new=fields(after)
 r=dict(configurations=after['configurations'],baseline_failure_cases=len(before['failures']),failure_cases=len(after['failures']),baseline_difference_groups=len(old),difference_groups=len(new),resolved_groups=sorted(old-new),new_groups=sorted(new-old),inputs=frozen,executable_sha256=sha(exe))
 with (OUT/'factor_baseline.json').open('rb') as inp,gzip.open(OUT/'factor_baseline.json.gz','wb',compresslevel=9) as out:shutil.copyfileobj(inp,out)
 (OUT/'factor_baseline.json').unlink();assert all(sha(p)==h for p,h in frozen.items())
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-randomized-factor-')
 count=total=0
 for base,dirs,items in os.walk(work):
  for name in dirs+items:
   p=Path(base)/name;s=p.lstat();assert not s.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=s.st_size
 shutil.rmtree(work);r['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'factor_baseline_report.json').write_text(json.dumps(r,indent=2)+'\n')
 print({k:v for k,v in r.items() if k not in ['inputs','resolved_groups','new_groups']},'resolved',len(old-new),'new',len(new-old))
if __name__=='__main__':main()
