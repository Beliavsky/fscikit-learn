"""Checked/optimized actual-source covariance preflight with owned cleanup."""
from pathlib import Path
import hashlib,json,os,shutil,stat,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ridge_cv_leverage';FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 OUT.mkdir(parents=True,exist_ok=True);work=Path(tempfile.mkdtemp(prefix='fsklearn-leverage-preflight-')).resolve()
 sources=[ROOT/name for name in ['src/sklearn_common.f90','src/sklearn_ieee_math.f90','src/sklearn_sparse.f90','src/sklearn_csc.f90','src/sklearn_ridge_sparse_moments.f90','src/sklearn_blas_reduction.f90','vendor/lapack-svd/src/fsk_svd_blas_updates.f90','src/sklearn_numpy_matvec.f90','src/sklearn_ridge_leverage.f90','validation/ridge_leverage_cabi.f90']]
 frozen={str(p):sha(p) for p in [FC,Path(__file__),ROOT/'validation/compare_ridge_leverage.py',*sources]};env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 libraries=[];commands=[]
 for profile,extra in [('checked',['-O0']),('optimized',['-O3','-march=native'])]:
  folder=work/profile;folder.mkdir();dll=folder/('leverage_'+profile+'.dll');libraries.append(dll)
  command=[str(FC),'-shared','-static-libgfortran','-ffree-line-length-none','-fcheck=all','-fbacktrace',*extra,'-J'+str(folder),'-I'+str(folder),*map(str,sources),'-o',str(dll)];commands.append(command)
  with (OUT/('preflight_'+profile+'.log')).open('w') as log:subprocess.run(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 command=[sys.executable,ROOT/'validation/compare_ridge_leverage.py','--report',OUT/'preflight_raw.json']
 for path in libraries:command+=['--library',path]
 subprocess.run(command,cwd=ROOT,env=env,check=True);assert all(sha(p)==h for p,h in frozen.items())
 report=dict(inputs=frozen,commands=commands,binaries={str(p):sha(p) for p in libraries},raw_sha256=sha(OUT/'preflight_raw.json'))
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-leverage-preflight-') and not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'preflight.json').write_text(json.dumps(report,indent=2)+'\n');print('Leverage preflight completed and owned workspace removed')

if __name__=='__main__':main()
