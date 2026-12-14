"""Small checked build of actual repository sources, with owned-workspace cleanup."""
from pathlib import Path
import hashlib,json,os,shutil,stat,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/ridge_cv_matvec';OUT.mkdir(parents=True,exist_ok=True)
FC=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 work=Path(tempfile.mkdtemp(prefix='fsklearn-numpy-matvec-preflight-')).resolve()
 sources=[ROOT/'src/sklearn_common.f90',ROOT/'src/sklearn_blas_reduction.f90',ROOT/'vendor/lapack-svd/src/fsk_svd_blas_updates.f90',ROOT/'src/sklearn_numpy_matvec.f90',ROOT/'validation/numpy_matvec_cabi.f90']
 frozen={str(p):sha(p) for p in [Path(__file__),ROOT/'validation/compare_numpy_matvec.py',FC,*sources]}
 env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 library=work/'matvec.dll';command=[str(FC),'-shared','-static-libgfortran','-ffree-line-length-none','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-J'+str(work),'-I'+str(work),*map(str,sources),'-o',str(library)]
 with (OUT/'preflight_build.log').open('w') as log:subprocess.run(command,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 subprocess.run([sys.executable,ROOT/'validation/compare_numpy_matvec.py','--library',library,'--report',OUT/'preflight_raw.json'],cwd=ROOT,env=env,check=True)
 assert all(sha(p)==h for p,h in frozen.items())
 report=dict(inputs=frozen,command=command,library_sha256=sha(library),raw_sha256=sha(OUT/'preflight_raw.json'))
 assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-numpy-matvec-preflight-')
 count=total=0
 for base,dirs,files in os.walk(work):
  for name in dirs+files:
   p=Path(base)/name;info=p.lstat();assert not info.st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT,p
   if p.is_file():count+=1;total+=info.st_size
 assert not work.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
 shutil.rmtree(work);report['cleanup']=dict(workspace=str(work),removed=not work.exists(),files=count,logical_bytes=total)
 (OUT/'preflight.json').write_text(json.dumps(report,indent=2)+'\n');print('Preflight completed and owned workspace removed')

if __name__=='__main__':main()
