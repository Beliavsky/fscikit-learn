"""Frozen checked/scoped O3 spectral embedding functional integration audit."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TESTS=['test_spectral_function','test_cluster_functions','test_dbscan','test_affinity_propagation','test_modes_spectral','test_mean_shift_seeding','test_cluster_decomposition',
 'test_spectral_controls','test_spectral_qr','test_spectral_discretize','test_spectral_sparse',
 'test_weighted_kmeans','test_elkan_kmeans','test_bisecting_kmeans']
def main():
 ap=argparse.ArgumentParser()
 for n in ['objects','archive','compiler','shim','report']:ap.add_argument('--'+n,required=True,type=Path)
 ap.add_argument('--profile',choices=['checked','optimized'],required=True);a=ap.parse_args()
 for n in ['objects','archive','compiler','shim','report']:setattr(a,n,getattr(a,n).resolve())
 os.environ['PATH']=str(a.compiler.parent)+os.pathsep+os.environ['PATH']
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 import sklearn,numpy,scipy
 import numpy._core._multiarray_umath,numpy.random.mtrand,numpy.random._mt19937,numpy.random._generator,numpy.random._pcg64
 import scipy.sparse._csr,scipy.sparse._sparsetools,scipy.sparse.csgraph._laplacian,scipy.linalg._flapack
 import importlib
 arpack_module=importlib.import_module('scipy.sparse.linalg._eigen.arpack.arpack')
 src=Path(sklearn.__file__).parent
 paths=list((ROOT/'src').glob('sklearn_*.f90'))+[ROOT/'test'/(n+'.f90') for n in TESTS]
 paths += [ROOT/'app/reference_spectral_function_driver.f90',ROOT/'validation/compare_spectral_function.py',Path(__file__),
  ROOT/'LICENSE',ROOT/'LICENSES/scikit-learn-COPYING',ROOT/'LICENSES/numpy-COPYING',ROOT/'THIRD_PARTY_NOTICES.md',a.archive,a.compiler,a.shim,Path(sys.executable)]
 paths += [src/p for p in ['manifold/_spectral_embedding.py','cluster/_affinity_propagation.py','cluster/_dbscan.py','cluster/_mean_shift.py','neighbors/_base.py','neighbors/_unsupervised.py','metrics/pairwise.py','utils/extmath.py','base.py','utils/validation.py']]
 paths += [Path(m.__file__) for m in [numpy._core._multiarray_umath,numpy.random.mtrand,numpy.random._mt19937,numpy.random._generator,numpy.random._pcg64,scipy.sparse._csr,scipy.sparse._sparsetools,scipy.sparse.csgraph._laplacian,scipy.linalg._flapack,arpack_module]]
 paths += list((src/'neighbors').glob('*.pyd'))+list((src/'cluster').glob('_dbscan_inner*.pyd'))
 paths += list((Path(scipy.__file__).parent/'sparse/linalg/_eigen/arpack').glob('*.pyd'))
 from threadpoolctl import threadpool_info
 paths += [Path(p['filepath']) for p in threadpool_info()]
 frozen={str(p.resolve()):sha(p) for p in paths}
 result=dict(verification_complete=False,profile=a.profile,optimized_scope=['sklearn_spectral'] if a.profile=='optimized' else [],inputs_sha256=frozen,native=[],sklearn=sklearn.__version__,numpy=numpy.__version__,scipy=scipy.__version__)
 def save():a.report.write_text(json.dumps(result,indent=2)+'\n')
 save()
 with tempfile.TemporaryDirectory(prefix='spectral-function-audit-',dir=a.report.parent) as d:
  w=Path(d);archive=w/'checked.a';shutil.copyfile(a.archive,archive);assert sha(archive)==frozen[str(a.archive)]
  flags=['-J'+str(w),'-I'+str(w),'-I'+str(a.objects)]
  mode=['-O3','-funroll-loops'] if a.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
  objects=[]
  for name in ['sklearn_spectral']:
   obj=w/(name+'.o');subprocess.run([str(a.compiler),*mode,*flags,'-c',str(ROOT/'src'/(name+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
  result['objects_sha256']={p.name:sha(p) for p in objects}
  def link(source,exe):
   subprocess.run([str(a.compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',*flags,str(source),*map(str,reversed(objects)),str(archive),'-static-libgfortran',str(a.shim),'-Wl,--wrap=setlocale','-o',str(exe)],check=True)
  for n in TESTS:
   exe=w/(n+'.exe');link(ROOT/'test'/(n+'.f90'),exe);digest=sha(exe)
   p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=180);assert p.returncode==0,(n,p.stdout,p.stderr)
   assert sha(exe)==digest;result['native'].append(dict(name=n,executable_sha256=digest,returncode=p.returncode,stdout=p.stdout));save()
  facade=w/'facade.f90';facade.write_text((ROOT/'test/test_spectral_function.f90').read_text().replace('use sklearn_spectral,only:','use sklearn,only:'))
  exe=w/'facade.exe';link(facade,exe);p=subprocess.run([str(exe)],capture_output=True,text=True,check=True)
  result['facade']=dict(executable_sha256=sha(exe),stdout=p.stdout)
  exe=w/'reference_spectral_function_driver.exe';link(ROOT/'app/reference_spectral_function_driver.f90',exe)
  report=a.report.with_name(a.report.stem+'_comparison.json')
  subprocess.run([sys.executable,str(ROOT/'validation/compare_spectral_function.py'),'--exe',str(exe),'--report',str(report)],check=True)
  result['comparison']=dict(report=str(report),sha256=sha(report),result=json.loads(report.read_text()))
 assert all(sha(p)==v for p,v in frozen.items())
 result['verification_complete']=True;save();print(json.dumps(dict(verification_complete=True,profile=a.profile,native_tests=len(TESTS),cases=result['comparison']['result']['cases'])))
if __name__=='__main__':main()
