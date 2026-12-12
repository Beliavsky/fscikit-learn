"""Compare Isomap sparse feature input against installed sklearn 1.6.1 and clean owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
import numpy as np
import scipy.sparse as sp
import warnings
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances as source_distances
import scipy
import sklearn
from sklearn.manifold import Isomap
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.utils import get_tags
from build_isomap_sparse_features import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-isomap-sparse-features-')
    archive,=list((work/'consumer/build').rglob('libisomap-sparse-features-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_isomap_sparse_features_driver.f90'
    for p in [Path(__file__),driver]:inputs[str(p)]=sha(p)
    for obj in [Isomap,Pipeline,FeatureUnion,ColumnTransformer,Ridge,GridSearchCV,NearestNeighbors,NearestNeighbors._fit,source_distances,sp.csr_matrix]:
        p=inspect.getsourcefile(obj);inputs[p]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,numpy_version=np.__version__,scipy_version=scipy.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    x=np.zeros((23,17))
    for j in range(1,18):
        for i in range(1,24):
            if (i+3*j)%5==0 or (2*i+j)%7==0:x[i-1,j-1]=np.sin(.17*i*j)+.031*i
    references=[];source_warnings=[]
    metrics=['euclidean','l2','manhattan','cityblock','l1','cosine','minkowski','minkowski']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for k in range(1,65):
            m=(k-1)%8;radius=((k-1)//8)%2;layout=((k-1)//16)%2;query=((k-1)//32)%2
            values=x.copy()
            if m==5 and radius:values[0]=0
            q=values[2:8].copy();q[:,1]+=.07
            if m==5 and radius:q[0]=0
            sx=sp.csr_matrix(values);sq=sp.csr_matrix(q)
            if layout:
                for i in range(23):
                    lo,hi=sx.indptr[i:i+2];sx.indices[lo:hi]=sx.indices[lo:hi][::-1];sx.data[lo:hi]=sx.data[lo:hi][::-1]
                sx.has_sorted_indices=False
            r=2.1 if m==5 else (8.3 if m in [2,3,4,6] else 3.7)
            base=Isomap(n_neighbors=None if radius else 4,radius=r if radius else None,n_components=2,
                        eigen_solver='dense',metric=metrics[m],p=1 if m==6 else 2,path_method='D' if layout else 'auto')
            z=base.fit_transform(sx);projection=base.transform(q if query else sq)
            parts=[base.dist_matrix_,z,projection,np.asarray([base.reconstruction_error()])]
            expected=np.concatenate([np.asarray(v).ravel(order='F') for v in parts]);references.append(expected)
            np.savetxt(OUT/f'source_{k}.txt',expected)
        source_warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    report['source_warnings']=source_warnings
    report['source_contracts']=['CSR feature storage','eight sparse metric/p combinations','fixed-count/radius neighborhoods',
                                'canonical/unsorted training CSR','CSR/dense queries','cosine zero rows with radius graph']
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_manifold']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_isomap_sparse_features_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards=dict(metric='Isomap metric is not valid for sparse feature input',width='Isomap query feature count mismatch',nan='pairwise CSR contains NaN or infinity')
        if profile=='optimized':
            for case,message in guards.items():
                result=subprocess.run([str(folder/'test_isomap_sparse_features.exe'),case],env=env,capture_output=True,text=True)
                output=result.stdout+result.stderr;(OUT/(profile+'_'+case+'.log')).write_text(output)
                assert result.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        cases=[]
        for k,expected in enumerate(references,1):
            label=f'{profile}_case_{k}';run([folder/'reference_isomap_sparse_features_driver.exe',k],label)
            actual=np.fromstring((OUT/(label+'.log')).read_text(),sep=' ')
            assert actual.shape==expected.shape,(label,actual.shape,expected.shape)
            difference=float(np.max(np.abs(actual-expected)))
            cases.append(dict(case=k,max_absolute_difference=difference,values=len(actual)))
            report['profiles'][profile]=dict(tests=tests,guards=list(guards),cases=cases);save()
            assert np.allclose(actual,expected,rtol=2e-7,atol=2e-8),(label,difference)
        print(profile+': '+str(len(tests))+' suites, 3 guards and 64 Source sparse-feature cases PASS',flush=True)
    assert all(sha(p)==h for p,h in inputs.items())
    assert all(sha(p)==h for p,h in report['artifacts'].items())
    assert all(sha(p)==v['sha256'] for p,v in report['binaries'].items())
    evidence=[p for p in OUT.rglob('*') if p.is_file() and p!=OUT/'report.json']
    report['evidence']={str(p):sha(p) for p in evidence};save()
    for p in [work,*work.parents,*work.rglob('*')]:assert not p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,str(p)
    removed=sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    literal=str(work).replace("'","''")
    subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Remove-Item -LiteralPath '"+literal+"' -Recurse -Force"],check=True)
    assert not work.exists() and all(sha(p)==h for p,h in report['evidence'].items())
    report.update(status='passed',workspace_removed=True,removed_logical_bytes=removed,post_cleanup_hash_audit='passed');save()
    print('Owned workspace removed; retained evidence audit PASS',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        path=OUT/'report.json'
        if path.exists():
            result=json.loads(path.read_text());result.update(status='failed',exception=repr(error))
            path.write_text(json.dumps(result,indent=2)+'\n')
        raise
