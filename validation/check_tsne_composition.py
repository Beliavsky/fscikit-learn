"""Compare TSNE terminal compositions against installed sklearn 1.6.1 and clean owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
import numpy as np
import sklearn
from sklearn.manifold import TSNE
from sklearn.base import ClassNamePrefixFeaturesOutMixin
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.utils import get_tags
from build_tsne_composition import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-tsne-composition-')
    archive,=list((work/'consumer/build').rglob('libtsne-composition-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_tsne_composition_driver.f90'
    for p in [Path(__file__),driver,*[ROOT/'app'/(n+'.f90') for n in ['reference_tsne_driver','reference_tsne_bh_driver','reference_tsne_bh_fit_driver']],*[ROOT/'validation'/n for n in ['compare_tsne.py','compare_tsne_bh.py','compare_image_graph.py']]]:inputs[str(p)]=sha(p)
    for obj in [TSNE,ClassNamePrefixFeaturesOutMixin,NearestNeighbors,pairwise_distances,Pipeline,FeatureUnion,ColumnTransformer,GridSearchCV]:
        p=inspect.getsourcefile(obj);inputs[p]=sha(p)
    report=dict(status='running',workspace=str(work),sklearn_version=sklearn.__version__,inputs=inputs,profiles={},artifacts={str(p):sha(p) for p in [archive,shim,*mods.values()]},binaries=dict(package['binaries']))
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(cmd,label):
        with (OUT/(label+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,cmd)),env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            report.update(status='failed',failure_log=label+'.log');save()
            raise RuntimeError((OUT/(label+'.log')).read_text(errors='replace')[-4000:])
    env=dict(os.environ,PATH=str(FC.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    inputs[str(ROOT/'validation/compare_tsne_composition.py')]=sha(ROOT/'validation/compare_tsne_composition.py')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_tsne_core','sklearn_tsne','sklearn_manifold_composition','sklearn_pairwise_protocol','sklearn_pipeline','sklearn_search_adapters','sklearn_matrix_models']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_tsne_composition_driver','reference_tsne_driver','reference_tsne_bh_driver','reference_tsne_bh_fit_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards=dict(intermediate='Pipeline step must support transform',weights='manifold estimator fit does not accept sample_weight',union='composition unsupported transformer',rate_negative='t-SNE learning_rate parameter must be positive or auto',csr_pca='t-SNE PCA initialization requires dense feature input',array_shape='t-SNE initial embedding shape mismatch',transform='Pipeline final estimator has no transform',names_unfitted='t-SNE is not fitted')
        if profile=='optimized':
            for case,message in guards.items():
                result=subprocess.run([str(folder/'test_tsne_composition.exe'),case],env=env,capture_output=True,text=True)
                output=result.stdout+result.stderr;(OUT/(profile+'_'+case+'.log')).write_text(output)
                assert result.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        reference=OUT/(profile+'_reference')
        run([sys.executable,ROOT/'validation/compare_tsne_composition.py','--executable',folder/'reference_tsne_composition_driver.exe','--results-dir',reference],profile+'_reference')
        result=json.loads((reference/'report.json').read_text());assert result['status']=='passed' and not result['failures']
        for path,h in result['source_hashes'].items():assert sha(path)==h;inputs[path]=h
        run([sys.executable,ROOT/'validation/compare_tsne.py','--executable',folder/'reference_tsne_driver.exe','--profile',profile,'--report',OUT/(profile+'_exact.json')],profile+'_exact')
        run([sys.executable,ROOT/'validation/compare_tsne_bh.py','--executable',folder/'reference_tsne_bh_driver.exe','--fit-executable',folder/'reference_tsne_bh_fit_driver.exe','--profile',profile,'--report',OUT/(profile+'_bh.json')],profile+'_bh')
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),reference_report_sha256=sha(reference/'report.json'),cases=len(result['cases']));save()
        print(profile+': '+str(len(tests))+' suites, 8 guards and '+str(len(result['cases']))+' TSNE composition cases PASS',flush=True)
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
