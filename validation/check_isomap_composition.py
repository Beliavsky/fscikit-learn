"""Compare Isomap compositions against installed sklearn 1.6.1 and clean owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
import numpy as np
import sklearn
from sklearn.manifold import Isomap
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.utils import get_tags
from build_isomap_composition import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-isomap-composition-')
    archive,=list((work/'consumer/build').rglob('libisomap-composition-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_isomap_composition_driver.f90'
    for p in [Path(__file__),driver]:inputs[str(p)]=sha(p)
    for obj in [Isomap,Pipeline,FeatureUnion,ColumnTransformer,Ridge,GridSearchCV]:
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
    x=np.array([[.13*i,np.sin(.31*i),np.cos(.17*i)] for i in range(1,26)])
    y=1+2*x[:,0]-x[:,1];q=x[1:9]+.01
    references=[]
    for k in range(1,9):
        base=Isomap(n_neighbors=3+2*(k%2),n_components=1+(k//2)%2,eigen_solver='dense',metric='minkowski' if k<=4 else 'euclidean',p=1 if k<=4 else 2,path_method='FW' if k%2==0 else 'D')
        graph=Pipeline([('map',base),('ridge',Ridge(alpha=.3))]).fit(x,y)
        parts=[graph[:1].transform(q),graph.predict(q)]
        union=FeatureUnion([('map',base),('raw','passthrough')]).fit(x,y)
        parts.append(union.transform(q))
        columns=ColumnTransformer([('map',base,[2,0])]).fit(x,y)
        parts.append(columns.transform(q))
        search=GridSearchCV(graph,{'map__n_neighbors':[3,5]},cv=3,scoring='neg_mean_squared_error').fit(x,y)
        parts.extend([search.cv_results_['mean_test_score'],search.predict(q)])
        expected=np.concatenate([np.asarray(z).ravel(order='F') for z in parts])
        references.append(expected)
        np.savetxt(OUT/f'source_{k}.txt',expected)
        assert graph[:1].get_feature_names_out().tolist()==['isomap'+str(i) for i in range(base.n_components)]
        assert union.get_feature_names_out()[0]=='map__isomap0'
        assert columns.get_feature_names_out()[0]=='map__isomap0'
    assert not get_tags(Isomap(metric='precomputed')).input_tags.pairwise
    report['source_contracts']=['feature names','precomputed input tag is false','dense fit/transform','Pipeline regression','FeatureUnion passthrough','ColumnTransformer selection','GridSearchCV scores/refit']
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_feature_composition','sklearn_decomposition_search']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_isomap_composition_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        cases=[]
        for k,expected in enumerate(references,1):
            label=f'{profile}_case_{k}';run([folder/'reference_isomap_composition_driver.exe',k],label)
            actual=np.fromstring((OUT/(label+'.log')).read_text(),sep=' ')
            assert actual.shape==expected.shape,(label,actual.shape,expected.shape)
            difference=float(np.max(np.abs(actual-expected)))
            cases.append(dict(case=k,max_absolute_difference=difference,values=len(actual)))
            report['profiles'][profile]=dict(tests=tests,cases=cases);save()
            assert np.allclose(actual,expected,rtol=2e-7,atol=2e-8),(label,difference)
        print(profile+': '+str(len(tests))+' suites and 8 Source composition/search cases PASS',flush=True)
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

if __name__=='__main__':main()
