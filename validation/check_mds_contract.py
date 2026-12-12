"""Compare MDS/SMACOF estimator input contracts against installed sklearn 1.6.1 and clean owned builds."""
from pathlib import Path
import hashlib,inspect,json,os,stat,subprocess,sys,tempfile
import numpy as np
import sklearn
from sklearn.manifold import MDS,smacof
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.utils import get_tags
from build_mds_contract import ROOT,OUT,FC,TESTS
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert sklearn.__version__=="1.6.1",sklearn.__version__
    package=json.loads((OUT/'package_report.json').read_text())
    assert package['status']=='passed' and package['tests']==TESTS
    work=Path(package['workspace']).resolve()
    assert work.parent==Path(tempfile.gettempdir()).resolve() and work.name.startswith('fsklearn-mds-contract-')
    archive,=list((work/'consumer/build').rglob('libmds-contract-consumer.a'))
    mods={p.stem:p for p in (work/'consumer/build').rglob('*.mod')}
    includes=sorted({p.parent for p in mods.values()});shim=work/'windows_locale_copy.o'
    inputs=dict(package['inputs'])
    driver=ROOT/'app/reference_smacof_driver.f90'
    for p in [Path(__file__),driver]:inputs[str(p)]=sha(p)
    for obj in [MDS,smacof]:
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
    inputs[str(ROOT/'validation/compare_smacof.py')]=sha(ROOT/'validation/compare_smacof.py')
    inputs[str(ROOT/'validation/check_smacof_invalid_inputs.py')]=sha(ROOT/'validation/check_smacof_invalid_inputs.py')
    inputs[str(ROOT/'app/reference_smacof_invalid_driver.f90')]=sha(ROOT/'app/reference_smacof_invalid_driver.f90')
    save()
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir(exist_ok=True);objects=[]
        flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(folder),*['-I'+str(p) for p in includes],'-J'+str(folder)]
        if profile=='optimized':
            for name in ['sklearn_smacof','sklearn_mds']:
                obj=folder/(name+'.o');run([FC,*flags,'-O3','-c',ROOT/'src'/(name+'.f90'),'-o',obj],profile+'_'+name)
                assert sha(folder/(name+'.mod'))==sha(mods[name]),name
                objects.append(obj);report['artifacts'][str(obj)]=sha(obj)
        tests=package['tests'] if profile=='checked' else []
        for name in (TESTS if profile=='optimized' else [])+['reference_smacof_driver','reference_smacof_invalid_driver']:
            source=ROOT/('test' if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([FC,*flags,source,*objects,archive,shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],profile+'_'+name+'_build')
            report['binaries'][str(exe)]=dict(sha256=sha(exe),bytes=exe.stat().st_size)
            if name in TESTS:run([exe],profile+'_'+name);tests.append(name)
        guards=dict(asymmetry='SMACOF dissimilarities must be symmetric',shape='MDS dissimilarities must be square',seed_zero='SMACOF random_state must be nonnegative',infinite_eps='invalid MDS tolerance',smacof_infinite_eps='SMACOF eps must be finite and nonnegative',init_shape='MDS initial sample count mismatch',nonmetric_zero='nonmetric SMACOF requires nonzero upper-triangle dissimilarities')
        if profile=='optimized':
            for case,message in guards.items():
                result=subprocess.run([str(folder/'test_mds_contract.exe'),case],env=env,capture_output=True,text=True)
                output=result.stdout+result.stderr;(OUT/(profile+'_'+case+'.log')).write_text(output)
                assert result.returncode and message in output and 'Fortran runtime error' not in output and 'SIGFPE' not in output
        references={}
        for api in ['MDS','smacof']:
            destination=OUT/(profile+'_'+api+'.json');cache=OUT/(api+'_source_cache.json')
            command=[sys.executable,ROOT/'validation/compare_smacof.py','--executable',folder/'reference_smacof_driver.exe','--report',destination,'--reference-cache',cache]
            if api=='MDS':command.append('--estimator')
            run(command,profile+'_'+api)
            result=json.loads(destination.read_text())
            assert result['configurations']==2943 and result['configurations']==result['successful_fits']+result['source_rejections']
            if profile=='optimized':assert result['source_calls']==0 and result['reference_cache_hits']==2943
            references[api]=dict(configurations=result['configurations'],accepted=result['successful_fits'],rejected=result['source_rejections'],max_scaled_error=result['max_scaled_error'],report_sha256=sha(destination),cache_sha256=sha(cache))
            if profile=='checked':report['artifacts'][str(cache)]=sha(cache)
            else:assert sha(cache)==report['artifacts'][str(cache)]
        invalid=OUT/(profile+'_smacof_invalid.json')
        run([sys.executable,ROOT/'validation/check_smacof_invalid_inputs.py','--executable',folder/'reference_smacof_invalid_driver.exe','--report',invalid],profile+'_smacof_invalid')
        rejection=json.loads(invalid.read_text());assert rejection['count']==16 and rejection['source_rejections']==16
        report['profiles'][profile]=dict(tests=tests,guards=list(guards),references=references,retained_smacof_rejections=16);save()
        print(profile+': '+str(len(tests))+' suites, 7 guards, 2943 MDS + 2943 SMACOF configurations and 16 retained rejections PASS',flush=True)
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
