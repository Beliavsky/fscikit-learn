"""Checked and scoped optimized SelfTraining CSR/CSC public-package validation."""
import hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODULES=['sklearn_self_training','sklearn_semi_supervised','sklearn']
TESTS=['test_self_training_sparse','test_self_training','test_self_training_bases','test_mlp_warm','test_sgd_clone',
       'test_hist_boosting','test_gradient_boosting_warm_start','test_adaboost']
DRIVERS=['reference_self_training_sparse_driver','reference_self_training_driver','reference_self_training_bases_driver','invalid_input_driver']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=ROOT/'validation/results/self_training_sparse_formal';out.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='fsklearn-self-training-sparse-'))
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
    shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    tracked=subprocess.run(['git','ls-files'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()
    paths=[ROOT/p for p in tracked if p.startswith(('src/','test/','app/','example/','vendor/','LICENSES/'))
        or p.startswith('validation/') and p.endswith('.py') or p in ['fpm.toml','LICENSE','THIRD_PARTY_NOTICES.md']]
    paths += [ROOT/p for p in ['test/test_self_training_sparse.f90','app/reference_self_training_sparse_driver.f90',
        'validation/compare_self_training_sparse.py','validation/check_self_training_sparse.py','validation/self_training_sparse_sources.json']]
    paths += [fc,fpm,shim]
    frozen={str(p):sha(p)for p in paths}
    result={'status':'running','workspace':str(work),'inputs':frozen,'commands':[],'artifacts':{},'binaries':{},'profiles':{}}
    def save():(out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    def run(command,log,cwd=None):
        result['commands'].append([str(x)for x in command]);save()
        with log.open('w')as f:
            p=subprocess.run([str(x)for x in command],cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            result['status']='failed';result['failure_log']=str(log);save()
            raise RuntimeError(str(log)+'\n'+log.read_text(errors='replace')[-2500:])
        return p
    def record(exe):
        result['binaries'][str(exe)]={'sha256':sha(exe),'bytes':exe.stat().st_size};save()
    save();consumer=work/'consumer';(consumer/'app').mkdir(parents=True)
    (consumer/'app/main.f90').write_bytes((ROOT/'test/test_self_training_sparse.f90').read_bytes())
    (consumer/'fpm.toml').write_text('name="self-training-sparse-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    run([fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror',
         '--flag','-ffree-line-length-none '+' '.join(checked),'--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale -Wl,--strip-debug',
         '--jobs','4'],out/'package.log',consumer)
    assert 'sparse self-training: PASS' in (out/'package.log').read_text()
    deps=work/'deps';deps.mkdir()
    archives=list((consumer/'build').rglob('libself-training-sparse-consumer.a'));assert len(archives)==1
    for src,name in [(archives[0],'dependency.a'),(shim,'windows_locale_copy.o')]+[(p,p.name)for p in (consumer/'build').rglob('*.mod')]:
        dst=deps/name;shutil.copy2(src,dst);result['artifacts'][str(dst)]=sha(dst)
    for exe in (consumer/'build').rglob('*.exe'):record(exe)
    print('fresh fpm public consumer: PASS',flush=True)
    sys.path.insert(0,str(ROOT/'validation'))
    from check_invalid_inputs import CASES
    for profile in ['checked','optimized']:
        folder=work/profile;folder.mkdir();current={'tests':[],'references':[],'guards':[]};result['profiles'][profile]=current;save()
        flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form',
               '-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
        numeric=['-O3']if profile=='optimized'else checked;objects=[]
        for name in MODULES:
            obj=folder/(name+'.o');run([fc,*flags,*numeric,'-c',ROOT/'src'/(name+'.f90'),'-o',obj],out/(profile+'_'+name+'.log'))
            assert sha(folder/(name+'.mod'))==sha(deps/(name+'.mod')),name
            objects.append(obj);result['artifacts'][str(obj)]=sha(obj)
        for name in TESTS+DRIVERS:
            src=ROOT/('test'if name in TESTS else 'app')/(name+'.f90');exe=folder/(name+'.exe')
            run([fc,*flags,*checked,src,*objects,deps/'dependency.a',shim,'-static-libgfortran','-Wl,--wrap=setlocale','-Wl,--strip-debug','-o',exe],out/(profile+'_'+name+'_build.log'))
            record(exe)
            if name in TESTS:
                log=out/(profile+'_'+name+'.log');run([exe],log);current['tests'].append({'name':name,'passed':True,'log':str(log)});save()
        for case,expected in CASES.items():
            if not case.startswith('st_'):continue
            p=subprocess.run([str(folder/'invalid_input_driver.exe'),case],capture_output=True,text=True,env=env)
            output=p.stdout+p.stderr
            assert p.returncode!=0 and 'fscikit-learn:'in output and expected in output and 'SIGFPE'not in output and 'Fortran runtime error'not in output,(case,output)
            current['guards'].append({'case':case,'passed':True})
        assert len(current['guards'])==19
        for case,expected in [('dense_base','no native sparse fit'),('unfitted','not fitted'),
            ('bad_csr','CSR pointer'),('missing_probability','no predict_proba'),('wrong_features','feature count mismatch'),
            ('missing_log','no predict_log_proba'),('missing_decision','no decision_function')]:
            p=subprocess.run([str(folder/'test_self_training_sparse.exe'),case],capture_output=True,text=True,env=env)
            output=p.stdout+p.stderr
            assert p.returncode!=0 and 'fscikit-learn:'in output and expected in output and 'SIGFPE'not in output and 'Fortran runtime error'not in output,(case,output)
            current['guards'].append({'case':'sparse_'+case,'passed':True})
        for label,command,report in [
          ('sparse',[sys.executable,ROOT/'validation/compare_self_training_sparse.py','--executable',folder/'reference_self_training_sparse_driver.exe','--results-dir',folder/'sparse'],folder/'sparse/report.json'),
          ('dense',[sys.executable,ROOT/'validation/compare_self_training.py','--executable',folder/'reference_self_training_driver.exe','--results-dir',folder/'dense'],folder/'dense/self_training.json'),
          ('bases',[sys.executable,ROOT/'validation/compare_self_training_bases.py','--exe',folder/'reference_self_training_bases_driver.exe','--report',folder/'bases.json'],folder/'bases.json')]:
            run(command,out/(profile+'_'+label+'.log'))
            current['references'].append({'name':label,'report':str(report),'sha256':sha(report)});save()
        current['status']='passed';print(profile+': native and reference checks PASS',flush=True);save()
    assert all(sha(p)==h for p,h in frozen.items())
    assert all(sha(p)==h for p,h in result['artifacts'].items())
    assert all(sha(p)==r['sha256']for p,r in result['binaries'].items())
    for current in result['profiles'].values():
        assert all(sha(r['report'])==r['sha256']for r in current['references'])
    result['status']='passed';result['optimized_scope']=MODULES;save()
    print('all source, dependency, binary and reference hashes verified',flush=True)
if __name__=='__main__':main()
