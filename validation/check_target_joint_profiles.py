"""Checked/scoped-O3 joint target wrappers against rebuilt module interfaces."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,subprocess,sys,tempfile


def main():
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/target_joint';deps=out/'deps_fresh'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    package=json.loads((out/'package.json').read_text());assert package['passed']
    for p,d in package['inputs_sha256'].items():assert sha(p)==d,p
    for p,v in package['artifacts'].items():assert sha(p)==sha(v['copy'])==v['sha256']
    work=Path(tempfile.mkdtemp(prefix='fsklearn-target-joint-final-'));(out/'final_workspace.txt').write_text(str(work)+'\n')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    tests=['test_target_joint','test_transformed_target','test_target_csr','test_target_matrix_selection','test_target_parameters','test_coordinate_cv_parameters','test_svr_composition','test_matrix_validation','test_matrix_search','test_matrix_curves']
    drivers=['reference_target_joint_driver']
    files=[*root.glob('src/*.f90'),*root.glob('src/*.c'),*root.glob('validation/*.py'),*deps.iterdir(),out/'reference_oracles.json',
           *[root/'test'/(n+'.f90') for n in tests],*[root/'app'/(n+'.f90') for n in drivers],fc,Path(sys.executable),
           root/'LICENSE',root/'THIRD_PARTY_NOTICES.md']
    frozen={str(p.resolve()):sha(p) for p in files if p.is_file()}
    def compact(path):
        before=sha(path);subprocess.run(['compact.exe','/C','/I','/Q',str(path)],capture_output=True,check=True);assert sha(path)==before
    def profile(name):
        folder=work/name;folder.mkdir();report=out/(name+'.json')
        result=dict(profile=name,status='running',inputs_sha256=frozen,commands=[],objects={},binaries={},native=[],guards=[])
        def save():report.write_text(json.dumps(result,indent=2)+'\n')
        def run(cmd,**kw):
            cmd=list(map(str,cmd));result['commands'].append(cmd);save()
            return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kw)
        save()
        with (out/(name+'.log')).open('w') as log:
            flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
            checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
            for module in ['sklearn_matrix_regression','sklearn_compose','sklearn']:
                obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',root/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
                objects.append(obj);result['objects'][str(obj)]=sha(obj)
                assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')), 'Module interface differs from fresh package: '+module
            for program in tests+drivers:
                exe=folder/(program+'.exe');source=root/('app' if program in drivers else 'test')/(program+'.f90')
                run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True)
                compact(exe);result['binaries'][program]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
                if program in tests:
                    p=run([exe],capture_output=True,text=True);result['native'].append(dict(program=program,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,result['native'][-1]
            for mode,message in [('singleton','squeezes a singleton target'),('weights','multi-task fit does not accept sample_weight'),
                                 ('sparse_fit','regressor has no native CSR matrix fit bridge')]:
                p=run([result['binaries']['test_target_joint']['path'],mode],capture_output=True,text=True)
                result['guards'].append(dict(mode=mode,expected=message,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
            memory=out/(name+'_memory.json')
            run([sys.executable,root/'validation/check_target_joint_memory.py','--executable',result['binaries']['test_target_joint']['path'],'--report',memory],stdout=log,stderr=subprocess.STDOUT,check=True)
            result['memory']=dict(path=str(memory),sha256=sha(memory));save()
            comparison=out/(name+'_source.json')
            run([sys.executable,root/'validation/compare_target_joint.py','--executable',result['binaries'][drivers[0]]['path'],'--report',comparison,'--oracles',out/'reference_oracles.json'],stdout=log,stderr=subprocess.STDOUT,check=True)
            result['comparison']=dict(path=str(comparison),sha256=sha(comparison));save()
        assert frozen=={p:sha(p) for p in frozen},'Frozen validation inputs changed'
        result['status']='complete';save();print(name,'joint target profiles PASS',flush=True)
        return dict(profile=name,returncode=0)
    terminal=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(profile,n):n for n in ['checked','optimized']}
        for task in concurrent.futures.as_completed(tasks):
            try:terminal.append(task.result())
            except Exception as error:terminal.append(dict(profile=tasks[task],returncode=1,error=repr(error)));print(tasks[task],repr(error),flush=True)
    (out/'terminal.json').write_text(json.dumps(terminal,indent=2)+'\n');assert all(v['returncode']==0 for v in terminal),terminal


if __name__=='__main__':main()
