"""Checked/scoped-O3 range searches against the newly rebuilt parameter ABI."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,subprocess,sys,tempfile


def main():
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/range_parameters';deps=out/'deps_fresh'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    package=json.loads((out/'package.json').read_text());assert package['passed']
    for p,d in package['inputs_sha256'].items():assert sha(p)==d,p
    for p,v in package['artifacts'].items():assert sha(p)==sha(v['copy'])==v['sha256']
    work=Path(tempfile.mkdtemp(prefix='fsklearn-range-parameters-final-'));(out/'final_workspace.txt').write_text(str(work)+'\n')
    fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    tests=['test_range_parameters','test_parameter_space','test_search','test_matrix_search','test_matrix_validation',
           'test_matrix_curves','test_target_parameters','test_target_matrix_selection']
    drivers=['reference_range_parameter_driver','reference_parameter_space_driver']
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
            flags=['-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
            checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
            for module in ['sklearn_parameter_space','sklearn_search_adapters']:
                obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',root/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
                objects.append(obj);result['objects'][str(obj)]=sha(obj)
            for program in tests+drivers:
                exe=folder/(program+'.exe');source=root/('app' if program in drivers else 'test')/(program+'.f90')
                run([fc,*flags,*checked,source,*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True)
                compact(exe);result['binaries'][program]=dict(path=str(exe),sha256=sha(exe),bytes=exe.stat().st_size);save()
                if program in tests:
                    p=run([exe],capture_output=True,text=True);result['native'].append(dict(program=program,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,result['native'][-1]
            for mode,message in [('kind','parameter value must be a numeric vector'),('unallocated','parameter vector is unallocated'),
                                 ('feature_length','search MinMaxScaler feature_range requires two values'),('quantile_length','search RobustScaler quantile_range requires two values')]:
                p=run([result['binaries']['test_range_parameters']['path'],mode],capture_output=True,text=True)
                result['guards'].append(dict(mode=mode,expected=message,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
                assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
            comparison=out/(name+'_source.json')
            run([sys.executable,root/'validation/compare_range_parameters.py','--executable',result['binaries'][drivers[0]]['path'],'--report',comparison,'--oracles',out/'reference_oracles.json'],stdout=log,stderr=subprocess.STDOUT,check=True)
            result['comparison']=dict(path=str(comparison),sha256=sha(comparison));save()
            label='checked' if name=='checked' else 'release'
            (folder/'validation/results').mkdir(parents=True,exist_ok=True)
            code='from pathlib import Path;import sys;sys.path.insert(0,'+repr(str(root/'validation'))+');import compare_parameter_space as c;c.ROOT=Path('+repr(str(folder))+');c.main()'
            run([sys.executable,'-c',code,'--profile',label,'--executable',result['binaries'][drivers[1]]['path']],stdout=log,stderr=subprocess.STDOUT,check=True)
            legacy=folder/'validation/results'/('parameter_space_'+label+'.json')
            result['legacy']=dict(path=str(legacy),sha256=sha(legacy));save()
        assert frozen=={p:sha(p) for p in frozen},'Frozen validation inputs changed'
        result['status']='complete';save();print(name,'range parameters PASS',flush=True)
        return dict(profile=name,returncode=0)
    terminal=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(profile,n):n for n in ['checked','optimized']}
        for task in concurrent.futures.as_completed(tasks):
            try:terminal.append(task.result())
            except Exception as error:terminal.append(dict(profile=tasks[task],returncode=1,error=repr(error)));print(tasks[task],repr(error),flush=True)
    (out/'terminal.json').write_text(json.dumps(terminal,indent=2)+'\n');assert all(v['returncode']==0 for v in terminal),terminal


if __name__=='__main__':main()
