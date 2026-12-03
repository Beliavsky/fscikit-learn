"""Frozen checked and scoped-O3 vector smoothing and retained NB validation."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
TESTS=['test_bernoulli_vector','test_bernoulli_options','test_discrete_stream',
       'test_nb_sparse','test_nb_smoothing','test_nb_signed','test_nb_signed_queries',
       'test_nb_weighted_scores','test_nb_label_encoding','test_bayes_neighbors',
       'test_discrete_multiclass','test_discrete_calibration','test_incremental_sparse',
       'test_incremental_selector','test_incremental_multioutput','test_incremental_curves',
       'test_incremental_boundary']
DRIVERS=['reference_bernoulli_options_driver','reference_bernoulli_options_invalid_driver',
         'reference_nb_sparse_driver','reference_nb_smoothing_driver']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    work=args.report.resolve().parent/args.report.stem;work.mkdir(parents=True,exist_ok=True)
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=Path(os.environ['TEMP'])/'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    files=[*ROOT.glob('src/*.f90'),*ROOT.glob('validation/*.py'),
           *[ROOT/'test'/(n+'.f90') for n in TESTS],*[ROOT/'app'/(n+'.f90') for n in DRIVERS],
           ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',compiler,shim,*args.deps.glob('*')]
    frozen={str(p):sha(p) for p in files};native=[];evidence={}
    flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(args.deps.resolve())]
    checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    scoped=['-O3','-funroll-loops'] if args.profile=='optimized' else checked
    obj=work/'sklearn_naive_bayes.o'
    subprocess.run([str(compiler),*flags,*scoped,'-c',str(ROOT/'src/sklearn_naive_bayes.f90'),'-o',str(obj)],check=True)
    for folder,names in [('test',TESTS),('app',DRIVERS)]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(compiler),*flags,*checked,str(ROOT/folder/(name+'.f90')),str(obj),
                            str(args.deps.resolve()/'dependency.a'),'-static-libgfortran',str(shim),
                            '-Wl,--wrap=setlocale','-o',str(binary)],check=True)
            if folder=='test':
                p=subprocess.run([str(binary)],capture_output=True,text=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                native.append(dict(program=name,passed=True,sha256=sha(binary)))
                print(args.profile,name,'PASS',flush=True)
    for key,script,driver in [
        ('vector','compare_bernoulli_vector.py',DRIVERS[0]),
        ('smoothing','compare_nb_smoothing.py',DRIVERS[3]),
        ('sparse','compare_nb_sparse.py',DRIVERS[2]),
        ('bernoulli','compare_bernoulli_options.py',DRIVERS[0])]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text())
        assert result.get('verification_complete',True) and not result.get('gaps',[])
        assert all(c['passed'] for c in result.get('checks',[]))
        if key=='vector':
            assert (result['configurations'],result['fits'],result['groups'])==(2016,4032,40320)
            assert len(result['guards'])==14 and all(g['passed'] for g in result['guards'])
        evidence[key]=dict(report=str(report),sha256=sha(report))
        if key in ('smoothing','sparse'):
            invalid=report.with_name(report.stem+'_invalid.json');data=json.loads(invalid.read_text())
            assert data['checks'] and all(c['passed'] for c in data['checks'])
            evidence[key+'_invalid']=dict(report=str(invalid),sha256=sha(invalid))
    p=subprocess.run([sys.executable,str(ROOT/'validation/check_bernoulli_options_invalid_inputs.py'),
                      '--executable',str(work/(DRIVERS[1]+'.exe'))],capture_output=True,text=True)
    assert p.returncode==0 and '20 Bernoulli option input guards passed' in p.stdout,(p.stdout,p.stderr)
    evidence['option_guards']=dict(passed=True,guards=20,sha256=sha(work/(DRIVERS[1]+'.exe')))
    assert frozen=={str(p):sha(p) for p in files},'audit inputs changed'
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,
        native=native,evidence=evidence,inputs_sha256=frozen,object_sha256=sha(obj)),indent=2)+'\n')
    print(args.profile,'Bernoulli vector smoothing profile COMPLETE',flush=True)


if __name__=='__main__':main()
