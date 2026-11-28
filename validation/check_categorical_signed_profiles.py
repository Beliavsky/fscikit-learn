"""Checked/scoped-O3 signed CategoricalNB and retained reference audits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile
import check_invalid_inputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir',type=Path,required=True);ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--all-native',action='store_true');ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];objects=args.build_dir/'gfortran.exe_F638FECF362AB298'
    binaries=args.build_dir/'gfortran.exe_E1FE13DB8881E18E';archive=objects/'fscikit-learn/libfscikit-learn.a'
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=Path(tempfile.gettempdir())/'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH'];os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    selected=[root/'test'/p for p in ['test_categorical_nb.f90','test_categorical_signed.f90',
        'test_nb_weighted_scores.f90','test_bayes_neighbors.f90','test_nb_signed.f90']]
    drivers=[root/'app'/p for p in ['reference_categorical_signed_driver.f90','reference_categorical_nb_driver.f90',
        'reference_categorical_smoothing_driver.f90','reference_nb_weighted_scores_driver.f90','invalid_input_driver.f90']]
    examples=[root/'example/categorical_retraction.f90']
    files=[Path(__file__),*selected,*drivers,*examples,*[root/p for p in ['src/sklearn_categorical_nb.f90','src/sklearn_ieee_math.f90',
        'validation/compare_categorical_signed.py','validation/check_categorical_signed.py','validation/compare_categorical_nb.py',
        'validation/compare_categorical_smoothing.py','validation/compare_nb_weighted_scores.py','validation/check_invalid_inputs.py']]]
    hashes={str(p):sha(p) for p in files};archive_hash=sha(archive);compiler_hash=sha(compiler);evidence={}
    result=dict(profile=args.profile,native=[],examples=[],evidence=evidence,source_sha256=hashes,archive_sha256=archive_hash,
        compiler_sha256=compiler_hash,verification_complete=False,project_strict_source_parity=False)
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    programs=sorted(p for p in (root/'test').glob('*.f90') if re.search(r'^\s*program\s',p.read_text(),re.I|re.M)) if args.all_native else selected
    with tempfile.TemporaryDirectory(prefix='fsklearn-cat-signed-',dir=args.report.resolve().parent) as temporary:
        work=Path(temporary)
        if args.profile=='optimized':
            frozen=work/'checked.a';shutil.copyfile(archive,frozen);assert sha(frozen)==archive_hash==sha(archive)
            flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(objects)];module=work/'categorical.o'
            subprocess.run([str(compiler),'-O3','-funroll-loops',*flags,'-c',str(root/'src/sklearn_categorical_nb.f90'),'-o',str(module)],check=True)
            evidence['optimized_object_sha256']=sha(module)
            for p in programs+drivers+examples:
                subprocess.run([str(compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',*flags,
                    str(p),str(module),str(frozen),'-static-libgfortran',str(shim),'-Wl,--wrap=setlocale',
                    '-o',str(work/(p.stem+'.exe'))],check=True)
        def executable(p):return work/(p.stem+'.exe') if args.profile=='optimized' else binaries/p.relative_to(root).with_suffix('.exe')
        def native(p):
            binary=executable(p);digest=sha(binary);run=subprocess.run([str(binary)],capture_output=True,text=True)
            assert sha(binary)==digest and run.returncode==0,(p,run.stdout[-1000:],run.stderr[-1500:])
            print(p.stem,'PASS',flush=True);return dict(program=p.stem,binary_sha256=digest,passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:result['native']=list(pool.map(native,programs))
        result['examples']=[native(p) for p in examples];checkpoint()
        for key,script,program in [('signed','compare_categorical_signed.py',drivers[0]),
                ('traces_memory','check_categorical_signed.py',selected[1]),('legacy','compare_categorical_nb.py',drivers[1]),
                ('smoothing','compare_categorical_smoothing.py',drivers[2]),('scores','compare_nb_weighted_scores.py',drivers[3])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            command=[sys.executable,str(root/'validation'/script),'--executable',str(executable(program)),'--report',str(report)]
            if key in ['legacy','smoothing']:command+=['--profile','checked' if args.profile=='checked' else 'release']
            subprocess.run(command,check=True);data=json.loads(report.read_text())
            assert not data.get('gaps',[]) and data.get('passed',True) and all(c['passed'] for c in data.get('checks',[]))
            evidence[key]=dict(report=str(report),sha256=sha(report),script=str(root/'validation'/script));checkpoint()
        guards=[];binary=executable(drivers[4]);digest=sha(binary)
        for case,message in check_invalid_inputs.CASES.items():
            if not case.startswith('cat_'):continue
            run=subprocess.run([str(binary),case],capture_output=True,text=True);output=run.stdout+run.stderr
            assert run.returncode and message in output,(case,output)
            assert 'Fortran runtime error' not in output and 'SIGFPE' not in output,(case,output)
            guards.append(dict(case=case,passed=True))
        assert sha(binary)==digest
        evidence['category_guards']=dict(passed=True,checks=guards,binary_sha256=digest)
    assert archive_hash==sha(archive) and compiler_hash==sha(compiler)
    assert hashes=={str(p):sha(p) for p in files}
    result['verification_complete']=True;checkpoint()
    print(args.profile,len(programs),'native programs and signed CategoricalNB audits COMPLETE',flush=True)


if __name__=='__main__':main()
