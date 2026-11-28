"""Full checked and scoped-O3 discrete NB signed-weight and retained audits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir',type=Path,required=True)
    parser.add_argument('--profile',choices=['checked','optimized'],required=True)
    parser.add_argument('--all-native',action='store_true')
    parser.add_argument('--reference-cache',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    objects=args.build_dir/'gfortran.exe_F638FECF362AB298';binaries=args.build_dir/'gfortran.exe_E1FE13DB8881E18E'
    archive=objects/'fscikit-learn/libfscikit-learn.a';compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=Path(tempfile.gettempdir())/'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    selected=[root/'test'/p for p in ['test_bayes_neighbors.f90','test_discrete_stream.f90',
        'test_nb_sparse.f90','test_nb_smoothing.f90','test_bernoulli_options.f90','test_nb_signed.f90']]
    drivers=[root/'app'/p for p in ['reference_nb_signed_driver.f90','reference_discrete_stream_driver.f90',
        'reference_nb_sparse_driver.f90','reference_nb_smoothing_driver.f90',
        'reference_bernoulli_options_driver.f90','reference_bernoulli_options_invalid_driver.f90']]
    scripts=[root/'validation'/p for p in ['compare_nb_signed.py','check_nb_signed.py','compare_discrete_stream.py',
        'compare_nb_sparse.py','compare_nb_smoothing.py','compare_bernoulli_options.py',
        'check_bernoulli_options_invalid_inputs.py','compare_classifier_chains.py',
        'compare_gp_kernels.py','compare_function_transformer.py']]
    examples=[root/'example/signed_document_nb.f90']
    files=[Path(__file__),*selected,*drivers,*scripts,*examples,*[root/'src'/p for p in
        ['sklearn_naive_bayes.f90','sklearn_ieee_math.f90','sklearn_kernel_dispatch.f90','sklearn_subset_metrics.f90']]]
    hashes={str(p):sha(p) for p in files};archive_hash=sha(archive);cache_hash=sha(args.reference_cache)
    compiler_hash=sha(compiler)
    programs=sorted(p for p in (root/'test').glob('*.f90') if re.search(r'^\s*program\s',p.read_text(),re.I|re.M)) if args.all_native else selected
    evidence={}
    result=dict(profile=args.profile,native=[],examples=[],evidence=evidence,source_sha256=hashes,
        archive_sha256=archive_hash,compiler_sha256=compiler_hash,
        reference_cache=dict(path=str(args.reference_cache),sha256=cache_hash),
        project_strict_source_parity=False,verification_complete=False)
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='fsklearn-nb-signed-',dir=args.report.resolve().parent) as temporary:
        work=Path(temporary)
        if args.profile=='optimized':
            frozen=work/'checked.a';shutil.copyfile(archive,frozen);assert sha(frozen)==archive_hash==sha(archive)
            flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(objects)];module=work/'nb.o'
            subprocess.run([str(compiler),'-O3','-funroll-loops',*flags,'-c',str(root/'src/sklearn_naive_bayes.f90'),'-o',str(module)],check=True)
            evidence['optimized_object_sha256']=sha(module)
            for p in programs+drivers+examples:
                subprocess.run([str(compiler),'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',*flags,
                    str(p),str(module),str(frozen),'-static-libgfortran',str(shim),'-Wl,--wrap=setlocale',
                    '-o',str(work/(p.stem+'.exe'))],check=True)
        def executable(p):
            return work/(p.stem+'.exe') if args.profile=='optimized' else binaries/p.relative_to(root).with_suffix('.exe')
        def native(p):
            binary=executable(p);digest=sha(binary);run=subprocess.run([str(binary)],capture_output=True,text=True)
            assert sha(binary)==digest and run.returncode==0,(p,run.stdout[-1000:],run.stderr[-1500:])
            print(p.stem,'PASS',flush=True)
            return dict(program=p.stem,binary_sha256=digest,passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:outcomes=list(pool.map(native,programs))
        example_outcomes=[native(p) for p in examples]
        result.update(native=outcomes,examples=example_outcomes);checkpoint()
        legacy_profile='checked' if args.profile=='checked' else 'release'
        for key,script,program in [('signed','compare_nb_signed.py',drivers[0]),('guards_memory','check_nb_signed.py',selected[-1]),
                ('legacy_stream','compare_discrete_stream.py',drivers[1]),('legacy_sparse','compare_nb_sparse.py',drivers[2]),
                ('legacy_smoothing','compare_nb_smoothing.py',drivers[3]),('bernoulli','compare_bernoulli_options.py',drivers[4])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            command=[sys.executable,str(root/'validation'/script),'--executable',str(executable(program)),'--report',str(report)]
            if key.startswith('legacy_'):command+=['--profile',legacy_profile]
            if key=='bernoulli':command+=['--reference-cache',str(args.reference_cache),'--read-only-reference-cache']
            subprocess.run(command,check=True)
            data=json.loads(report.read_text());assert not data.get('gaps',[]) and data.get('passed',True)
            assert all(c['passed'] for c in data.get('checks',[])),key
            evidence[key]=dict(report=str(report),sha256=sha(report),script=str(root/'validation'/script))
            if key.startswith('legacy_'):
                invalid=report.with_name(report.stem+'_invalid.json');data=json.loads(invalid.read_text())
                assert all(c['passed'] for c in data['checks'])
                evidence[key+'_invalid']=dict(report=str(invalid),sha256=sha(invalid),script=str(root/'validation'/script))
            checkpoint()
        run=subprocess.run([sys.executable,str(root/'validation/check_bernoulli_options_invalid_inputs.py'),
            '--executable',str(executable(drivers[5]))],capture_output=True,text=True)
        assert run.returncode==0 and '20 Bernoulli option input guards passed' in run.stdout,(run.stdout,run.stderr)
        evidence['bernoulli_guards']=dict(passed=True,guards=20,binary_sha256=sha(executable(drivers[5])))
    assert archive_hash==sha(archive) and cache_hash==sha(args.reference_cache) and compiler_hash==sha(compiler)
    assert hashes=={str(p):sha(p) for p in files}
    result['verification_complete']=True;checkpoint()
    print(args.profile,len(outcomes),'native programs and discrete NB audits COMPLETE',flush=True)


if __name__=='__main__':main()
