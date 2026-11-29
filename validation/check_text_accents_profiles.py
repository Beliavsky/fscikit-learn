"""Checked and scoped O3 accent-stripping audits with frozen source/backend evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from unicode_text_sources import sources as unicode_sources

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_accent_tables','sklearn_text_accents','sklearn_hashing_text','sklearn_feature_extraction_text','sklearn']
PROGRAMS=['test_text_accents','test_unicode_text','test_hashing_vectorizer','test_text_csr','test_text_fixed']
DRIVERS=['unicode_text_properties_driver','reference_hashing_vectorizer_driver','reference_text_csr_driver','unicode_text_invalid_driver','reference_tfidf_csr_driver','text_csr_invalid_driver','text_csr_memory_probe','text_accents_driver','text_accents_invalid_driver']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_unicode_tables.f90','src/sklearn_unicode_text.f90','src/sklearn_common.f90','src/sklearn_sparse.f90','src/sklearn_ieee_math.f90','src/sklearn_hashing_text.f90','src/sklearn_feature_extraction.f90','src/sklearn_label_encoding.f90','src/sklearn_numpy_ordering.f90',
        'example/unicode_text_example.f90','validation/compare_text_csr.py','validation/compare_tfidf_csr.py','validation/compare_unicode_text.py','validation/compare_hashing_vectorizer.py','validation/check_unicode_text_properties.py','validation/check_unicode_text_invalid.py','validation/unicode_text_sources.py','validation/unicode_text_sources.json','validation/generate_unicode_text.py',
        'validation/check_text_csr_invalid.py','validation/check_text_csr_memory.py',
        'validation/check_text_accents_profiles.py','validation/check_text_accents.py','validation/check_text_accents_invalid.py','validation/generate_text_accents.py','validation/check_minibatch_sparse_memory.py',
        'LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','LICENSES/x86-simd-sort-BSD','LICENSES/Microsoft-STL-Apache-LLVM.txt','LICENSES/Microsoft-STL-NOTICE.txt','LICENSES/Unicode-15.1-LICENSE.txt','LICENSES/Python-3.13.3-LICENSE','LICENSES/CPython-unicode-NOTICE.txt']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy,scipy,scipy.sparse._sparsetools,numpy._core._multiarray_umath,sklearn.utils.sparsefuncs_fast
    source=Path(sklearn.__file__).parent
    primary={p:sha(source/p) for p in ['feature_extraction/text.py','feature_extraction/_stop_words.py','preprocessing/_label.py','utils/_encode.py']}
    supporting=unicode_sources()
    subprocess.run([sys.executable,str(ROOT/'validation/generate_unicode_text.py'),'--check'],check=True)
    subprocess.run([sys.executable,str(ROOT/'validation/generate_text_accents.py'),'--check'],check=True)
    for path in [Path(scipy.__file__).parent/'sparse/_base.py',Path(scipy.__file__).parent/'sparse/_compressed.py',
            Path(numpy.__file__).parent/'_core/numeric.py']:supporting[str(path)]=sha(path)
    runtime_paths=[Path(m.__file__) for m in [scipy.sparse._sparsetools,numpy._core._multiarray_umath,sklearn.utils.sparsefuncs_fast]]
    runtime_paths.append(Path(unicodedata.__file__))
    runtime_paths+=list((Path(numpy.__file__).parent.parent/'numpy.libs').glob('*.dll'))
    python_dll=Path(sys.base_prefix)/'python313.dll'
    if python_dll.exists():runtime_paths.append(python_dll)
    runtimes={str(p.resolve()):sha(p) for p in runtime_paths}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=primary,supporting_sources_sha256=supporting,runtime_sha256=runtimes,
        compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),python_sha256=sha(sys.executable),
        sklearn=sklearn.__version__,numpy=numpy.__version__,scipy=scipy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='text-accents-',dir=args.report.parent) as folder:
        work=Path(folder);archive=work/'checked.a';shutil.copyfile(args.archive,archive);assert sha(archive)==digest
        flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
        harness=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
        def link(src,dest):
            subprocess.run([str(args.compiler),*harness,*flags,str(src),*map(str,reversed(objects)),str(archive),
                '-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(dest)],check=True)
        if args.profile=='optimized':
            for name in MODULES:
                obj=work/(name+'.o')
                subprocess.run([str(args.compiler),'-O3','-funroll-loops',*flags,'-c',str(ROOT/'src'/(name+'.f90')),'-o',str(obj)],check=True)
                objects.append(obj)
            result['optimized_objects_sha256']={p.name:sha(p) for p in objects}
            for name in PROGRAMS+DRIVERS:link(ROOT/('test' if name in PROGRAMS else 'app')/(name+'.f90'),work/(name+'.exe'))
        def exe(name):return work/(name+'.exe') if args.profile=='optimized' else args.binaries/('test' if name in PROGRAMS else 'app')/(name+'.exe')
        for name in PROGRAMS:
            binary=exe(name);before=sha(binary);run=subprocess.run([str(binary)],cwd=work,capture_output=True,text=True)
            assert run.returncode==0,(name,run.stdout,run.stderr);assert sha(binary)==before
            result['native'].append(dict(program=name,passed=True,sha256=before));print(name,'PASS',flush=True)
        probe=work/'facade_probe.f90'
        probe.write_text((ROOT/'test/test_text_accents.f90').read_text().replace(
            'use sklearn_feature_extraction_text,only:','use sklearn,only:'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        link(ROOT/'example/unicode_text_example.f90',work/'example.exe')
        subprocess.run([str(work/'example.exe')],cwd=work,check=True);result['example_verified']=True
        jobs=[('properties','check_unicode_text_properties.py',DRIVERS[0]),
              ('hashing','compare_hashing_vectorizer.py',DRIVERS[1]),
              ('text','compare_text_csr.py',DRIVERS[2]),('invalid','check_unicode_text_invalid.py',DRIVERS[3]),
              ('tfidf','compare_tfidf_csr.py',DRIVERS[4]),('legacy_invalid','check_text_csr_invalid.py',DRIVERS[5]),
              ('memory','check_text_csr_memory.py',DRIVERS[6]),
              ('accents','check_text_accents.py',DRIVERS[7]),('accent_invalid','check_text_accents_invalid.py',DRIVERS[8])]
        report=args.report.with_name(args.report.stem+'_unicode.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_unicode_text.py'),
            '--hash-executable',str(exe(DRIVERS[1])),'--text-executable',str(exe(DRIVERS[2])),
            '--report',str(report),'--profile',args.profile,'--accent-suite'],check=True)
        result['comparisons']['unicode']=dict(report=str(report),sha256=sha(report));checkpoint()
        for key,script,driver in jobs:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key in ['properties','hashing','text','tfidf','accents']:cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in primary.items())
    assert all(sha(p)==v for p,v in supporting.items()) and all(sha(p)==v for p,v in runtimes.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'text accent audits COMPLETE',flush=True)

if __name__=='__main__':main()
