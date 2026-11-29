"""Checked/scoped optimized load_files audits, filesystem C checks and integration."""
import argparse
import encodings
import encodings.aliases
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_file_datasets','sklearn_datasets','sklearn']
PROGRAMS=['test_text','test_hashing_vectorizer','test_feature_mapping','test_toy_datasets','test_svmlight']
FACADE='''program facade_probe
use sklearn,only:load_files,file_dataset,feature_string
use sklearn_datasets,only:alias=>load_files
implicit none
type(file_dataset)::data,copy
data=load_files('.',categories=[feature_string('__absent_fixture_category__')],load_content=.false.)
copy=alias('.',categories=[feature_string('__absent_fixture_category__')])
if(size(data%target)/=0.or.allocated(data%data))error stop 'load_files facade'
if(size(copy%target)/=0.or..not.allocated(copy%data))error stop 'load_files content facade'
end program
'''

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','c-compiler','shim','report']:
        ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','c_compiler','shim','report']:
        setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    paths=[f'src/{name}.f90' for name in MODULES]+[f'test/{name}.f90' for name in PROGRAMS]
    paths += ['src/sklearn_file_access.c','src/sklearn_feature_extraction.f90','src/sklearn_hashing_text.f90',
        'src/sklearn_legacy_rng.f90','src/sklearn_common.f90','app/reference_load_files_driver.f90',
        'validation/compare_load_files.py','validation/check_load_files_profiles.py',
        'validation/compare_load_files_unicode.py','validation/check_load_files_unicode_profiles.py',
        'THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING','LICENSES/cpython-LICENSE.txt']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['datasets/_base.py','feature_extraction/text.py','utils/_param_validation.py']}
    codec_modules=['encodings','encodings.aliases','encodings.cp1252','encodings.utf_16',
        'encodings.utf_16_le','encodings.utf_16_be','encodings.utf_32','encodings.utf_32_le','encodings.utf_32_be']
    extended_sources={name:sha(importlib.import_module(name).__file__) for name in codec_modules}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,compiler_sha256=sha(args.compiler),c_compiler_sha256=sha(args.c_compiler),
        extended_codec_source_sha256=extended_sources,python_sha256=sha(sys.executable),python_version=sys.version,shim_sha256=sha(args.shim),
        codec_source_sha256={'encodings/__init__.py':sha(encodings.__file__),
                             'encodings/aliases.py':sha(encodings.aliases.__file__)},
        optimized_scope=MODULES+['sklearn_file_access.c'] if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    subprocess.run([str(args.c_compiler),'-std=c99','-Wall','-Wextra','-Werror','-fsyntax-only',
        str(ROOT/'src/sklearn_file_access.c')],check=True);result['c_strict_warnings_verified']=True
    with tempfile.TemporaryDirectory(prefix='load-files-',dir=args.report.parent) as folder:
        work=Path(folder);frozen=work/'checked.a';shutil.copyfile(args.archive,frozen)
        assert sha(frozen)==digest==sha(args.archive)
        objects=[];flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
        harness=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
        def link(source,binary):
            subprocess.run([str(args.compiler),*harness,*flags,str(source),*map(str,reversed(objects)),
                str(frozen),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        if args.profile=='optimized':
            obj=work/'sklearn_file_access.o'
            subprocess.run([str(args.c_compiler),'-O3','-std=c99','-Wall','-Wextra','-Werror','-c',
                str(ROOT/'src/sklearn_file_access.c'),'-o',str(obj)],check=True);objects.append(obj)
            for module in MODULES:
                obj=work/(module+'.o')
                subprocess.run([str(args.compiler),'-O3','-funroll-loops',*flags,'-c',
                    str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
            result['optimized_objects_sha256']={p.name:sha(p) for p in objects}
            for program in PROGRAMS:link(ROOT/'test'/(program+'.f90'),work/(program+'.exe'))
            link(ROOT/'app/reference_load_files_driver.f90',work/'reference_load_files_driver.exe')
        probe=work/'facade_probe.f90';probe.write_text(FACADE);link(probe,work/'facade_probe.exe')
        subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True);result['facade_verified']=True
        def executable(program,folder):return work/(program+'.exe') if args.profile=='optimized' else args.binaries/folder/(program+'.exe')
        def native(program):
            binary=executable(program,'test');before=sha(binary)
            run=subprocess.run([str(binary)],cwd=work,capture_output=True,text=True)
            assert run.returncode==0,(program,run.stdout[-1000:],run.stderr[-3000:])
            assert sha(binary)==before;print(program,'PASS',flush=True)
            return dict(program=program,binary_sha256=before,passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:result['native']=list(pool.map(native,PROGRAMS))
        checkpoint()
        for key,script in [('unicode','compare_load_files_unicode.py'),('retained','compare_load_files.py')]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',
                str(executable('reference_load_files_driver','app')),'--profile',args.profile,'--report',str(report)],check=True)
            result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest
    assert all(sha(ROOT/p)==value for p,value in inputs.items())
    assert all(sha(source/p)==value for p,value in sources.items())
    assert all(sha(importlib.import_module(name).__file__)==value for name,value in extended_sources.items())
    result['verification_complete']=True;checkpoint()
    print(args.profile,'extended and retained load_files audits COMPLETE',flush=True)

if __name__=='__main__':main()
