"""Checked and scoped optimized GroupKFold audits with frozen inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_numpy_ordering','sklearn_model_selection','sklearn']
PROGRAMS=['test_group_kfold_shuffle','test_group_splitters','test_stratified_group','test_resampling']
DRIVERS=['reference_group_kfold_driver','group_kfold_invalid_driver','reference_resampling_driver','reference_stratified_group_driver']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_common.f90','src/sklearn_resampling.f90','src/sklearn_legacy_rng.f90','src/sklearn_boosting_loss.f90','src/sklearn_ieee_math.f90',
        'validation/compare_group_kfold.py','validation/check_group_kfold_invalid.py',
        'validation/check_group_kfold_profiles.py','LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','LICENSES/Apache-2.0.txt','validation/compare_resampling.py']
    paths+=['src/sklearn_group_stratification.f90','validation/compare_stratified_group.py',
        'LICENSES/x86-simd-sort-BSD','LICENSES/numpy-COPYING',
        'LICENSES/Microsoft-STL-Apache-LLVM.txt','LICENSES/Microsoft-STL-NOTICE.txt']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['model_selection/_split.py']}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
        python_sha256=sha(sys.executable),sklearn=sklearn.__version__,numpy=numpy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    from numpy._core import _multiarray_umath as runtime
    result['numpy_runtime']=dict(binary=runtime.__file__,sha256=sha(runtime.__file__),cpu_features=runtime.__cpu_features__)
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='group-kfold-',dir=args.report.parent) as folder:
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
        probe.write_text((ROOT/'test/test_group_kfold_shuffle.f90').read_text().replace(
            'use sklearn_model_selection,only:group_kfold,index_split',
            'use sklearn,only:group_kfold,index_split'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        for key,script,driver in [('groups','compare_group_kfold.py',DRIVERS[0]),('invalid','check_group_kfold_invalid.py',DRIVERS[1]),('stratified','compare_stratified_group.py',DRIVERS[3])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key in ['groups','stratified']:cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
        legacy=work/'retained';legacy.mkdir()
        subprocess.run([sys.executable,str(ROOT/'validation/compare_resampling.py'),'--executable',str(exe(DRIVERS[2])),
            '--results-dir',str(legacy)],check=True)
        report=args.report.with_name(args.report.stem+'_retained.json');shutil.copyfile(legacy/'resampling.json',report)
        result['comparisons']['retained']=dict(report=str(report),sha256=sha(report))
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in sources.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    assert sha(runtime.__file__)==result['numpy_runtime']['sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'GroupKFold audits COMPLETE',flush=True)

if __name__=='__main__':main()
