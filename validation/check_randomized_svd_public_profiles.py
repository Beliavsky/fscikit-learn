"""Checked and scoped optimized public randomized SVD audits with frozen inputs."""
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
MODULES=['sklearn_randomized_svd_core','sklearn_randomized_range','sklearn_randomized_svd','sklearn_extmath','sklearn']
PROGRAMS=['test_randomized_svd_public','test_randomized_range','test_pca_solvers','test_factor_options']
DRIVERS=['reference_randomized_svd_public_driver','randomized_svd_public_invalid_driver','reference_randomized_range_driver','reference_pca_solvers_driver','randomized_svd_public_sparse_memory_probe']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_common.f90','src/sklearn_feature_extraction.f90','src/sklearn_label_encoding.f90','src/sklearn_boosting_loss.f90','src/sklearn_ieee_math.f90',
        'validation/compare_randomized_range.py','validation/compare_randomized_svd_public.py','validation/check_randomized_svd_public_invalid.py',
        'validation/check_randomized_svd_public_profiles.py','LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','validation/compare_range_svd_retained.py','src/sklearn_sparse.f90','src/sklearn_legacy_rng.f90','validation/check_randomized_svd_public_memory.py','validation/check_minibatch_sparse_memory.py','example/randomized_svd_example.f90']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy,scipy.linalg._flapack,numpy._core._multiarray_umath,numpy.random.mtrand
    runtimes={str(Path(m.__file__).resolve()):sha(m.__file__) for m in [scipy.linalg._flapack,numpy._core._multiarray_umath,numpy.random.mtrand]}
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['utils/extmath.py','preprocessing/_label.py','utils/_encode.py','utils/validation.py']}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,runtime_sha256=runtimes,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
        python_sha256=sha(sys.executable),sklearn=sklearn.__version__,numpy=numpy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='randomized-svd-public-',dir=args.report.parent) as folder:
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
        probe.write_text((ROOT/'test/test_randomized_svd_public.f90').read_text().replace(
            'use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result',
            'use sklearn,only:randomized_svd,randomized_svd_result'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        link(ROOT/'example/randomized_svd_example.f90',work/'example.exe')
        subprocess.run([str(work/'example.exe')],cwd=work,check=True)
        result['example_verified']=True
        for key,script,driver in [('svd','compare_randomized_svd_public.py',DRIVERS[0]),('invalid','check_randomized_svd_public_invalid.py',DRIVERS[1]),('ranges','compare_randomized_range.py',DRIVERS[2]),('retained','compare_range_svd_retained.py',DRIVERS[3]),('memory','check_randomized_svd_public_memory.py',DRIVERS[4])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key in ['svd','ranges','retained']:cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in sources.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    assert all(sha(p)==v for p,v in runtimes.items())
    result['verification_complete']=True;checkpoint();print(args.profile,'public randomized SVD audits COMPLETE',flush=True)

if __name__=='__main__':main()
