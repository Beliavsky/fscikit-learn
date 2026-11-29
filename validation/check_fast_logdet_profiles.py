"""Checked and scoped optimized fast_logdet audits with frozen numerical evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from fast_logdet_sources import sources as factor_sources

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_logdet_core','sklearn_determinant','sklearn_extmath','sklearn']
PROGRAMS=['test_fast_logdet','test_stable_cumsum','test_numeric_extmath','test_weighted_mode','test_safe_sparse_dot']
DRIVERS=['reference_fast_logdet_driver','fast_logdet_memory_probe']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_common.f90','src/sklearn_sparse.f90','src/sklearn_boosting_loss.f90','src/sklearn_ieee_math.f90',
        'src/sklearn_cumulative.f90','src/sklearn_numeric_extmath.f90','src/sklearn_sparse_dot.f90','src/sklearn_label_encoding.f90',
        'validation/compare_fast_logdet.py','validation/check_fast_logdet_memory.py','validation/check_fast_logdet_profiles.py',
        'validation/fast_logdet_sources.py','validation/fast_logdet_sources.json','validation/check_minibatch_sparse_memory.py','example/fast_logdet_example.f90',
        'LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','LICENSES/numpy-COPYING','LICENSES/OpenBLAS-level3-BSD','LICENSES/OpenBLAS-LICENSE','LICENSES/Python-3.13.3-LICENSE']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy,numpy._core._multiarray_umath,numpy.linalg._umath_linalg,fractions,decimal,_decimal
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['utils/extmath.py']}
    support=[Path(numpy.__file__).parent/'linalg/_linalg.py',Path(fractions.__file__),Path(decimal.__file__)]
    supporting=factor_sources();supporting.update({str(p.resolve()):sha(p) for p in support})
    runtime=[Path(numpy._core._multiarray_umath.__file__),Path(numpy.linalg._umath_linalg.__file__),Path(_decimal.__file__)]
    runtime+=list((Path(numpy.__file__).parent.parent/'numpy.libs').glob('*.dll'))
    runtime.append(Path(sys.base_prefix)/'python313.dll');runtimes={str(p.resolve()):sha(p) for p in runtime}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,supporting_sources_sha256=supporting,runtime_sha256=runtimes,
        compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),python_sha256=sha(sys.executable),
        sklearn=sklearn.__version__,numpy=numpy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='fast-logdet-',dir=args.report.parent) as folder:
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
        probe.write_text((ROOT/'test/test_fast_logdet.f90').read_text().replace(
            'use sklearn_determinant,only:','use sklearn,only:'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        link(ROOT/'example/fast_logdet_example.f90',work/'example.exe')
        subprocess.run([str(work/'example.exe')],cwd=work,check=True);result['example_verified']=True
        for key,script,driver in [('numeric','compare_fast_logdet.py',DRIVERS[0]),('memory','check_fast_logdet_memory.py',DRIVERS[1])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key=='numeric':cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in sources.items())
    assert all(sha(p)==v for p,v in supporting.items()) and all(sha(p)==v for p,v in runtimes.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'fast_logdet audits COMPLETE',flush=True)

if __name__=='__main__':main()
