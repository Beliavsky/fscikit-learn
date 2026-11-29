"""Checked and scoped O3 sparse-dot audits with frozen source/backend evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from safe_sparse_dot_sources import sources as pinned_sources

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_sparse_dot','sklearn_extmath','sklearn']
PROGRAMS=['test_safe_sparse_dot','test_randomized_range','test_weighted_mode','test_neighbor_classification_outputs']
DRIVERS=['reference_safe_sparse_dot_driver','safe_sparse_dot_invalid_driver','safe_sparse_dot_memory_probe']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_common.f90','src/sklearn_sparse.f90','src/sklearn_ieee_math.f90',
        'example/safe_sparse_dot_example.f90','validation/compare_safe_sparse_dot.py',
        'validation/check_safe_sparse_dot_invalid.py','validation/check_safe_sparse_dot_memory.py',
        'validation/check_safe_sparse_dot_profiles.py','validation/check_minibatch_sparse_memory.py',
        'validation/safe_sparse_dot_sources.py','validation/safe_sparse_dot_scipy_sources.json',
        'LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','LICENSES/scipy-sparsetools-BSD']
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy,scipy,scipy.sparse._sparsetools,numpy._core._multiarray_umath
    assert scipy.__version__==json.loads((ROOT/'validation/safe_sparse_dot_scipy_sources.json').read_text())['scipy']
    source=Path(sklearn.__file__).parent
    primary={'utils/extmath.py':sha(source/'utils/extmath.py')}
    supporting=pinned_sources()
    for path in [Path(scipy.__file__).parent/'sparse/_base.py',Path(scipy.__file__).parent/'sparse/_compressed.py',
            Path(numpy.__file__).parent/'_core/numeric.py']:supporting[str(path)]=sha(path)
    runtime_paths=[Path(m.__file__) for m in [scipy.sparse._sparsetools,numpy._core._multiarray_umath]]
    runtime_paths+=list((Path(numpy.__file__).parent.parent/'numpy.libs').glob('*.dll'))
    runtimes={str(p.resolve()):sha(p) for p in runtime_paths}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=primary,supporting_sources_sha256=supporting,runtime_sha256=runtimes,
        compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),python_sha256=sha(sys.executable),
        sklearn=sklearn.__version__,numpy=numpy.__version__,scipy=scipy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='safe-sparse-dot-',dir=args.report.parent) as folder:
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
        probe.write_text((ROOT/'test/test_safe_sparse_dot.f90').read_text().replace(
            'use sklearn_sparse_dot,only:safe_sparse_dot','use sklearn,only:safe_sparse_dot'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        link(ROOT/'example/safe_sparse_dot_example.f90',work/'example.exe')
        subprocess.run([str(work/'example.exe')],cwd=work,check=True);result['example_verified']=True
        for key,script,driver in [('dot','compare_safe_sparse_dot.py',DRIVERS[0]),
                ('invalid','check_safe_sparse_dot_invalid.py',DRIVERS[1]),('memory','check_safe_sparse_dot_memory.py',DRIVERS[2])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key=='dot':cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in primary.items())
    assert all(sha(p)==v for p,v in supporting.items()) and all(sha(p)==v for p,v in runtimes.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'safe_sparse_dot audits COMPLETE',flush=True)

if __name__=='__main__':main()
