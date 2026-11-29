"""Checked and scoped optimized typed CSR counts and reference dot audits with frozen numerical evidence."""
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
MODULES=['sklearn_count_dot','sklearn_sparse_counts','sklearn']
PROGRAMS=['test_count_nonzero','test_sparse_operations','test_sparse_moments','test_standard_streaming','test_standard_integration','test_nonnegative','test_safe_square','test_numeric_extmath']
DRIVERS=['reference_count_nonzero_driver','count_nonzero_memory_probe']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    paths=['src/'+p+'.f90' for p in MODULES]+['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    paths+=['src/sklearn_common.f90','src/sklearn_sparse_operations.f90','src/sklearn_sparse_moments.f90','src/sklearn_libsvm_sparse.f90','src/sklearn_stateless_preprocessing.f90','src/sklearn_safe_square.f90','src/sklearn_standard_scaling.f90','src/sklearn_nonnegative.f90','src/sklearn_sparse.f90','src/sklearn_boosting_loss.f90','src/sklearn_ieee_math.f90',
        'src/sklearn_numpy_ordering.f90','src/sklearn_numeric_extmath.f90','src/sklearn_cumulative.f90','src/sklearn_sparse_dot.f90','src/sklearn_label_encoding.f90',
        'validation/compare_count_nonzero.py','validation/check_count_nonzero_memory.py','validation/check_count_nonzero_profiles.py',
        'validation/count_nonzero_sources.py','validation/count_nonzero_sources.json','validation/check_minibatch_sparse_memory.py','example/count_nonzero_example.f90',
        'LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING','LICENSES/scipy-COPYING','LICENSES/scipy-sparsetools-BSD','LICENSES/OpenBLAS-count-dot-BSD']
    from count_nonzero_sources import sources as pinned_sources
    upstream=pinned_sources()
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn,numpy,numpy._core._multiarray_umath,scipy,scipy.sparse._sparsetools,sklearn.utils.sparsefuncs_fast
    from threadpoolctl import threadpool_info
    pools=threadpool_info()
    numpy_pool=next(p for p in pools if str(Path(numpy.__file__).parent.parent/'numpy.libs') in p['filepath'])
    assert numpy_pool['version']=='0.3.29' and numpy_pool['architecture']=='SkylakeX'
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['utils/sparsefuncs.py']}
    support=[Path(numpy.__file__).parent/'_core/numeric.py',Path(numpy.__file__).parent/'_core/multiarray.py',
        source/'utils/validation.py',Path(numpy.__file__).parent/'_core/fromnumeric.py',
        Path(numpy.__file__).parent/'_core/_methods.py']+[(Path(scipy.__file__).parent/'sparse'/name) for name in ['_base.py','_data.py','_compressed.py','_csr.py','_csc.py','_coo.py','_sputils.py']]
    supporting={str(p.resolve()):sha(p) for p in support}
    runtime=[Path(numpy._core._multiarray_umath.__file__),Path(scipy.sparse._sparsetools.__file__),Path(sklearn.utils.sparsefuncs_fast.__file__)]
    runtime+=list((Path(numpy.__file__).parent.parent/'numpy.libs').glob('*.dll'))
    runtime+=list((source.parent/'scikit_learn.libs').glob('*.dll'))
    runtime+=list((source.parent/'sklearn.libs').glob('*.dll'))
    runtime.extend(Path(p['filepath']) for p in pools)
    runtime.append(Path(sys.base_prefix)/'python313.dll');runtimes={str(p.resolve()):sha(p) for p in runtime}
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,supporting_sources_sha256=supporting,runtime_sha256=runtimes,
        upstream_sources_sha256=upstream,reference_threadpools=pools,
        compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),python_sha256=sha(sys.executable),
        sklearn=sklearn.__version__,numpy=numpy.__version__,scipy=scipy.__version__,
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='count_nonzero-',dir=args.report.parent) as folder:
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
        unit_text=(ROOT/'test/test_count_nonzero.f90').read_text()
        assert 'use sklearn_sparse_counts,only:' in unit_text
        probe.write_text(unit_text.replace('use sklearn_sparse_counts,only:','use sklearn,only:'))
        link(probe,work/'facade_probe.exe');subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True)
        result['facade_verified']=True
        link(ROOT/'example/count_nonzero_example.f90',work/'example.exe')
        subprocess.run([str(work/'example.exe')],cwd=work,check=True);result['example_verified']=True
        for key,script,driver in [('numeric','compare_count_nonzero.py',DRIVERS[0]),('memory','check_count_nonzero_memory.py',DRIVERS[1])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            cmd=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key=='numeric':cmd+=['--profile',args.profile]
            subprocess.run(cmd,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest and all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in sources.items())
    assert all(sha(p)==v for p,v in upstream.items())
    assert all(sha(p)==v for p,v in supporting.items()) and all(sha(p)==v for p,v in runtimes.items())
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'count_nonzero audits COMPLETE',flush=True)

if __name__=='__main__':main()
