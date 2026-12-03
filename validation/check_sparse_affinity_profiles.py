"""Frozen checked/O3 sparse affinity integration against immutable package dependencies."""
import argparse,ast,hashlib,importlib,json,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_cluster','sklearn']
PROGRAMS=['test_birch', 'test_sparse_birch', 'test_cluster_decomposition', 'test_cluster_functions', 'test_affinity_propagation', 'test_feature_agglomeration', 'test_mean_shift_seeding', 'test_modes_spectral', 'test_spectral_controls', 'test_spectral_sparse', 'test_spectral_qr', 'test_spectral_discretize', 'test_spectral_function', 'test_weighted_kmeans', 'test_elkan_kmeans', 'test_bisecting_kmeans', 'test_sparse_bisecting_kmeans', 'test_minibatch_kmeans', 'test_sparse_minibatch_kmeans', 'test_dbscan', 'test_optics', 'test_optics_graph', 'test_sparse_optics', 'test_optics_core_chunks', 'test_sparse_affinity']
DRIVERS=['reference_affinity_propagation_driver','reference_sparse_affinity_driver']
SCRIPTS=['check_sparse_affinity_profiles.py','audit_sparse_affinity.py','compare_sparse_affinity.py','compare_affinity_propagation.py','compare_affinity_noise.py','check_sparse_affinity_invalid.py','check_sparse_affinity_memory.py','check_affinity_profiles.py']
from check_affinity_profiles import ACTIONS


def helper_inputs(paths):
    pending=list(paths);seen=set(paths)
    while pending:
        name=pending.pop()
        if not name.endswith('.py'):continue
        for node in ast.walk(ast.parse((ROOT/name).read_text())):
            modules=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names] if isinstance(node,ast.Import) else []
            for module in modules:
                if not module:continue
                local=ROOT/'validation'/(module.split('.')[0]+'.py')
                if local.is_file():
                    p=str(local.relative_to(ROOT))
                    if p not in seen:seen.add(p);pending.append(p)
    return sorted(seen)

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1');os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ['PATH']
    sources={}
    for name in ['sklearn.cluster._affinity_propagation','sklearn.metrics.pairwise','sklearn.neighbors._base','sklearn.metrics._pairwise_distances_reduction._argkmin','numpy._core._multiarray_umath','numpy.random.mtrand','numpy.random._mt19937','scipy.sparse._csr','scipy.sparse._compressed','scipy.sparse._sparsetools']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    from threadpoolctl import threadpool_info
    for info in threadpool_info():sources[info['filepath']]=sha(info['filepath'])
    paths=[str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn*.f90')]
    paths+=['test/'+n+'.f90' for n in PROGRAMS]+['app/'+n+'.f90' for n in DRIVERS]
    paths+=['validation/'+n for n in SCRIPTS]+['example/sparse_affinity.f90','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING','LICENSES/scipy-COPYING','LICENSES/numpy-COPYING','LICENSES/OpenBLAS-LICENSE','LICENSES/OpenBLAS-small-kernel-BSD']
    inputs={p:sha(ROOT/p) for p in helper_inputs(paths)};deps={str(p):sha(p) for p in args.objects.glob('*.mod')};archive_digest=sha(args.archive)
    result=dict(verification_complete=False,profile=args.profile,scope=MODULES,native=[],comparisons={},inputs_sha256=inputs,source_sha256=sources,dependency_modules_sha256=deps,archive_sha256=archive_digest,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim))
    def save():args.report.write_text(json.dumps(result,indent=2)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='sparse-affinity-',dir=args.report.parent) as folder:
        work=Path(folder);flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)];checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
        for module in MODULES:
            obj=work/(module+'.o');subprocess.run([str(args.compiler),*(['-O3','-funroll-loops'] if args.profile=='optimized' else checked),*flags,'-c',str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
        result['objects_sha256']={p.name:sha(p) for p in objects};save()
        def link(source,binary):subprocess.run([str(args.compiler),*checked,*flags,str(source),*map(str,reversed(objects)),str(args.archive),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        for folder,names in [('test',PROGRAMS),('app',DRIVERS),('example',['sparse_affinity'])]:
            for name in names:link(ROOT/folder/(name+'.f90'),work/(name+'.exe'))
        facade=work/'facade.f90';facade.write_text((ROOT/'test/test_sparse_affinity.f90').read_text().replace('use sklearn_cluster,only:affinity_propagation','use sklearn,only:affinity_propagation',1));link(facade,work/'facade.exe')
        subprocess.run([str(work/'facade.exe')],check=True);result['facade_verified']=True
        for name in PROGRAMS:
            binary=work/(name+'.exe');digest=sha(binary);run=subprocess.run([str(binary)],text=True,capture_output=True)
            assert run.returncode==0,(name,run.stdout,run.stderr);assert sha(binary)==digest
            result['native'].append(dict(program=name,passed=True,binary_sha256=digest));print(name,'PASS',flush=True)
        example=work/'sparse_affinity.exe';run=subprocess.run([str(example)],text=True,capture_output=True,check=True)
        for label,want in [('Labels',[0,0,0,1,1,1]),('Sparse exemplars',[2])]:
            line=next(l for l in run.stdout.splitlines() if l.strip().startswith(label+':'));assert list(map(float,line.split(':',1)[1].split()))==want
        result['example_verified']=True;result['example_sha256']=sha(example);save()
        for action in ACTIONS:
            guard=subprocess.run([str(work/'test_affinity_propagation.exe'),action],capture_output=True,text=True)
            out=guard.stdout+guard.stderr
            assert guard.returncode and 'fscikit-learn:' in out and 'unexpectedly accepted' not in out,(action,out)
            assert not any(t in out for t in ['SIGFPE','SIGSEGV','Fortran runtime error']),(action,out)
        result['legacy_guards']=len(ACTIONS);save()
        suites=[('sparse','compare_sparse_affinity.py','reference_sparse_affinity_driver',[]),('dense','compare_affinity_propagation.py','reference_affinity_propagation_driver',[]),('noise','compare_affinity_noise.py','reference_affinity_propagation_driver',[]),('invalid','check_sparse_affinity_invalid.py','test_sparse_affinity',[]),('memory','check_sparse_affinity_memory.py','test_sparse_affinity',[])]
        for key,script,binary,extra in suites:
            report=args.report.with_name(args.report.stem+'_'+key+'.json');exe=work/(binary+'.exe');digest=sha(exe)
            subprocess.run([sys.executable,str(ROOT/'validation'/script),('--exe' if key in ['dense','noise'] else '--executable'),str(exe),'--report',str(report),*extra],check=True)
            assert sha(exe)==digest;result['comparisons'][key]=dict(report=str(report),sha256=sha(report),executable_sha256=digest);save()
    assert sha(args.archive)==archive_digest
    assert all(sha(ROOT/p)==d for p,d in inputs.items()) and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in deps.items())
    result['verification_complete']=True;save();print(args.profile,'CSR AffinityPropagation integration COMPLETE',flush=True)
if __name__=='__main__':main()
