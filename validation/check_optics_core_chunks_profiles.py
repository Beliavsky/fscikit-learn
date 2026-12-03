"""Frozen checked/O3 OPTICS integration against immutable package dependencies."""
import argparse,ast,hashlib,importlib,json,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_optics','sklearn_cluster','sklearn']
PROGRAMS=['test_birch', 'test_sparse_birch', 'test_cluster_decomposition', 'test_cluster_functions', 'test_affinity_propagation', 'test_feature_agglomeration', 'test_mean_shift_seeding', 'test_modes_spectral', 'test_spectral_controls', 'test_spectral_sparse', 'test_spectral_qr', 'test_spectral_discretize', 'test_spectral_function', 'test_weighted_kmeans', 'test_elkan_kmeans', 'test_bisecting_kmeans', 'test_sparse_bisecting_kmeans', 'test_minibatch_kmeans', 'test_sparse_minibatch_kmeans', 'test_dbscan', 'test_optics', 'test_optics_graph', 'test_sparse_optics', 'test_optics_core_chunks']
DRIVERS=['reference_sparse_optics_driver', 'reference_optics_driver', 'reference_optics_graph_driver', 'reference_optics_graph_invalid_driver', 'reference_optics_core_chunks_driver']
SCRIPTS=['check_optics_core_chunks_profiles.py', 'audit_optics_core_chunks.py', 'compare_sparse_optics.py', 'compare_optics.py', 'compare_optics_graph.py', 'check_optics_graph_invalid_inputs.py', 'check_sparse_optics_invalid.py', 'check_sparse_optics_memory.py', 'compare_optics_core_chunks.py', 'check_optics_core_chunk_invalid.py', 'check_optics_core_chunk_memory.py']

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
    for name in ['sklearn.cluster._optics','sklearn.utils._chunking','sklearn.neighbors._base','sklearn.metrics.pairwise','sklearn.metrics._pairwise_distances_reduction._argkmin','sklearn.metrics._pairwise_distances_reduction._radius_neighbors','sklearn.utils.sparsefuncs_fast','sklearn.metrics._dist_metrics','numpy._core._multiarray_umath','scipy.spatial.distance','scipy.spatial._distance_pybind','scipy.sparse._csr','scipy.sparse._compressed','scipy.sparse._sparsetools']:
        m=importlib.import_module(name);sources[m.__file__]=sha(m.__file__)
    paths=[str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn*.f90')]
    paths+=['test/'+n+'.f90' for n in PROGRAMS]+['app/'+n+'.f90' for n in DRIVERS]
    paths+=['validation/'+n for n in SCRIPTS]+['example/optics_core_chunks.f90','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING','LICENSES/scipy-COPYING','LICENSES/numpy-COPYING','LICENSES/OpenBLAS-LICENSE','LICENSES/OpenBLAS-small-kernel-BSD']
    inputs={p:sha(ROOT/p) for p in helper_inputs(paths)};deps={str(p):sha(p) for p in args.objects.glob('*.mod')};archive_digest=sha(args.archive)
    result=dict(verification_complete=False,profile=args.profile,scope=MODULES,native=[],comparisons={},inputs_sha256=inputs,source_sha256=sources,dependency_modules_sha256=deps,archive_sha256=archive_digest,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim))
    def save():args.report.write_text(json.dumps(result,indent=2)+'\n')
    save()
    with tempfile.TemporaryDirectory(prefix='optics-core-chunks-',dir=args.report.parent) as folder:
        work=Path(folder);flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)];checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
        for module in MODULES:
            obj=work/(module+'.o');subprocess.run([str(args.compiler),*(['-O3','-funroll-loops'] if args.profile=='optimized' else checked),*flags,'-c',str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
        result['objects_sha256']={p.name:sha(p) for p in objects};save()
        def link(source,binary):subprocess.run([str(args.compiler),*checked,*flags,str(source),*map(str,reversed(objects)),str(args.archive),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        for folder,names in [('test',PROGRAMS),('app',DRIVERS),('example',['optics_core_chunks'])]:
            for name in names:link(ROOT/folder/(name+'.f90'),work/(name+'.exe'))
        facade=work/'facade.f90';facade.write_text((ROOT/'test/test_optics_core_chunks.f90').read_text().replace('use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph','use sklearn,only:optics,optics_graph_result,compute_optics_graph',1));link(facade,work/'facade.exe')
        subprocess.run([str(work/'facade.exe')],check=True);result['facade_verified']=True
        for name in PROGRAMS:
            binary=work/(name+'.exe');digest=sha(binary);run=subprocess.run([str(binary)],text=True,capture_output=True)
            assert run.returncode==0,(name,run.stdout,run.stderr);assert sha(binary)==digest
            result['native'].append(dict(program=name,passed=True,binary_sha256=digest));print(name,'PASS',flush=True)
        example=work/'optics_core_chunks.exe';run=subprocess.run([str(example)],text=True,capture_output=True,check=True)
        for label,want in [('Labels',[0,0,0,1,1,1,-1]),('Core rows',[2]),('Core batches',[4])]:
            line=next(l for l in run.stdout.splitlines() if l.strip().startswith(label+':'));assert list(map(float,line.split(':',1)[1].split()))==want
        result['example_verified']=True;result['example_sha256']=sha(example);save()
        guard=subprocess.run([sys.executable,str(ROOT/'validation/check_optics_graph_invalid_inputs.py'),'--executable',str(work/'reference_optics_graph_invalid_driver.exe')],capture_output=True,text=True)
        assert guard.returncode==0,(guard.stdout,guard.stderr);result['legacy_guards']=16;save()
        suites=[('chunks','compare_optics_core_chunks.py','reference_optics_core_chunks_driver',[]),('budget_invalid','check_optics_core_chunk_invalid.py','test_optics_core_chunks',[]),('core_memory','check_optics_core_chunk_memory.py','test_optics_core_chunks',[]),('sparse','compare_sparse_optics.py','reference_sparse_optics_driver',[]),('dense','compare_optics.py','reference_optics_driver',['--results-dir',str(work/'dense')]),('graph','compare_optics_graph.py','reference_optics_graph_driver',['--allow-rounding-certificates']),('invalid','check_sparse_optics_invalid.py','test_sparse_optics',[]),('memory','check_sparse_optics_memory.py','test_sparse_optics',[])]
        for key,script,binary,extra in suites:
            report=args.report.with_name(args.report.stem+'_'+key+'.json');exe=work/(binary+'.exe');digest=sha(exe)
            subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(exe),'--report',str(report),*extra],check=True)
            assert sha(exe)==digest;result['comparisons'][key]=dict(report=str(report),sha256=sha(report),executable_sha256=digest);save()
    assert sha(args.archive)==archive_digest
    assert all(sha(ROOT/p)==d for p,d in inputs.items()) and all(sha(p)==d for p,d in sources.items()) and all(sha(p)==d for p,d in deps.items())
    result['verification_complete']=True;save();print(args.profile,'OPTICS core chunk integration COMPLETE',flush=True)
if __name__=='__main__':main()
