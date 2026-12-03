"""Checked/O3 fitted CSR KNN graph and frozen metadata corrections with retained suites."""
import argparse,ast,hashlib,json,os,re,shutil,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PROGRAMS=['test_sparse_fitted_knn_graphs','test_sparse_neighbor_frozen_metadata','test_sparse_neighbor_transformers','test_sparse_radius_neighbors','test_radius_classification_outputs','test_nearest_sorted_radius','test_sparse_knn','test_sparse_neighbor_query','test_sparse_nearest_neighbors','test_nearest_neighbors_queries',
 'test_functional_neighbor_graphs','test_neighbor_graph','test_neighbor_outputs','test_neighbor_classification_outputs',
 'test_neighbor_frozen_outputs','test_neighbor_classification_frozen','test_neighbor_dummy_matrix',
 'test_neighbors_outlier','test_dbscan','test_bagging','test_voting','test_stacking','test_self_training',
 'test_threshold','test_calibrated','test_frozen','test_sparse_chains','test_sparse_multioutput','test_matrix_validation']
DRIVERS=['reference_sparse_fitted_knn_graph_driver','reference_sparse_neighbor_transformers_driver','reference_neighbor_graph_driver','reference_sparse_radius_driver','reference_radius_classification_outputs_driver',
 'reference_radius_classification_invalid_driver','reference_sparse_knn_driver','reference_sparse_neighbors_driver','reference_nearest_neighbors_driver',
 'reference_functional_neighbor_graphs_driver','reference_neighbor_outputs_driver',
 'reference_neighbor_classification_outputs_driver','reference_nearest_neighbors_invalid_driver','reference_sparse_chain_driver']
GUARDS={'unfitted':'nearest_neighbors is not fitted','fit_precomputed_shape':'precomputed neighbor fit must be square',
 'fit_minkowski':'unsupported sparse neighbor metric','fit_cosine_tree':'metric is not supported by requested neighbor tree',
 'query_features':'neighbor query feature count mismatch','query_nan':'neighbor sparse X contains NaN or infinity',
 'query_structure':'CSR pointer endpoints are invalid','query_empty':'neighbor sparse X must be nonempty',
 'query_k':'n_neighbors exceeds training size','query_tree':'tree neighbor queries require dense input',
 'radius_negative':'neighbor radius must be nonnegative','precomputed_edges':'precomputed neighbor row has insufficient stored edges'}
SUITES=[('fitted_graphs','compare_sparse_fitted_knn_graphs.py','reference_sparse_fitted_knn_graph_driver',None,[]),
 ('transformers','compare_sparse_neighbor_transformers.py','reference_sparse_neighbor_transformers_driver','sparse_neighbor_transformers.json',[]),
 ('transformer_invalid','check_sparse_transformer_invalid_inputs.py','test_sparse_neighbor_transformers',None,[]),
 ('legacy_graph','compare_neighbor_graph.py','reference_neighbor_graph_driver',None,[]),
 ('legacy_graph_invalid','check_neighbor_graph_invalid_inputs.py','reference_neighbor_graph_driver',None,[]),
 ('radius','compare_sparse_radius.py','reference_sparse_radius_driver','sparse_radius.json',[]),
 ('radius_classification','compare_radius_classification_outputs.py','reference_radius_classification_outputs_driver',None,[]),
 ('radius_invalid','check_radius_classification_invalid_inputs.py','reference_radius_classification_invalid_driver',None,[]),
 ('radius_csr_invalid','check_sparse_radius_invalid_inputs.py','test_sparse_radius_neighbors',None,[]),
 ('supervised','compare_sparse_knn.py','reference_sparse_knn_driver','sparse_knn.json',[]),
 ('sparse','compare_sparse_neighbors.py','reference_sparse_neighbors_driver','sparse_neighbors.json',[]),
 ('dense','compare_neighbor_queries.py','reference_nearest_neighbors_driver',None,['--public']),
 ('graphs','compare_functional_neighbor_graphs.py','reference_functional_neighbor_graphs_driver',None,[]),
 ('regression','compare_neighbor_outputs.py','reference_neighbor_outputs_driver',None,[]),
 ('classification','compare_neighbor_classification_outputs.py','reference_neighbor_classification_outputs_driver',None,[]),
 ('invalid','check_nearest_neighbors_queries_invalid.py','reference_nearest_neighbors_invalid_driver',None,[]),
 ('chains','compare_sparse_chains.py','reference_sparse_chain_driver','sparse_chains.json',[])]
FACADE=(ROOT/'test/test_sparse_fitted_knn_graphs.f90').read_text().replace('use sklearn_neighbors,only:', 'use sklearn,only:',1)
assert 'use sklearn,only:' in FACADE

def dependency_scope():
    files = {path.stem: path for path in (ROOT/'src').glob('sklearn*.f90')}
    dependencies = {name: set(re.findall(r'^\s*use\s+(sklearn\w*)', path.read_text(), re.M | re.I)) & files.keys()
        for name, path in files.items()}
    closure = {'sklearn_neighbor_sparse_query','sklearn_neighbors','sklearn_neighbor_graph'}
    while True:
        expanded = closure | {name for name, deps in dependencies.items() if deps & closure}
        if expanded == closure:
            break
        closure = expanded
    order = []
    while len(order) < len(closure):
        ready = sorted(name for name in closure-set(order) if (dependencies[name] & closure) <= set(order))
        assert ready, 'cyclic integration dependencies'
        order.extend(ready)
    return order


def helper_inputs(paths):
    """Freeze local Python imports used by drivers, suites and the verifier."""
    pending = list(paths)
    seen = set(paths)
    while pending:
        path = pending.pop()
        if not path.endswith('.py'):
            continue
        for node in ast.walk(ast.parse((ROOT/path).read_text())):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) else
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                if not module:
                    continue
                local = ROOT/'validation'/(module.split('.')[0]+'.py')
                if local.is_file():
                    name = str(local.relative_to(ROOT))
                    if name not in seen:
                        seen.add(name); pending.append(name)
    return sorted(seen)

MODULES=dependency_scope()

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    args=ap.parse_args()
    for key in ['objects','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1')
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    import sklearn,numpy,scipy
    import sklearn.utils.sparsefuncs_fast as sparse_binary
    import sklearn.metrics._dist_metrics as metric_binary
    import sklearn.metrics._pairwise_distances_reduction._datasets_pair as dataset_binary
    import sklearn.metrics._pairwise_distances_reduction._argkmin as argmin_binary
    import sklearn.metrics._pairwise_distances_reduction._radius_neighbors as radius_binary
    import sklearn.metrics._pairwise_distances_reduction._radius_neighbors_classmode as classmode_binary
    source=Path(sklearn.__file__).parent
    paths=[str(p.relative_to(ROOT)) for p in (ROOT/'src').glob('sklearn*.f90')]
    paths += [f'test/{name}.f90' for name in PROGRAMS]+[f'app/{name}.f90' for name in DRIVERS]
    paths += ['validation/check_sparse_fitted_knn_profiles.py','validation/audit_sparse_fitted_knn.py',
              'validation/probe_sparse_neighbors.py','validation/probe_sparse_radius.py','validation/probe_sparse_neighbor_transformers.py','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING']
    paths += ['validation/'+suite[1] for suite in SUITES]
    inputs={name:sha(ROOT/name) for name in helper_inputs(paths)}
    sources={str(source/name):sha(source/name) for name in ['neighbors/_base.py','neighbors/_graph.py','preprocessing/_data.py','utils/sparsefuncs_fast.pyx',
      'neighbors/_classification.py','neighbors/_regression.py','metrics/pairwise.py','metrics/_dist_metrics.pyx.tp',
      'metrics/_pairwise_distances_reduction/_dispatcher.py','metrics/_pairwise_distances_reduction/_datasets_pair.pyx.tp',
      'metrics/_pairwise_distances_reduction/_argkmin.pyx.tp',
      'metrics/_pairwise_distances_reduction/_radius_neighbors_classmode.pyx.tp',
      'metrics/_pairwise_distances_reduction/_base.pyx.tp','metrics/_pairwise_distances_reduction/_middle_term_computer.pyx.tp','metrics/_pairwise_distances_reduction/_radius_neighbors.pyx.tp']}
    for module in [metric_binary,dataset_binary,argmin_binary,radius_binary,classmode_binary,sparse_binary]:sources[module.__file__]=sha(module.__file__)
    dependencies={str(p):sha(p) for p in args.objects.glob('*.mod')}
    archive_digest=sha(args.archive)
    result=dict(verification_complete=False,profile=args.profile,sklearn=sklearn.__version__,numpy=numpy.__version__,
      scipy=scipy.__version__,inputs_sha256=inputs,source_sha256=sources,dependency_modules_sha256=dependencies,
      archive_sha256=archive_digest,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
      rebuilt_scope=MODULES,optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='sparse-fitted-knn-',dir=args.report.parent) as directory:
      work=Path(directory);frozen=work/'dependency.a';shutil.copyfile(args.archive,frozen)
      assert sha(frozen)==archive_digest
      flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
      checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
      for name in MODULES:
        obj=work/(name+'.o')
        subprocess.run([str(args.compiler),*(['-O3','-funroll-loops'] if args.profile=='optimized' else checked),
          *flags,'-c',str(ROOT/'src'/(name+'.f90')),'-o',str(obj)],check=True)
        objects.append(obj)
      result['objects_sha256']={p.name:sha(p) for p in objects};checkpoint()
      def link(source,binary):
        subprocess.run([str(args.compiler),*checked,*flags,str(source),*map(str,reversed(objects)),str(frozen),
          '-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
      for folder,names in [('test',PROGRAMS),('app',DRIVERS)]:
        for name in names:link(ROOT/folder/(name+'.f90'),work/(name+'.exe'))
      result['drivers_sha256']={name:sha(work/(name+'.exe')) for name in DRIVERS+['test_sparse_radius_neighbors','test_sparse_neighbor_transformers']}
      probe=work/'facade.f90';probe.write_text(FACADE);link(probe,work/'facade.exe')
      subprocess.run([str(work/'facade.exe')],check=True);result['facade_verified']=True
      def native(name):
        binary=work/(name+'.exe');digest=sha(binary)
        run=subprocess.run([str(binary)],text=True,capture_output=True)
        assert run.returncode==0,(name,run.stdout[-2000:],run.stderr[-2000:])
        assert sha(binary)==digest
        print(name,'PASS',flush=True)
        return dict(program=name,binary_sha256=digest,passed=True)
      with ThreadPoolExecutor(max_workers=4) as pool:result['native']=list(pool.map(native,PROGRAMS))
      result['sparse_guards']=[]
      binary=work/'test_sparse_nearest_neighbors.exe';digest=sha(binary)
      for case,expected in GUARDS.items():
        run=subprocess.run([str(binary),case],text=True,capture_output=True);output=run.stdout+run.stderr
        assert run.returncode and expected in output,(case,output)
        assert not any(marker in output for marker in ['SIGFPE','SIGSEGV','Fortran runtime error'])
        result['sparse_guards'].append(dict(case=case,expected=expected,passed=True))
      assert sha(binary)==digest;checkpoint()
      for key,script,driver,filename,extra in SUITES:
        binary=work/(driver+'.exe');digest=sha(binary)
        copied=args.report.with_name(args.report.stem+'_'+key+'.json')
        options=['--executable',str(binary)]
        if filename:options+=['--results-dir',str(work/key)]
        else:options+=['--report',str(copied)]
        subprocess.run([sys.executable,str(ROOT/'validation'/script),*options,*extra],check=True)
        assert sha(binary)==digest
        if key=='radius_invalid':
          legacy=json.loads(copied.read_text())
          legacy.update(executable_sha256=digest,validator_sha256=sha(ROOT/'validation'/script))
          copied.write_text(json.dumps(legacy,indent=2)+'\n')
        if filename:shutil.copyfile(work/key/filename,copied)
        result['comparisons'][key]=dict(report=str(copied),sha256=sha(copied),driver=driver);checkpoint()
    assert sha(args.archive)==archive_digest
    assert all(sha(ROOT/name)==digest for name,digest in inputs.items())
    assert all(sha(name)==digest for name,digest in sources.items())
    assert all(sha(name)==digest for name,digest in dependencies.items())
    result['verification_complete']=True;checkpoint()
    print(args.profile,'CSR fitted KNN graph/frozen integration COMPLETE',flush=True)

if __name__=='__main__':main()
