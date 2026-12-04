"""Spectral ARPACK/LOBPCG coherent builds, Source routes and legacy regressions."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys

TESTS=['test_arpack', 'test_kernel_arpack', 'test_kernel_randomized', 'test_kernel_preimage', 'test_kernel_real_degree', 'test_kernel_sparse', 'test_kernel_callback', 'test_graph_learning', 'test_pca_sparse', 'test_pca_search', 'test_pca_solvers', 'test_pca_probability', 'test_cluster_decomposition', 'test_truncated_arpack', 'test_truncated_search', 'test_truncated_sparse', 'test_pipeline', 'test_pipeline_matrix', 'test_column_transformer', 'test_feature_union', 'test_frozen', 'test_search', 'test_matrix_search', 'test_halving', 'test_validation', 'test_matrix_validation', 'test_arpack_shift', 'test_shift_invert', 'test_lobpcg', 'test_spectral_arpack', 'test_spectral_function', 'test_spectral_controls', 'test_spectral_qr', 'test_spectral_discretize', 'test_spectral_sparse', 'test_modes_spectral', 'test_cluster_functions']
DRIVERS=['reference_spectral_arpack_driver', 'reference_lobpcg_driver', 'reference_spectral_function_driver', 'reference_spectral_sparse_driver', 'reference_kernel_arpack_driver', 'reference_pca_sparse_driver', 'reference_truncated_arpack_driver']
SCRIPTS=['compare_spectral_arpack.py', 'compare_lobpcg.py', 'compare_spectral_function.py', 'compare_spectral_sparse.py', 'compare_kernel_arpack.py', 'compare_pca_sparse.py', 'compare_truncated_arpack.py']

def retained_sources(root):
    def previous(name):
        return subprocess.run(['git','show','c67aceb:src/'+name],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    for name in ['sklearn_decomposition.f90','sklearn_kernel_pca.f90','sklearn_randomized_svd_core.f90','sklearn_search_adapters.f90','sklearn_cluster.f90','sklearn_sparse.f90','sklearn_kernel_dispatch.f90']:
        assert previous(name)==(root/'src'/name).read_text(),name
    new=(root/'src/sklearn_arpack.f90').read_text()
    new=new.replace(',max_iter,sigma)',',max_iter)').replace('    real(dp),optional,intent(in)::sigma\n','').replace('real(dp)::tolerance,shift','real(dp)::tolerance')
    first=new.index('    shift=0\n');last=new.index('    ncv=min',first);new=new[:first]+new[last:]
    new=new.replace('    if(present(sigma))iparam(7)=3\n','').replace('        if(present(sigma).and.ido==1)first=ipntr(3)\n','')
    first=new.index('          if(present(sigma))then');last=first+re.search(r'(?m)^          end if$',new[first:]).end()
    new=new[:first]+"          call require(all(ieee_is_finite(workd(last:last+n-1))),'ARPACK operator returned nonfinite values')"+new[last:]
    new=new.replace("values,vectors,n,shift,'I'","values,vectors,n,0._dp,'I'")
    assert previous('sklearn_arpack.f90')==new,'default LM/LA ARPACK operations changed'
    old=previous('sklearn_spectral.f90');new=(root/'src/sklearn_spectral.f90').read_text()
    def body(text,name):
        first=re.search(r'(?m)^  (?:subroutine|function) '+name+r'\b',text)
        last=re.search(r'(?m)^  end (?:subroutine|function)\b',text[first.end():])
        return text[first.start():first.end()+last.end()]
    for name in ['spectral_discretize','affinity_dense','affinity_csr','affinity_dense_controls','affinity_csr_controls','spectral_eigenvectors','embedding_fit_transform','embedding_fit_transform_csr']:
        assert body(old,name)==body(new,name),name
    old=body(old,'spectral_vectors_from_affinity');new=body(new,'spectral_vectors_from_affinity')
    a=old.index('    adj=a;symmetric=.true.');b=old.index('    call check_x(lap)')
    first=new.index('    adj=a;symmetric=.true.');last=new.index('    call check_x(lap)');graph=new[first:last]
    first=graph.index("      if(requested/='dense')then");last=first+re.search(r'(?m)^      end if\n',graph[first:]).end();graph=graph[:first]+graph[last:]
    graph=graph.replace('      isolated=degree==0\n','').replace('      initial_diagonal=degree\n','').replace("        if(requested=='lobpcg'.and.n<5*c+1.and.isolated(i))lap(i,i)=0\n",'').replace('      initial_diagonal=degree;degree=1','      degree=1')
    first=graph.index("          if(requested/='dense'.and..not.source_sparse)then");last=graph.index('          end if',first)+len('          end if')
    graph=graph[:first]+'          lap(i,j)=ieee_quotient(ieee_quotient(lap(i,j),degree(i)),degree(j))'+graph[last:]
    assert old[a:b]==graph,'legacy dense graph construction changed'
    first=old.index('    call symmetric_eigen(-lap,values,v)');last=old.index('    do j=1,size(z,2)',first)
    eigen=old[first:last]
    first=new.index('      call symmetric_eigen(-lap,values,v)');last=new.index('    end if',first)
    assert eigen==''.join(line[2:]+'\n' for line in new[first:last].splitlines()),'legacy dense eigen operations changed'
    assert old[old.index('    do j=1,size(z,2)'):]==new[new.index('    do j=1,size(z,2)'):],'legacy signs/connectivity changed'
    assert "solver='dense';if(present(eigen_solver))solver=eigen_solver" in new
    return True

def affected_modules(root):
    sources, dependencies = {}, {}
    for path in (root/'src').glob('*.f90'):
        text = path.read_text()
        names = re.findall(r'(?im)^\s*module\s+(?!procedure\b|function\b|subroutine\b)(\w+)', text)
        if not names:
            continue
        assert len(names) == 1, path
        name = names[0].lower(); sources[name] = path
        dependencies[name] = {s.lower() for s in re.findall(r'(?im)^\s*use\s+(\w+)', text)}
    affected = {'sklearn_arpack','sklearn_shift_invert','sklearn_lobpcg','sklearn_spectral'}
    while True:
        expanded = affected | {n for n, d in dependencies.items() if d & affected}
        if expanded == affected:
            break
        affected = expanded
    order, done = [], set()
    while done != affected:
        ready = sorted(n for n in affected-done if not ((dependencies[n] & affected)-done))
        assert ready, 'module dependency cycle'
        order.extend(ready); done.update(ready)
    return [(n, sources[n]) for n in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--work-dir', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve(); work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True); a.report.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    modules = affected_modules(root); vendor = sorted((root/'vendor/arpack/src').glob('*.f90'))
    files = [*[p for _, p in modules], *vendor, root/'vendor/arpack/PROVENANCE.json',
             root/'src/sklearn_sparse.f90', root/'src/sklearn_sparse_moments.f90', root/'src/sklearn_common.f90',
             *[root/'test'/(n+'.f90') for n in TESTS], *[root/'app'/(n+'.f90') for n in DRIVERS],
             *[root/'validation'/n for n in SCRIPTS], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', *[p for p in (root/'LICENSES').iterdir() if p.is_file()],
             *[p for p in deps.iterdir() if p.is_file()]]
    import importlib
    source_modules=['numpy._core._multiarray_umath','numpy.linalg._umath_linalg','numpy.random.mtrand',
        'numpy.random._mt19937','numpy.random._generator','numpy.random._pcg64',
        'scipy.sparse._sparsetools','scipy.sparse.csgraph._laplacian','scipy.linalg._flapack',
        'scipy.sparse.linalg._eigen.arpack.arpack','scipy.sparse.linalg._eigen.arpack._arpack',
        'scipy.sparse.linalg._eigen.lobpcg.lobpcg','scipy.sparse.linalg._dsolve._superlu',
        'sklearn.manifold._spectral_embedding','sklearn.cluster._spectral','sklearn.neighbors._base']
    files += [Path(importlib.import_module(name).__file__) for name in source_modules]
    from threadpoolctl import threadpool_info
    files += [Path(item['filepath']) for item in threadpool_info()]
    files += [root/'validation/compare_incremental_sparse.py',Path(sys.executable)]
    frozen = {str(p): sha(p) for p in files}
    preserved = retained_sources(root)
    provenance = json.loads((root/'vendor/arpack/PROVENANCE.json').read_text())
    for item in provenance['files']:
        assert hashlib.sha256((root/item['local']).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == item['adapted_sha256_normalized_lf']
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    optimized = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects = []
    # Unchanged vendor kernels use the frozen checked dependency archive.
    for name, path in modules:
        obj = work/(name+'.o')
        scoped = optimized if name in {'sklearn_arpack','sklearn_shift_invert','sklearn_lobpcg','sklearn_spectral'} else checked
        subprocess.run([str(fc), *flags, *scoped, '-c', str(path), '-o', str(obj)], stdin=subprocess.DEVNULL, check=True)
        objects.append(obj)
    binaries, native = {}, []
    for folder, names in [('test', TESTS), ('app', DRIVERS)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')),
                *map(str, objects), str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence={}
    for key,script,driver,extra,flag in [
        ('spectral',SCRIPTS[0],DRIVERS[0],[],'--executable'),
        ('lobpcg',SCRIPTS[1],DRIVERS[1],['--allow-dependent-breakdown'],'--executable'),
        ('legacy_function',SCRIPTS[2],DRIVERS[2],[],'--exe'),
        ('legacy_sparse',SCRIPTS[3],DRIVERS[3],['--allow-basis-diagnostics'],'--executable'),
        ('kernel',SCRIPTS[4],DRIVERS[4],[],'--executable'),
        ('pca',SCRIPTS[5],DRIVERS[5],[],'--executable'),
        ('truncated',SCRIPTS[6],DRIVERS[6],['--allow-undefined-ratios'],'--executable')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),flag,binaries[driver]['path'],'--report',str(report),*extra],stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert not nested.get('failures',[]) and not nested.get('errors',[]),key
        if key=='spectral':assert nested['configurations']==162
        if key=='lobpcg':assert nested['configurations']==37 and len(nested['source_failures'])==1
        if key=='legacy_sparse':assert nested['source_failures']==[46,70,118,142] and nested['numerical_diagnostics']==4
        if key=='kernel':assert nested['configurations']==225
        if key=='pca':assert nested['configurations']==284
        if key=='truncated':assert nested['configurations']==259 and nested['numerical_certificates']==2
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    assert all(sha(b['path'])==b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,evidence=evidence,binaries=binaries,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},rebuilt_modules=[n for n,_ in modules],vendor_provenance_verified=True,retained_sources_verified=preserved),indent=2)+'\n')
    print(a.profile,'Spectral ARPACK/LOBPCG profile COMPLETE',flush=True)

if __name__=='__main__':main()
