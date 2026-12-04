"""Spectral ARPACK/LOBPCG coherent builds, Source routes and legacy regressions."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys

TESTS=['test_arpack', 'test_kernel_arpack', 'test_kernel_randomized', 'test_kernel_preimage', 'test_kernel_real_degree', 'test_kernel_sparse', 'test_kernel_callback', 'test_graph_learning', 'test_pca_sparse', 'test_pca_search', 'test_pca_solvers', 'test_pca_probability', 'test_cluster_decomposition', 'test_truncated_arpack', 'test_truncated_search', 'test_truncated_sparse', 'test_pipeline', 'test_pipeline_matrix', 'test_column_transformer', 'test_feature_union', 'test_frozen', 'test_search', 'test_matrix_search', 'test_halving', 'test_validation', 'test_matrix_validation', 'test_arpack_shift', 'test_shift_invert', 'test_lobpcg', 'test_spectral_arpack', 'test_spectral_function', 'test_spectral_controls', 'test_spectral_qr', 'test_spectral_discretize', 'test_spectral_sparse', 'test_modes_spectral', 'test_cluster_functions', 'test_spectral_cluster_solvers']
DRIVERS=['reference_spectral_arpack_driver', 'reference_lobpcg_driver', 'reference_spectral_function_driver', 'reference_spectral_sparse_driver', 'reference_kernel_arpack_driver', 'reference_pca_sparse_driver', 'reference_truncated_arpack_driver', 'reference_spectral_cluster_solvers_driver']
SCRIPTS=['compare_spectral_arpack.py', 'compare_lobpcg.py', 'compare_spectral_function.py', 'compare_spectral_sparse.py', 'compare_kernel_arpack.py', 'compare_pca_sparse.py', 'compare_truncated_arpack.py', 'compare_spectral_cluster_solvers.py']

def retained_sources(root):
    def previous(name):
        return subprocess.run(['git','show','a3ab972:src/'+name],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    modified={'sklearn_spectral.f90':{'spectral_vectors_from_affinity'},
              'sklearn_cluster.f90':{'spectral_controls','spectral_finish'}}
    protected={}
    def bodies(text):
        result={}
        pattern=r'(?m)^  (?:recursive |pure |elemental )?(?:subroutine|function) (\w+)\b'
        for m in re.finditer(pattern,text):
            end=re.search(r'(?m)^  end (?:subroutine|function)\b',text[m.end():])
            assert end,m.group(1)
            result[m.group(1)]=text[m.start():m.end()+end.end()]
        return result
    for path in sorted((root/'src').glob('sklearn*.f90')):
        old=previous(path.name);new=path.read_text()
        if path.name not in modified:
            assert old==new,path.name
        else:
            prior=bodies(old);current=bodies(new)
            for name,body in prior.items():
                if name not in modified[path.name]:assert current[name]==body,(path.name,name)
            protected[path.name]=sorted(set(prior)-modified[path.name])
    return dict(baseline='a3ab972',unchanged_procedures=protected,other_sklearn_modules_unchanged=True)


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
    affected = {'sklearn_spectral','sklearn_cluster'}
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
        scoped = optimized if name in {'sklearn_cluster','sklearn_spectral'} else checked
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
    # This audit retains strict Source differences; no exception policy changes
    # its result. Require ordinary fixtures and all RNG/backend checks to pass.
    report=a.report.with_name(a.report.stem+'_clustering.json')
    reference=subprocess.run([sys.executable,str(root/'validation'/SCRIPTS[7]),'--executable',binaries[DRIVERS[7]]['path'],
        '--report',str(report)],stdin=subprocess.DEVNULL)
    nested=json.loads(report.read_text());assert nested['configurations']==169
    assert reference.returncode==int(bool(nested['failures']))
    for item in nested['records']:
        if item['config']['kind'] not in {'singular','fallback'}:assert not item['differences'],item['case']
        assert set(item['differences'])<={'embedding','labels'},item['case']
        if item['source_error'] is None:
            replay=item['assignment_replay'];assert replay['rng_probe_exact'],item['case']
            assert replay['exact'] or (item['config']['assignment']==2 and
                replay['max_argmax_deficit']<=64*2.220446049250313e-16*replay['argmax_scale']),item['case']
    evidence['clustering']=dict(report=str(report),sha256=sha(report),strict_source_parity=not nested['failures'],
        strict_source_failures=nested['failures'],ordinary_cases_pass=True)
    assert frozen=={str(p):sha(p) for p in files}
    assert all(sha(b['path'])==b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,evidence=evidence,binaries=binaries,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},rebuilt_modules=[n for n,_ in modules],vendor_provenance_verified=True,retained_sources_verified=preserved),indent=2)+'\n')
    print(a.profile,'SpectralClustering profile COMPLETE (strict Source differences retained)',flush=True)

if __name__=='__main__':main()
