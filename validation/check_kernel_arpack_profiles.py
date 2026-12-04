"""KernelPCA ARPACK/auto: coherent derived-type rebuilds and retained solvers."""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess,sys

TESTS=['test_arpack', 'test_kernel_arpack', 'test_kernel_randomized', 'test_kernel_preimage', 'test_kernel_real_degree', 'test_kernel_sparse', 'test_kernel_callback', 'test_graph_learning', 'test_pca_sparse', 'test_pca_search', 'test_pca_solvers', 'test_pca_probability', 'test_cluster_decomposition', 'test_truncated_arpack', 'test_truncated_search', 'test_truncated_sparse', 'test_pipeline', 'test_pipeline_matrix', 'test_column_transformer', 'test_feature_union', 'test_frozen', 'test_search', 'test_matrix_search', 'test_halving', 'test_validation', 'test_matrix_validation']
DRIVERS=['reference_kernel_arpack_driver', 'reference_kernel_sparse_driver', 'reference_kernel_randomized_driver', 'reference_pca_sparse_driver', 'reference_truncated_arpack_driver']
SCRIPTS=['compare_kernel_arpack.py', 'compare_kernel_sparse.py', 'compare_kernel_randomized.py', 'compare_pca_sparse.py', 'compare_truncated_arpack.py']

def retained_sources(root):
    def previous(name):
        return subprocess.run(['git','show','5b85f68:src/'+name],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout
    for name in ['sklearn_decomposition.f90','sklearn_randomized_svd_core.f90','sklearn_search_adapters.f90','sklearn_sparse.f90','sklearn_kernel_dispatch.f90']:
        assert previous(name)==(root/'src'/name).read_text(),name
    new=(root/'src/sklearn_arpack.f90').read_text()
    new=new.replace(',selection,max_iter)',')')
    first=new.index('    character(*),optional,intent(in)::selection');last=new.index('    real(dp),allocatable::resid',first)
    new=new[:first]+new[last:]
    first=new.index("    which='LM'");last=new.index('    ncv=min',first)
    new=new[:first]+new[last:]
    new=new.replace('    if(present(max_iter))iparam(3)=max_iter\n','').replace("n,which,k,","n,'LM',k,")
    assert previous('sklearn_arpack.f90')==new,'default ARPACK contract changed'
    new=(root/'src/sklearn_kernel_pca.f90').read_text()
    new=new.replace('  use sklearn_arpack,only:symmetric_arpack\n','')
    new=new.replace('iterated_power=-1,random_state=0,max_iter=0\n    real(dp)::tol=0','iterated_power=-1,random_state=0')
    first=new.index('    call require(any(self%eigen_solver==');last=new.index('    call require(self%iterated_power',first)
    new=new[:first]+"    call require(self%eigen_solver=='dense'.or.self%eigen_solver=='randomized','unsupported kernel PCA eigen_solver')\n"+new[last:]
    new=new.replace('values(:),vectors(:,:),right(:,:),initial(:)','values(:),vectors(:,:),right(:,:)')
    new=new.replace('integer::n,c,j,p,info\n    character(16)::solver\n    character(96)::message','integer::n,c,j,p')
    first=new.index('    solver=self%eigen_solver');last=new.index("    else if(solver=='randomized')then",first)+len("    else if(solver=='randomized')then")
    new=new[:first]+"    if(self%eigen_solver=='randomized')then"+new[last:]
    first=new.index('  contains\n    subroutine multiply');last=new.index('  subroutine learn_inverse',first)
    new=new[:first]+'  end subroutine\n'+new[last:]
    assert previous('sklearn_kernel_pca.f90')==new,'retained KernelPCA code changed'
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
    affected = {'sklearn_arpack', 'sklearn_kernel_pca'}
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
        scoped = optimized if name in {'sklearn_arpack', 'sklearn_kernel_pca'} else checked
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
    evidence = {}
    for key,script,driver,extra in [
        ('arpack',SCRIPTS[0],DRIVERS[0],[]),
        ('retained_sparse',SCRIPTS[1],DRIVERS[1],[]),
        ('retained_randomized',SCRIPTS[2],DRIVERS[2],[]),
        ('pca',SCRIPTS[3],DRIVERS[3],[]),
        ('truncated',SCRIPTS[4],DRIVERS[4],['--allow-undefined-ratios'])]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(root/'validation'/script),'--executable',binaries[driver]['path'],'--report',str(report),*extra],stdin=subprocess.DEVNULL,check=True)
        nested=json.loads(report.read_text());assert not nested['failures'],key
        if key=='arpack':assert nested['configurations']==225
        if key=='retained_sparse':assert nested['configurations']==216
        if key=='retained_randomized':assert nested['configurations']==274
        if key=='pca':assert nested['configurations']==284
        if key=='truncated':assert nested['configurations']==259 and nested['numerical_certificates']==2
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files}
    assert all(sha(b['path'])==b['sha256'] for b in binaries.values())
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,native=native,evidence=evidence,binaries=binaries,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects},rebuilt_modules=[n for n,_ in modules],vendor_provenance_verified=True,retained_sources_verified=preserved),indent=2)+'\n')
    print(a.profile,'KernelPCA ARPACK profile COMPLETE',flush=True)

if __name__=='__main__':main()
