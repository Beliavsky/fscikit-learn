"""Fresh checked/scoped optimized MurmurHash integration evidence."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys


def retained(root):
    def previous(name):
        return subprocess.run(['git','show','5e5532d:src/'+name+'.f90'],stdin=subprocess.DEVNULL,
            capture_output=True,text=True,check=True).stdout
    old=previous('sklearn_murmurhash');new=(root/'src/sklearn_murmurhash.f90').read_text()
    start='  integer(int64) function multiply32';end='  integer(int64) function murmurhash3_32'
    assert old[old.index(start):old.index(end)]==new[new.index(start):new.index('  integer(int64) function hash_text_signed')]
    original=old[old.index(end):old.index('end module')].replace('function murmurhash3_32(key,seed)','function hash_text_signed(key,seed)',1)
    assert original==new[new.index('  integer(int64) function hash_text_signed'):new.index('  integer(int64) function hash_seed')],'byte hash kernel changed'
    old=previous('sklearn').replace('module sklearn\n','module sklearn\n  use sklearn_murmurhash,only:murmurhash3_32\n',1)
    assert old==(root/'src/sklearn.f90').read_text(),'unrelated facade changed'
    for name in ['sklearn_feature_extraction','sklearn_hashing_text','sklearn_feature_extraction_text',
                 'sklearn_unicode_text','sklearn_text_accents','sklearn_pipeline']:
        assert previous(name)==(root/'src'/(name+'.f90')).read_text(),name+' changed'
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--report', type=Path, required=True)
    a = ap.parse_args(); os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='1'); root = Path(__file__).resolve().parents[1]; deps = a.deps.resolve()
    work = a.report.resolve().parent/a.report.stem; work.mkdir(parents=True, exist_ok=True)
    fc = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    os.environ['PATH'] = str(fc.parent)+os.pathsep+os.environ['PATH']
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    tests = ['test_murmurhash', 'test_feature_mapping', 'test_hashing_vectorizer', 'test_text', 'test_text_fixed', 'test_unicode_text', 'test_text_csr', 'test_text_accents', 'test_feature_controls', 'test_feature_sets', 'test_pipeline', 'test_column_transformer', 'test_feature_union']
    drivers = ['reference_murmurhash_driver', 'reference_feature_mapping_driver', 'reference_hashing_vectorizer_driver']
    scripts = ['compare_murmurhash.py', 'compare_feature_mapping.py', 'compare_hashing_vectorizer.py', 'check_murmurhash_guards.py', 'check_murmurhash_memory.py']
    files = [*[root/'src'/(n+'.f90') for n in ['sklearn_murmurhash','sklearn_feature_extraction','sklearn_hashing_text','sklearn_feature_extraction_text','sklearn_unicode_text','sklearn_text_accents','sklearn']],
             *[root/'test'/(n+'.f90') for n in tests], *[root/'app'/(n+'.f90') for n in drivers],
             *[root/'validation'/n for n in scripts], Path(__file__).resolve(), fc,
             root/'LICENSE', root/'THIRD_PARTY_NOTICES.md', root/'LICENSES/scikit-learn-COPYING',
             root/'LICENSES/numpy-COPYING', root/'LICENSES/OpenBLAS-LICENSE', root/'LICENSES/OpenBLAS-level3-BSD', *deps.glob('*')]
    frozen = {str(p): sha(p) for p in files}; preserved = retained(root)
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    scoped = ['-O3', '-funroll-loops'] if a.profile == 'optimized' else checked
    flags = ['-ffree-line-length-none', '-I'+str(work), '-I'+str(deps), '-J'+str(work)]
    objects=[]
    for module in ['sklearn_murmurhash']:
        obj=work/(module+'.o')
        subprocess.run([str(fc),*flags,*scoped,'-c',str(root/'src'/(module+'.f90')),'-o',str(obj)],
            stdin=subprocess.DEVNULL,check=True);objects.insert(0,obj)
    facade = work/'sklearn.o'
    subprocess.run([str(fc), *flags, *checked, '-c', str(root/'src/sklearn.f90'), '-o', str(facade)],
                   stdin=subprocess.DEVNULL, check=True)
    binaries = {}; native = []
    for folder, names in [('test', tests), ('app', drivers)]:
        for name in names:
            exe = work/(name+'.exe')
            subprocess.run([str(fc), *flags, *checked, str(root/folder/(name+'.f90')), *map(str,objects),
                            str(deps/'dependency.a'), '-static-libgfortran', str(deps/'windows_locale_copy.o'),
                            '-Wl,--wrap=setlocale', '-o', str(exe)], stdin=subprocess.DEVNULL, check=True)
            binaries[name] = dict(path=str(exe), sha256=sha(exe))
            if folder == 'test':
                p = subprocess.run([str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
                assert p.returncode == 0, (name, p.stdout, p.stderr)
                native.append(dict(program=name, passed=True, stdout=p.stdout, stderr=p.stderr))
                print(a.profile, name, 'PASS', flush=True)
    evidence = {}
    for key, script, driver in [('source',scripts[0],drivers[0]),('legacy',scripts[1],drivers[1]),
            ('text',scripts[2],drivers[2]),('guards',scripts[3],tests[0]),('memory',scripts[4],drivers[0])]:
        report = a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(root/'validation'/script), '--executable', binaries[driver]['path'],
                        '--report', str(report), *(['--workers', '4'] if key == 'source' else [])],
                       stdin=subprocess.DEVNULL, check=True)
        nested = json.loads(report.read_text()); assert nested.get('passed', True) and not nested.get('failures', [])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    assert frozen == {str(p): sha(p) for p in files}
    for b in binaries.values(): assert sha(b['path']) == b['sha256']
    a.report.write_text(json.dumps(dict(verification_complete=True, profile=a.profile, evidence=evidence,
        binaries=binaries, native=native, inputs_sha256=frozen,
        objects_sha256={str(p): sha(p) for p in [*objects, facade]}, retained_sources_verified=preserved), indent=2)+'\n')
    print(a.profile, 'MurmurHash profile COMPLETE', flush=True)


if __name__ == '__main__': main()
