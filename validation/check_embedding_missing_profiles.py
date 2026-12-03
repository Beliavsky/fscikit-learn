"""Build and audit RandomTreesEmbedding missing values against frozen dependencies."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = ['test_tree_embedding', 'test_tree_embedding_sparse', 'test_tree_embedding_missing']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deps', type=Path, required=True)
    ap.add_argument('--profile', choices=['checked', 'optimized'], required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    work = args.report.resolve().parent / args.report.stem
    work.mkdir(parents=True, exist_ok=True)
    compiler = Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim = Path(os.environ['TEMP']) / 'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH'] = str(compiler.parent) + os.pathsep + os.environ['PATH']
    files = [*ROOT.glob('src/*.f90'), *ROOT.glob('validation/*.py'),
             *[ROOT/'test'/(n+'.f90') for n in TESTS],
             ROOT/'app/reference_tree_embedding_driver.f90', ROOT/'fpm.toml',
             ROOT/'LICENSE', ROOT/'THIRD_PARTY_NOTICES.md', compiler, shim,
             *args.deps.glob('*')]
    frozen = {str(p): sha(p) for p in files}
    flags = ['-ffree-line-length-none', '-J'+str(work), '-I'+str(work),
             '-I'+str(args.deps.resolve())]
    checked = ['-fcheck=all', '-fbacktrace', '-ffpe-trap=invalid,zero,overflow']
    scoped = ['-O3', '-funroll-loops'] if args.profile == 'optimized' else checked
    obj = work/'sklearn_tree_embedding.o'
    subprocess.run([str(compiler), *flags, *scoped, '-c',
                    str(ROOT/'src/sklearn_tree_embedding.f90'), '-o', str(obj)], check=True)
    native = []
    for name in [*TESTS, 'reference_tree_embedding_driver']:
        folder = 'test' if name in TESTS else 'app'
        binary = work/(name+'.exe')
        subprocess.run([str(compiler), *flags, *checked, str(ROOT/folder/(name+'.f90')),
                        str(obj), str(args.deps.resolve()/'dependency.a'),
                        '-static-libgfortran', str(shim), '-Wl,--wrap=setlocale',
                        '-o', str(binary)], check=True)
        if folder == 'test':
            subprocess.run([str(binary)], check=True)
            native.append(dict(program=name, sha256=sha(binary), passed=True))
    evidence = {}
    for key, script, driver, extra in [
        ('missing', 'compare_embedding_missing.py', 'reference_tree_embedding_driver', []),
        ('legacy', 'compare_tree_embedding.py', 'reference_tree_embedding_driver', ['--extended']),
        ('guards_memory', 'check_tree_embedding_sparse.py', 'test_tree_embedding_sparse', [])]:
        report = args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable, str(ROOT/'validation'/script), '--executable',
                        str(work/(driver+'.exe')), '--report', str(report), *extra], check=True)
        result = json.loads(report.read_text())
        if key == 'missing':
            assert result['fixtures'] == 84 and result['fits'] == 168
        if key == 'guards_memory':
            assert result['passed'] and len(result['guards']) == 17
        else:
            assert result['checks'] and all(c['passed'] for c in result['checks'])
        evidence[key] = dict(report=str(report), sha256=sha(report))
    assert frozen == {str(p): sha(p) for p in files}, 'audit inputs changed'
    args.report.write_text(json.dumps(dict(verification_complete=True, profile=args.profile,
        native=native, evidence=evidence, inputs_sha256=frozen,
        object_sha256=sha(obj)), indent=2)+'\n')
    print(args.profile, 'RandomTreesEmbedding missing profile COMPLETE', flush=True)


if __name__ == '__main__':
    main()
