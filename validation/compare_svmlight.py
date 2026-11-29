"""Plain-file SVMlight readers/writers against unmodified sklearn 1.6.1."""
import argparse
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import sklearn
from scipy import sparse
from sklearn.datasets import load_svmlight_files, load_svmlight_file, dump_svmlight_file

ROOT = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def generated(seed, n, p, base, multi, qid):
    rng = np.random.RandomState(seed)
    lines = ['# initial comment', '']
    for row in range(n):
        labels = ','.join(map(str, sorted(rng.choice(5, size=row % 4, replace=False)))) if multi else str(rng.normal())
        tokens = [labels]
        if qid == 1 or qid == 2 and row % 2 == 0:
            tokens.append(f'qid:{2**40+row if row % 2 else -row}')
        columns = np.sort(rng.choice(p, size=min(p, row % 5+1), replace=False))
        # Ensure an observed zero index when testing the zero-based auto route.
        if base == 0 and row == 0:
            columns = np.unique(np.r_[0, columns])
        for j, col in enumerate(columns):
            value = 0. if j == 0 else rng.normal()
            tokens.append(f'{col+base}:{value:.17g}')
        lines.append(' \t'.join(tokens)+' # row comment')
    newline = '\r\n' if seed % 2 else '\n'
    return newline.join(lines).encode()


def fixtures():
    for seed, (n, p), base, multi, qid in itertools.product([0, 7, 42], [(1, 1), (4, 7), (17, 33)], [0, 1], [False, True], [0, 1, 2]):
        content = generated(seed, n, p, base, multi, qid)
        for mode in [-1, 1-base]:
            yield dict(contents=[content], features=p+3 if seed == 7 else 0, mode=mode, multi=multi,
                       query=True, offset=0, length=-1, dump=1+(seed % 2), base=base)
    for contents in [[b'1 1:2\n', b'2 3:4\n'], [b'1 1:2\n', b'2 0:4\n'],
                     [b'1 1:2\n', b''], [b'', b'# nothing\n'], [b'3\n', b'1 1:7\n']]:
        for mode in [-1, 0, 1]:
            yield dict(contents=contents, features=0, mode=mode, multi=False, query=True,
                       offset=0, length=-1, dump=0, base=0)
    text = b'# header\n1 0:2 3:0\n\n# middle\n2 qid:7 1:-1\n3 2:4\n'
    for offset, length, mode in itertools.product([0, 1, 9, 18, len(text)-1, len(text), len(text)+10], [-1, 0, 1, 5, 30, 1000], [-1, 0, 1]):
        yield dict(contents=[text], features=7, mode=mode, multi=False, query=True,
                   offset=offset, length=length, dump=0, base=0)
    texts = [b'1 2:3 1:2', b'1 1:2 1:3', b'1 -1:2', b'1 0:3', b'1 abc', b'1 2:', b'1 :2',
             b'1 2:1:2', b'a 1:2', b'1 1.0:2', b'1 1:2d0', b'1 1:2/3', b'1 qid:bad 0:2',
             b'1 qid 0:2', b'1 0:2 qid:3', b'1 qidx:4 0:2', b'1 0:+INF 2:-infinity 3:NaN',
             b'NaN 1:1e999 2:-1e-999', b'-inf 1:+1_0.5_0e+0_1', b'1 1_0:3', b'1 qid:1_0 1:3',
             b'1 1:3 #'+b'x'*12000, b'1'+b' '*10000+b'1:2\r\n', b'\t\n# empty\n',
             b'1,2,1 1:2', b'2,NaN,1 1:2', b'NaN,2,1 1:2', b'0:1 2:3', b'1,,2 1:3']
    for content, mode, multi, query in itertools.product(texts, [-1, 0, 1], [False, True], [False, True]):
        yield dict(contents=[content], features=0, mode=mode, multi=multi, query=query,
                   offset=0, length=-1, dump=0, base=0)
    # Source rejects byte-range inference without an explicit feature width.
    for offset, length in [(1, -1), (0, 1), (-1, -1)]:
        yield dict(contents=[b'1 0:2\n'], features=0, mode=-1, multi=False, query=False,
                   offset=offset, length=length, dump=0, base=0)


def parse(text):
    result = []
    for line in text.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == 'BEGIN':
            result.append({})
        elif tokens[0] != 'END':
            assert tokens[0] not in result[-1]
            kind = int if tokens[0] in ['shape', 'indptr', 'indices', 'query', 'label_sizes'] else float
            result[-1][tokens[0]] = np.array([kind(t) for t in tokens[1:]])
    return result


def fields(x, y, q, multi):
    data = dict(shape=np.array(x.shape), indptr=x.indptr+1, indices=x.indices+1, values=x.data,
                target=np.array([]) if multi else y, query=q)
    if multi:
        data['label_sizes'] = np.array([len(v) for v in y])
        data['labels'] = np.array([v for row in y for v in row])
    return data


def source_guard(case, path, wide):
    a, y = np.ones((2, 2)), np.array([1., 2.])
    x = sparse.csr_matrix(a)
    if case == 'features_zero':return load_svmlight_file(path, n_features=0)
    if case == 'base_kind':return load_svmlight_file(path, zero_based=3)
    if case == 'base_text':return load_svmlight_file(path, zero_based='invalid')
    if case == 'no_files':return load_svmlight_files([])
    if case == 'offset_negative':return load_svmlight_file(path, n_features=1, offset=-1)
    if case == 'range_overflow':return load_svmlight_file(path, n_features=1, offset=2**63-1, length=1)
    if case == 'missing':return load_svmlight_file(str(path)+'.missing')
    if case == 'index_width':return load_svmlight_file(wide, zero_based=True)
    if case == 'x_nan':x.data[0] = np.nan
    if case == 'x_inf':x.data[0] = np.inf
    if case == 'y_nan':y[0] = np.nan
    if case == 'target_length':return dump_svmlight_file(x, y[:1], io.BytesIO())
    if case == 'matrix_columns':return dump_svmlight_file(x, a, io.BytesIO())
    if case == 'multi_vector':return dump_svmlight_file(x, y, io.BytesIO(), multilabel=True)
    if case == 'empty_rows':return dump_svmlight_file(a[:0], y[:0], io.BytesIO())
    if case == 'empty_columns':return dump_svmlight_file(a[:, :0], y, io.BytesIO())
    if case == 'csr_index':x.indices[0] = -1
    options = {}
    if case == 'qid_length':options['query_id'] = np.array([1], dtype=np.int64)
    if case == 'qid_kind':options['query_id'] = y
    if case == 'comment_nul':options['comment'] = '\0'
    return dump_svmlight_file(x, y, io.BytesIO(), **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--invalid-executable', type=Path)
    args = parser.parse_args()
    exe = args.executable.resolve()
    before = sha(exe)
    checks, rejected, cases, dump_count = [], [], [], 0
    for index, case in enumerate(fixtures()):
        cases.append({k:v for k,v in case.items() if k != 'contents'} |
                     dict(content_sha256=[hashlib.sha256(c).hexdigest() for c in case['contents']]))
        with tempfile.TemporaryDirectory(prefix='svmlight-', dir=args.report.parent) as folder:
            work = Path(folder)
            paths = []
            for i, content in enumerate(case['contents']):
                path = work/f'input{i}.svm'
                path.write_bytes(content)
                paths.append(path)
            options = dict(n_features=case['features'] or None, multilabel=case['multi'],
                           zero_based='auto' if case['mode'] == -1 else bool(case['mode']),
                           query_id=case['query'], offset=case['offset'], length=case['length'])
            try:
                reference = load_svmlight_files(paths, **options)
            except (ValueError, OverflowError, IndexError) as error:
                source_error = type(error).__name__
                reference = None
            do_dump = case['dump'] if reference is not None else 0
            if do_dump:
                x = reference[0]
                y = reference[1]
                if not x.shape[0] or not x.shape[1] or not np.all(np.isfinite(x.data)):
                    do_dump = 0
            output = work/'native.svm'
            payload = [' '.join(map(str, [len(paths), case['features'], case['mode'], int(case['multi']),
                        int(case['query']), case['offset'], case['length'], do_dump, case['base']]))]
            payload += [str(path) for path in paths]
            if do_dump:
                payload += [str(output)]
            run = subprocess.run([str(exe)], input='\n'.join(payload)+'\n', text=True, capture_output=True)
            if reference is None:
                assert run.returncode != 0 and 'fscikit-learn:' in run.stderr+run.stdout, (index, cases[-1], run)
                assert 'SIGFPE' not in run.stderr and 'Fortran runtime error' not in run.stderr, (index, run.stderr)
                rejected.append(dict(fixture=index, source_error=source_error, passed=True))
                continue
            assert run.returncode == 0, (index, cases[-1], run.stdout[-1000:], run.stderr[-3000:])
            got = parse(run.stdout)
            assert len(got) == len(paths)
            stride = 3 if case['query'] else 2
            for file, actual in enumerate(got):
                x, y = reference[stride*file:stride*file+2]
                q = reference[stride*file+2] if case['query'] else np.array([])
                expected = fields(x, y, q, case['multi'])
                assert actual.keys() == expected.keys(), (index, actual.keys(), expected.keys())
                for field, want in expected.items():
                    np.testing.assert_array_equal(actual[field], want, err_msg=str((index, file, field, cases[-1])))
                    checks.append(dict(fixture=index, file=file, field=field, passed=True))
            if do_dump:
                x, y = reference[:2]
                if do_dump == 1:
                    x = x.toarray()
                if case['multi']:
                    y = np.array([[2 if (row+1+2*(col+1)) % 3 == 0 else 0 for col in range(4)]
                                  for row in range(x.shape[0])], dtype=float)
                buffer = io.BytesIO()
                dump_svmlight_file(x, y, buffer, multilabel=case['multi'], zero_based=case['base'] == 0,
                                   comment='sample comment\nsecond line',
                                   query_id=np.where(np.arange(x.shape[0]) % 2 == 0, -1, 1)*
                                   (2**40+np.arange(x.shape[0])+1))
                source_file = work/'source.svm'
                source_file.write_bytes(buffer.getvalue())
                reload_options = dict(n_features=reference[0].shape[1], multilabel=case['multi'],
                                      zero_based=case['base'] == 0, query_id=True)
                native_loaded = load_svmlight_file(output, **reload_options)
                source_loaded = load_svmlight_file(source_file, **reload_options)
                for field, want in fields(*source_loaded, case['multi']).items():
                    np.testing.assert_allclose(fields(*native_loaded, case['multi'])[field], want,
                                               rtol=3e-15, atol=0, equal_nan=True, err_msg=str((index, 'dump', field)))
                    checks.append(dict(fixture=index, file=0, field='dump_'+field, passed=True))
                assert '# sample comment\n# second line' in output.read_text()
                dump_count += 1
        if (index+1) % 100 == 0:
            print(index+1, 'SVMlight fixtures checked', flush=True)
    assert sha(exe) == before
    guards = []
    if args.invalid_executable:
        invalid_exe = args.invalid_executable.resolve()
        invalid_before = sha(invalid_exe)
        messages = dict(x_nan='values must be finite', x_inf='values must be finite', y_nan='values must be finite',
                        qid_length='query_id length mismatch', qid_kind='query_id must be integer',
                        target_length='target shape mismatch', matrix_columns='must have one column',
                        multi_vector='requires an indicator matrix', empty_rows='must be nonempty',
                        empty_columns='must be nonempty', comment_nul='comment contains NUL', csr_index='out of bounds',
                        features_zero='n_features must be positive', base_kind='logical or auto', base_text='logical or auto',
                        no_files='file list must be nonempty', offset_negative='offset must be nonnegative',
                        range_overflow='byte range overflows', missing='cannot open input file',
                        index_width='index is out of range')
        with tempfile.TemporaryDirectory(prefix='svmlight-guards-', dir=args.report.parent) as folder:
            work = Path(folder)
            path = work/'input.svm'
            path.write_bytes(b'1 0:2\n')
            wide = work/'wide.svm'
            wide.write_bytes(b'1 2147483647:2\n')
            for case, message in messages.items():
                native_path = wide if case == 'index_width' else path
                source_run = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--source-guard',
                                             case, str(path), str(wide)], text=True, capture_output=True)
                source_error = None
                source_crash = source_run.returncode != 0
                if source_crash:
                    assert source_run.returncode in [-1073741819, 3221225477, -11], source_run.stderr
                else:
                    source_error = json.loads(source_run.stdout)['error']
                # Use a separate output path for writers; keep the reader fixture intact.
                if case in list(messages)[:12]:native_path = work/'dump.svm'
                run = subprocess.run([str(invalid_exe), case, str(native_path)], text=True, capture_output=True)
                output = run.stdout+run.stderr
                assert run.returncode != 0 and 'fscikit-learn:' in output and message in output, (case, output)
                assert 'SIGFPE' not in output and 'Fortran runtime error' not in output, (case, output)
                guards.append(dict(case=case, passed=True, source_error=source_error,
                                   source_crash_returncode=source_run.returncode if source_crash else None,
                                   native_precondition=source_error is None))
        assert sha(invalid_exe) == invalid_before
    source = Path(sklearn.__file__).parent/'datasets'
    report = dict(verification_complete=True, profile=args.profile, fixtures=len(cases),
                  valid_fixtures=len(cases)-len(rejected), comparison_groups=len(checks),
                  dump_fixtures=dump_count, matched_rejections=rejected, guards=guards, checks=checks, configurations=cases,
                  sklearn=sklearn.__version__, numpy=np.__version__, executable_sha256=before,
                  validator_sha256=sha(__file__),
                  invalid_executable_sha256=invalid_before if args.invalid_executable else None,
                  python=sys.version.split()[0],
                  source_sha256={name:sha(source/name) for name in ['_svmlight_format_io.py', '_svmlight_format_fast.pyx']},
                  inputs_sha256={p:sha(ROOT/p) for p in ['src/sklearn_svmlight.f90', 'src/sklearn_datasets.f90',
                      'test/test_svmlight.f90', 'app/reference_svmlight_driver.f90']})
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(len(cases), 'fixtures /', len(checks), 'groups /', len(rejected),
          'matched rejections /', dump_count, 'dumps passed')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--source-guard':
        error_name = None
        try:
            source_guard(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
        except (ValueError, IndexError, TypeError, OverflowError, OSError) as error:
            error_name = type(error).__name__
        print(json.dumps(dict(error=error_name)))
    else:
        main()
