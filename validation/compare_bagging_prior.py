"""Unchanged integer responses and explicitly scoped retained sklearn checks."""
from pathlib import Path
import argparse, hashlib, json, subprocess, warnings
import numpy as np
import compare_bagging as retained

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--executable', required=True, type=Path)
    ap.add_argument('--prior', required=True, type=Path)
    ap.add_argument('--results-dir', required=True, type=Path)
    args = ap.parse_args()
    out = args.results_dir.resolve(); out.mkdir(exist_ok=True)
    retained.RESULTS = out
    inputs = {str(p): sha(p) for p in [args.executable, args.prior, Path(__file__), Path(retained.__file__)]}
    records = []; excluded = []
    for index, (cfg, x, y, w, q) in enumerate(retained.fixtures()):
        inp = out/'bagging_input.txt'
        n, p = x.shape
        with inp.open('w') as f:
            f.write(' '.join(map(str, [n, p, len(q), cfg['mode'], cfg['code'], cfg['b'], cfg['warm'], cfg['oob'],
                                      cfg['boot'], cfg['bootf'], cfg['ms'], cfg['mf'], cfg['weighted'], cfg['seed']]))+'\n')
            f.write(f"{cfg['sf']} {cfg['ff']}\n")
            for a in [x, y[None], w[None], q]: np.savetxt(f, a, fmt='%.17g')
        outputs = []
        for exe, name in [(args.executable, 'bagging_output.txt'), (args.prior, 'bagging_prior_output.txt')]:
            target = out/name
            run = subprocess.run([str(exe), str(inp), str(target)], capture_output=True, text=True)
            assert run.returncode == 0, (cfg, run.stdout, run.stderr)
            outputs.append(target.read_bytes())
        assert outputs[0] == outputs[1], ('integer response changed against 44b96235', cfg)
        records.append(dict(config=cfg, input_sha256=sha(inp), output_sha256=hashlib.sha256(outputs[0]).hexdigest()))
        if cfg['mode'] == 0 and cfg['code'] == 4: excluded.append(cfg)
        if index % 100 == 0: print(index+1, 'integer workflows byte-identical to prior commit', flush=True)

    # Reproduce the original, unchanged tolerance failure using the prior module.
    # Do not call these omitted LogisticRegression cases source-parity passes.
    try:
        retained.run(args.prior, None)
    except AssertionError as exc:
        failure = str(exc)
        assert "({'mode': 0, 'code': 4, 'case': 0, 'seed': 0," in failure
        assert 'member 0 training response' in failure and 'Not equal to tolerance' in failure
    else:
        raise AssertionError('expected retained LogisticRegression baseline witness did not reproduce')

    original = retained.fixtures
    retained.fixtures = lambda seeds=None: (v for v in original(seeds) if not (v[0]['mode'] == 0 and v[0]['code'] == 4))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); retained.run(args.executable, None)
    source = json.loads((out/'bagging_checked.json').read_bytes())
    assert all(c['passed'] for c in source['checks']) and source['fixtures'] + len(excluded) == len(records)
    assert all(sha(p) == h for p, h in inputs.items())
    report = dict(status='passed_with_preexisting_logistic_source_gap', baseline_commit='44b96235',
                  byte_identical_workflows=len(records), records=records,
                  retained_source_fixtures=source['fixtures'], retained_source_groups=len(source['checks']),
                  excluded_source_configs=excluded, prior_source_failure=failure, inputs=inputs)
    (out/'prior_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(len(records), 'integer workflows unchanged;', len(excluded), 'LogisticRegression source cases explicitly excluded', flush=True)


if __name__ == '__main__': main()
