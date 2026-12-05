"""Reconstruct pre-Cholesky modules after removing only new optional routes.

This complements executable regression tests; it does not prove numerical parity
of the new solver. The complete reconstructed modules must equal the baseline.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess


def run(report):
    root = Path(__file__).resolve().parents[1]
    baseline = 'fffa0ac'
    results = {}
    for name in ['sklearn_linear_model.f90', 'sklearn_logistic_lbfgs.f90', 'sklearn_logistic_newton_cg.f90']:
        path = root/'src'/name
        text = path.read_text()
        original = subprocess.run(['git', 'show', baseline+':src/'+name],
            cwd=root, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout

        def replace(old, new):
            nonlocal text
            assert old in text, (name, old)
            text = text.replace(old, new)

        if name == 'sklearn_linear_model.f90':
            replace('  use sklearn_logistic_newton_cholesky,only:logistic_newton_cholesky_solve\n', '')
            replace(".or.self%solver=='newton-cholesky'", '')
            replace("'native-newton','lbfgs','newton-cg','newton-cholesky'", "'native-newton','lbfgs','newton-cg'")
            replace('requires lbfgs, newton-cg or newton-cholesky', 'requires lbfgs or newton-cg')
            replace("    if(solver=='newton-cholesky')then\n"
                    '      call logistic_newton_cholesky_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense,sparse)\n'
                    "    else if(solver=='newton-cg')then", "    if(solver=='newton-cg')then")
        elif name == 'sklearn_logistic_lbfgs.f90':
            replace('dense,sparse,uncapped_iterations)', 'dense,sparse)')
            replace('    logical,optional,intent(in)::uncapped_iterations\n', '')
            replace('    point=reshape(w,[c,features])\n'
                    '    if(present(uncapped_iterations))then\n'
                    '      if(.not.uncapped_iterations)n_iter=min(n_iter,max_iter)\n'
                    '    else\n      n_iter=min(n_iter,max_iter)\n    end if',
                    '    point=reshape(w,[c,features]);n_iter=min(n_iter,max_iter)')
        else:
            replace('  public::logistic_weighted_rows\n  interface logistic_weighted_rows\n'
                    '    module procedure weighted_rows\n  end interface\n', '')
            replace('dense,sparse,curvature,raw_prediction)', 'dense,sparse,curvature)')
            replace('    real(dp),optional,intent(in)::raw_prediction(:,:)\n', '')
            replace('    if(present(raw_prediction))then\n      raw=raw_prediction\n    else\n'
                    '      call logistic_raw_prediction(point,raw,dense,sparse)\n    end if',
                    '    call logistic_raw_prediction(point,raw,dense,sparse)')
        assert text == original, 'unexpected retained-module change: '+name
        results[name] = dict(reconstructed_equals_baseline=True,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            reconstructed_sha256=hashlib.sha256(text.encode()).hexdigest())
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(baseline=baseline, modules=results), indent=2)+'\n')
    print('Retained logistic modules: three complete reconstructions match', baseline)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', type=Path, required=True)
    run(ap.parse_args().report)
