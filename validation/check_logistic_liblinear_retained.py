"""Reconstruct pre-LIBLINEAR modules by removing only new controls/routes."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess


def run(report):
    root = Path(__file__).resolve().parents[1]
    baseline = '07c859a'
    records = {}
    for name in ['sklearn_linear_model.f90', 'sklearn_sgd_clone.f90', 'sklearn_search_adapters.f90']:
        path = root/'src'/name
        text = path.read_text()
        previous = subprocess.run(['git', 'show', baseline+':src/'+name], cwd=root,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout

        def replace(old, new=''):
            nonlocal text
            assert old in text, (name, old)
            text = text.replace(old, new)

        if name == 'sklearn_sgd_clone.f90':
            replace('        copy%dual=model%dual;copy%intercept_scaling=model%intercept_scaling;copy%random_state=model%random_state\n')
        elif name == 'sklearn_search_adapters.f90':
            replace("      case('dual');model%dual=value%as_logical()\n"
                "      case('intercept_scaling');model%intercept_scaling=value%as_real()\n"
                "      case('random_state');model%random_state=value%as_integer()\n")
        else:
            for routine in ['logistic_liblinear_controls', 'logistic_fit_liblinear']:
                start = re.search(r'(?m)^  subroutine '+routine+r'\b', text)
                assert start
                end = re.search(r'(?m)^  end subroutine\n', text[start.end():])
                assert end
                text = text[:start.start()]+text[start.end()+end.end():]
            replace('  use sklearn_logistic_liblinear,only:logistic_liblinear_solve\n')
            replace('  use sklearn_sparse,only:csr_matrix,csr_from_dense', '  use sklearn_sparse,only:csr_matrix')
            start = text.index('  type :: logistic_regression\n')
            end = text.index('  end type', start)
            constructor = text[start:end]
            for line in ['    logical :: dual=.false.\n', '    real(dp) :: intercept_scaling=1\n', '    integer :: random_state=0\n']:
                assert line in constructor
                constructor = constructor.replace(line, '')
            text = text[:start]+constructor+text[end:]
            for operand in ['sparse=x', 'dense=x']:
                replace("    if(self%solver=='liblinear')then\n"
                    '      call logistic_fit_liblinear(self,y,sample_weight,'+operand+');return\n    end if\n')
            guard = r"(?m)^    call require\(\.not\.self%dual,'dual logistic fitting requires liblinear'\)\n"
            assert len(re.findall(guard, text)) == 2
            text = re.sub(guard, '', text)
            replace(".and.self%solver/='liblinear'")
            replace(".or.(self%solver=='liblinear'.and.size(decision,2)==1)")
            replace('    n=size(z,1);k=size(self%classes_)\n'
                "    if(self%solver=='liblinear')k=merge(2,size(z,2),size(z,2)==1)\n"
                '    allocate(prob(n,k))', '    n=size(z,1);k=size(self%classes_);allocate(prob(n,k))')
            replace("        if(self%solver=='liblinear')then\n          prob(:,2)=1/(1+exp(-z(:,1)))\n"
                '        else\n          prob(:,2)=sigmoid(z(:,1))\n        end if\n        prob(:,1)=1-prob(:,2)',
                '        prob(:,2)=sigmoid(z(:,1));prob(:,1)=1-prob(:,2)')
            replace("        if(self%solver=='liblinear')then\n          prob=1/(1+exp(-z))\n"
                '        else\n          prob=sigmoid(z)\n        end if', '        prob=sigmoid(z)')
            replace('    type(legacy_random_state)::liblinear_seeds\n')
            replace('    worker%penalty=self%penalty;worker%dual=self%dual;worker%random_state=self%random_state\n'
                '    worker%intercept_scaling=self%intercept_scaling\n')
            replace("        if(self%solver=='liblinear')call liblinear_seeds%seed(self%random_state)\n")
            replace("          if(self%solver=='liblinear')then\n            worker%c=self%cs_(j)\n"
                '            if(present(dense))then\n'
                '              call logistic_fit_liblinear(worker,2*target-1,fold_weight,dense=train_dense,seed_stream=liblinear_seeds)\n'
                '            else\n'
                '              call logistic_fit_liblinear(worker,2*target-1,fold_weight,sparse=train_sparse,seed_stream=liblinear_seeds)\n'
                '            end if\n            point(1,:p)=worker%coef_(1,:)\n'
                '            if(self%fit_intercept)point(1,q)=worker%intercept_(1)\n'
                '            iterations=worker%n_iter_;ok=worker%converged_;message=worker%optimization_message_\n'
                '          else if(present(dense))then', '          if(present(dense))then')
            replace("        if(self%solver=='liblinear')then\n          worker%c=chosen_c\n"
                '          ! sklearn 1.6.1 CV refit omits dual/intercept_scaling when it calls\n'
                '          ! _logistic_regression_path, so only the CV folds use those controls.\n'
                '          worker%dual=.false.;worker%intercept_scaling=1\n'
                '          call logistic_fit_liblinear(worker,2*target-1,fit_weight,dense,sparse)\n'
                '          point(1,:p)=worker%coef_(1,:)\n'
                '          if(self%fit_intercept)point(1,q)=worker%intercept_(1)\n'
                '          iterations=worker%n_iter_;ok=worker%converged_;message=worker%optimization_message_\n'
                '        else\n'
                '          call logistic_iterative_solve(self%solver,point,target,fit_weight,alpha,self%tol,self%max_iter,iterations,ok,message,dense,sparse)\n'
                '        end if',
                '        call logistic_iterative_solve(self%solver,point,target,fit_weight,alpha,self%tol,self%max_iter,iterations,ok,message,dense,sparse)')
            replace("    if(self%solver=='liblinear')then\n      call logistic_liblinear_controls(self)\n    else\n"
                "      call require(.not.self%dual,'dual logistic fitting requires liblinear')\n"
                "      call require(self%penalty=='l2','LogisticRegressionCV supports l2 penalty')\n    end if",
                "    call require(self%penalty=='l2','LogisticRegressionCV supports l2 penalty')")
            replace(".or.self%solver=='liblinear'")
            replace(",'liblinear'", '')
            replace('requires an iterative logistic solver or liblinear', 'requires lbfgs, newton-cg or newton-cholesky')
        assert text == previous, 'unexpected retained-module change: '+name
        records[name] = dict(reconstructed_equals_baseline=True, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            reconstructed_sha256=hashlib.sha256(text.encode()).hexdigest())
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(baseline=baseline, modules=records), indent=2)+'\n')
    print('Three complete prior modules reconstructed:', baseline, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', type=Path, required=True)
    run(ap.parse_args().report)
