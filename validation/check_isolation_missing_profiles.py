"""Freeze dependencies and audit unchecked IsolationForest in checked and scoped O3 builds."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
TESTS=['test_isolation_missing', 'test_forest_missing', 'test_tree_missing', 'test_weighted_tree', 'test_best_first_trees', 'test_tree_ensemble', 'test_tree_regression_criteria', 'test_tree_absolute_error', 'test_tree_pruning', 'test_tree_paths', 'test_joint_trees', 'test_joint_classification', 'test_classification_forests', 'test_regression_forests', 'test_joint_forests', 'test_joint_class_forests', 'test_forest_warm_start', 'test_forest_fractional_samples', 'test_tree_embedding', 'test_tree_embedding_sparse', 'test_isolation_forest', 'test_bagging', 'test_bagging_boosting', 'test_adaboost', 'test_adaboost_cart', 'test_adaboost_regression', 'test_adaboost_tree_controls', 'test_gradient_boosting_classifier', 'test_gradient_boosting_subsample', 'test_gradient_boosting_warm_start', 'test_gradient_boosting_early_stopping', 'test_classic_boosting_losses', 'test_multiclass_boosting', 'test_multioutput_boosting']
DRIVERS=['reference_tree_missing_driver', 'reference_joint_tree_driver', 'reference_joint_classification_driver', 'reference_tree_regression_criteria_driver', 'reference_tree_pruning_driver','reference_joint_forest_driver','reference_joint_class_forest_driver','reference_warm_joint_forest_driver','reference_warm_joint_class_forest_driver','reference_isolation_driver']
MODULES=['sklearn_tree','sklearn_isolation_forest']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    work=args.report.resolve().parent/args.report.stem;work.mkdir(parents=True,exist_ok=True)
    compiler=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
    shim=Path(os.environ['TEMP'])/'fsklearn-locale-probe/windows_locale_copy.o'
    os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
    files=[*ROOT.glob('src/*.f90'),*[ROOT/'test'/(n+'.f90') for n in TESTS],
           *[ROOT/'app'/(n+'.f90') for n in DRIVERS],*ROOT.glob('validation/*.py'),
           ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',compiler,shim,*args.deps.glob('*')]
    frozen={str(p):sha(p) for p in files};evidence={};outcomes=[]
    flags=['-ffree-line-length-none','-J'+str(work),'-I'+str(work),'-I'+str(args.deps.resolve())]
    scoped=['-O3','-funroll-loops'] if args.profile=='optimized' else ['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
    objects=[]
    for name in MODULES:
        obj=work/(name+'.o');objects.append(obj)
        subprocess.run([str(compiler),*flags,*scoped,'-c',str(ROOT/'src'/(name+'.f90')),'-o',str(obj)],check=True)
    for folder,names in [('test',TESTS),('app',DRIVERS)]:
        for name in names:
            binary=work/(name+'.exe')
            subprocess.run([str(compiler),*flags,'-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow',
                            str(ROOT/folder/(name+'.f90')),*[str(p) for p in reversed(objects)],str(args.deps.resolve()/'dependency.a'),
                            '-static-libgfortran',str(shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
            if folder=='test':
                p=subprocess.run([str(binary)],capture_output=True,text=True)
                assert p.returncode==0,(name,p.stdout,p.stderr)
                outcomes.append(dict(program=name,binary_sha256=sha(binary),passed=True))
                print(args.profile,name,'PASS',flush=True)
    for key,script,driver in [('missing','compare_tree_missing.py',DRIVERS[0]),
                              ('guards','check_tree_missing_invalid.py','test_tree_missing'),
                              ('joint_regression','compare_joint_trees.py',DRIVERS[1]),
                              ('joint_classification','compare_joint_classification.py',DRIVERS[2]),
                              ('criteria','compare_tree_regression_criteria.py',DRIVERS[3]),
                              ('pruning','compare_tree_pruning.py',DRIVERS[4])]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text());assert not result.get('failures',[]) and not result.get('failed_configurations',0)
        assert result.get('verification_complete',True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    for kind,driver,warm in [('classification',DRIVERS[6],False),('regression',DRIVERS[5],False),
                              ('classification',DRIVERS[8],True),('regression',DRIVERS[7],True)]:
        key=('warm_' if warm else 'cold_')+kind
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        command=[sys.executable,str(ROOT/'validation/compare_forest_missing.py'),'--kind',kind,
                 '--executable',str(work/(driver+'.exe')),'--report',str(report)]
        if warm:command.append('--warm')
        subprocess.run(command,check=True)
        result=json.loads(report.read_text());assert not result['failed_configurations']
        evidence[key]=dict(report=str(report),sha256=sha(report))
    for key,script,driver in [('forest_guards','check_forest_missing_invalid.py','test_forest_missing'),
                              ('forest_regression','compare_joint_forests.py',DRIVERS[5]),
                              ('forest_classification','compare_joint_class_forests.py',DRIVERS[6])]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text());assert not result.get('failed_configurations',0)
        assert result.get('verification_complete',True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    for key,script,driver in [('isolation','compare_isolation_missing.py',DRIVERS[9]),
                              ('isolation_guards','check_isolation_missing_invalid.py','test_isolation_missing'),
                              ('isolation_legacy','compare_isolation_forest.py',DRIVERS[9])]:
        report=args.report.with_name(args.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text());assert not result.get('failures',[])
        assert result.get('verification_complete',True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in files},'inputs changed during audit'
    args.report.write_text(json.dumps(dict(verification_complete=True,profile=args.profile,
        native=outcomes,evidence=evidence,inputs_sha256=frozen,objects_sha256={str(p):sha(p) for p in objects}),indent=2)+'\n')
    print(args.profile,'Unchecked IsolationForest profile COMPLETE',flush=True)

if __name__=='__main__':main()
