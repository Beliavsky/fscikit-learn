"""Frozen-archive checked and scoped O3 threshold workflow audits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from check_threshold_invalid_inputs import CASES
from sklearn_tree_runtime import tree_runtime_provenance

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PROGRAMS=['test_threshold_boosting','test_threshold','test_hist_boosting','test_gradient_boosting_warm_start']
DRIVERS=['reference_threshold_boosting_driver','threshold_boosting_invalid_driver','reference_threshold_driver','threshold_invalid_driver']

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    names=['src/sklearn_threshold.f90','src/sklearn.f90','src/sklearn_common.f90','src/sklearn_base_dispatch.f90',
        'src/sklearn_hist_gradient_boosting.f90','src/sklearn_classic_gradient_boosting.f90',
        'src/sklearn_sgd_clone.f90']
    names += ['test/'+p+'.f90' for p in PROGRAMS]+['app/'+p+'.f90' for p in DRIVERS]
    names += ['validation/'+p for p in ['compare_threshold_boosting.py','compare_threshold.py',
        'compare_calibrated_boosting.py','check_threshold_boosting_invalid.py',
        'check_threshold_invalid_inputs.py','sklearn_tree_runtime.py','check_threshold_boosting_profiles.py']]
    names += ['LICENSE','THIRD_PARTY_NOTICES.md','LICENSES/scikit-learn-COPYING']
    inputs={p:sha(ROOT/p) for p in names};digest=sha(args.archive)
    import sklearn
    source=Path(sklearn.__file__).parent
    sources={p:sha(source/p) for p in ['model_selection/_classification_threshold.py','model_selection/_split.py',
        'ensemble/_gb.py','ensemble/_hist_gradient_boosting/gradient_boosting.py','metrics/_scorer.py',
        'metrics/_classification.py','utils/_response.py','base.py']}
    result=dict(verification_complete=False,profile=args.profile,inputs_sha256=inputs,source_sha256=sources,
        archive_sha256=digest,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
        python_sha256=sha(sys.executable),sklearn=sklearn.__version__,native=[],comparisons={},
        optimized_scope=['sklearn_threshold'] if args.profile=='optimized' else [])
    result['tree_runtime']=tree_runtime_provenance()
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    with tempfile.TemporaryDirectory(prefix='threshold-boosting-',dir=args.report.parent) as folder:
        work=Path(folder);archive=work/'checked.a';shutil.copyfile(args.archive,archive);assert sha(archive)==digest
        flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
        harness=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
        def link(src,dest):
            subprocess.run([str(args.compiler),*harness,*flags,str(src),*map(str,objects),str(archive),
                '-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(dest)],check=True)
        if args.profile=='optimized':
            obj=work/'sklearn_threshold.o'
            subprocess.run([str(args.compiler),'-O3','-funroll-loops',*flags,'-c',str(ROOT/'src/sklearn_threshold.f90'),'-o',str(obj)],check=True)
            objects=[obj];result['optimized_object_sha256']=sha(obj)
            for p in PROGRAMS+DRIVERS:link(ROOT/('test' if p in PROGRAMS else 'app')/(p+'.f90'),work/(p+'.exe'))
        def exe(p):return work/(p+'.exe') if args.profile=='optimized' else args.binaries/('test' if p in PROGRAMS else 'app')/(p+'.exe')
        for p in PROGRAMS:
            binary=exe(p);before=sha(binary);run=subprocess.run([str(binary)],cwd=work,capture_output=True,text=True)
            assert run.returncode==0,(p,run.stdout,run.stderr);assert sha(binary)==before
            result['native'].append(dict(program=p,passed=True,sha256=before));print(p,'PASS',flush=True)
        probe=work/'facade_probe.f90'
        probe.write_text((ROOT/'test/test_threshold_boosting.f90').read_text().replace(
            'use sklearn_threshold,only:fixed_threshold_classifier,tuned_threshold_classifier_cv',
            'use sklearn,only:fixed_threshold_classifier,tuned_threshold_classifier_cv'))
        link(probe,work/'facade_probe.exe')
        subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True);result['facade_verified']=True
        for key,script,driver in [('boosting','compare_threshold_boosting.py',DRIVERS[0]),('invalid','check_threshold_boosting_invalid.py',DRIVERS[1])]:
            report=args.report.with_name(args.report.stem+'_'+key+'.json')
            command=[sys.executable,str(ROOT/'validation'/script),'--executable',str(exe(driver)),'--report',str(report)]
            if key=='boosting':command+=['--profile',args.profile]
            subprocess.run(command,check=True);result['comparisons'][key]=dict(report=str(report),sha256=sha(report));checkpoint()
        legacy=work/'retained';legacy.mkdir()
        subprocess.run([sys.executable,str(ROOT/'validation/compare_threshold.py'),'--executable',str(exe(DRIVERS[2])),
            '--results-dir',str(legacy),'--profile','checked'],check=True)
        retained=args.report.with_name(args.report.stem+'_retained.json');shutil.copyfile(legacy/'threshold_checked.json',retained)
        result['comparisons']['retained']=dict(report=str(retained),sha256=sha(retained))
        result['retained_guards']=[]
        for name,message in CASES.items():
            run=subprocess.run([str(exe(DRIVERS[3])),name],cwd=work,capture_output=True,text=True)
            assert run.returncode!=0 and message in run.stdout+run.stderr,(name,run.stdout,run.stderr)
            result['retained_guards'].append(dict(case=name,passed=True))
    assert sha(args.archive)==digest
    assert all(sha(ROOT/p)==v for p,v in inputs.items())
    assert all(sha(source/p)==v for p,v in sources.items())
    assert tree_runtime_provenance()==result['tree_runtime']
    assert sha(args.compiler)==result['compiler_sha256'] and sha(args.shim)==result['shim_sha256']
    assert sha(sys.executable)==result['python_sha256']
    result['verification_complete']=True;checkpoint();print(args.profile,'threshold boosting audit COMPLETE',flush=True)

if __name__=='__main__':main()
