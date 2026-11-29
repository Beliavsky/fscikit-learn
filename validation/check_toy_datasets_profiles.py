"""Reproduce compiled toy-loader checks in checked and scoped optimized builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MODULES=['sklearn_toy_data','sklearn_toy_datasets','sklearn_datasets','sklearn']
PROGRAMS=['test_toy_datasets','test_classification_datasets','test_bicluster_datasets','test_datasets_gp',
          'test_geometric_datasets','test_multilabel_datasets','test_svmlight','test_structured_datasets',
          'test_spd_datasets','test_sample_generators','test_regression_datasets']
DRIVERS=['reference_toy_datasets_driver','toy_datasets_invalid_driver']
FACADE='''program facade_probe
use sklearn,only:dp,load_iris,load_digits
use sklearn_datasets,only:iris_alias=>load_iris
implicit none
real(dp),allocatable::x(:,:),copy(:,:)
integer,allocatable::y(:),labels(:)
call load_iris(x,y);call iris_alias(copy,labels)
if(any(x/=copy).or.any(y/=labels))error stop 'dataset facade'
call load_digits(x,y,n_class=1)
if(any(y/=0).or.size(x,2)/=64)error stop 'digits facade'
end program
'''

def main():
    ap=argparse.ArgumentParser()
    for key in ['objects','binaries','archive','compiler','shim','report']:ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);args=ap.parse_args()
    for key in ['objects','binaries','archive','compiler','shim','report']:setattr(args,key,getattr(args,key).resolve())
    os.environ['PATH']=str(args.compiler.parent)+os.pathsep+os.environ.get('PATH','')
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    paths=[f'src/{name}.f90' for name in MODULES]+[f'test/{name}.f90' for name in PROGRAMS]
    paths += [f'app/{name}.f90' for name in DRIVERS]
    paths += ['validation/generate_toy_data.py','validation/compare_toy_datasets.py',
              'validation/compare_calibrated_boosting.py','validation/check_toy_datasets_profiles.py',
              '.gitattributes','THIRD_PARTY_NOTICES.md','LICENSE','LICENSES/scikit-learn-COPYING','LICENSES/CC-BY-4.0.txt']
    paths += [str(p.relative_to(ROOT)).replace('\\','/') for p in (ROOT/'data/sklearn_toy').iterdir() if p.is_file()]
    inputs={p:sha(ROOT/p) for p in paths};digest=sha(args.archive)
    import sklearn.datasets
    source=Path(inspect.getfile(sklearn.datasets)).parent
    manifest=json.loads((ROOT/'data/sklearn_toy/provenance.json').read_text())
    sources=manifest['source_sha256']
    assert all(sha(source/p)==value for p,value in sources.items())
    result=dict(verification_complete=False,profile=args.profile,archive_sha256=digest,inputs_sha256=inputs,
        source_sha256=sources,compiler_sha256=sha(args.compiler),shim_sha256=sha(args.shim),
        optimized_scope=MODULES if args.profile=='optimized' else [],native=[],comparisons={})
    def checkpoint():args.report.write_text(json.dumps(result,indent=2)+'\n')
    checkpoint()
    subprocess.run([sys.executable,str(ROOT/'validation/generate_toy_data.py'),'--check'],check=True)
    result['generator_reproduced']=True
    with tempfile.TemporaryDirectory(prefix='toy-datasets-',dir=args.report.parent) as folder:
        work=Path(folder);frozen=work/'checked.a';shutil.copyfile(args.archive,frozen)
        assert sha(frozen)==digest==sha(args.archive)
        objects=[];flags=['-J'+str(work),'-I'+str(work),'-I'+str(args.objects)]
        harness=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow']
        def link(source,binary):
            subprocess.run([str(args.compiler),*harness,*flags,str(source),*map(str,reversed(objects)),
                str(frozen),'-static-libgfortran',str(args.shim),'-Wl,--wrap=setlocale','-o',str(binary)],check=True)
        if args.profile=='optimized':
            for module in MODULES:
                obj=work/(module+'.o')
                subprocess.run([str(args.compiler),'-O3','-funroll-loops',*flags,'-c',
                    str(ROOT/'src'/(module+'.f90')),'-o',str(obj)],check=True);objects.append(obj)
            result['optimized_objects_sha256']={p.name:sha(p) for p in objects}
            for folder,programs in [('test',PROGRAMS),('app',DRIVERS)]:
                for program in programs:link(ROOT/folder/(program+'.f90'),work/(program+'.exe'))
        probe=work/'facade_probe.f90';probe.write_text(FACADE);link(probe,work/'facade_probe.exe')
        subprocess.run([str(work/'facade_probe.exe')],cwd=work,check=True);result['facade_verified']=True
        def executable(program,folder):return work/(program+'.exe') if args.profile=='optimized' else args.binaries/folder/(program+'.exe')
        def native(program):
            binary=executable(program,'test');before=sha(binary)
            run=subprocess.run([str(binary)],cwd=work,capture_output=True,text=True)
            assert run.returncode==0,(program,run.stdout[-1000:],run.stderr[-3000:])
            assert sha(binary)==before;print(program,'PASS',flush=True)
            return dict(program=program,binary_sha256=before,passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:result['native']=list(pool.map(native,PROGRAMS))
        checkpoint()
        report=args.report.with_name(args.report.stem+'_toy.json')
        subprocess.run([sys.executable,str(ROOT/'validation/compare_toy_datasets.py'),'--executable',
            str(executable(DRIVERS[0],'app')),'--invalid-executable',str(executable(DRIVERS[1],'app')),
            '--profile',args.profile,'--report',str(report)],check=True)
        result['comparisons']['toy']=dict(report=str(report),sha256=sha(report));checkpoint()
    assert sha(args.archive)==digest
    assert all(sha(ROOT/p)==value for p,value in inputs.items())
    assert all(sha(source/p)==value for p,value in sources.items())
    result['verification_complete']=True;checkpoint()
    print(args.profile,'toy datasets and retained native programs COMPLETE',flush=True)

if __name__=='__main__':main()
